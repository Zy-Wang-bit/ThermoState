"""
Unified 243-Scaffold 5-Fold Training & Helmholtz-Hodge Conservative Evaluation Engine for ThermoState.

Implements:
  - 5-fold scaffold-ID cross-validation across 243 wild-type Mega-Scale scaffolds (`default_rng(2027)`)
  - Site-grouped random cross-protein mini-batching (`128` sites/step)
  - 5-epoch linear-probe warmup followed by L2SP-anchored hollow-diagonal ProteinMPNN fine-tuning (`epochs 6..40`)
  - Antisymmetric pairwise transition supervision on observed WT->Mut and derived Mut->Mut edges
  - Parameter-free Helmholtz-Hodge orthogonal projection (`G_b = (1/20) sum_a M_ab`) at inference
  - Exhaustive 526-site 3-state thermodynamic cycle-closure auditing (`3,597,840` directed 3-state cycles in IEEE FP64).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "data" / "ThermoMPNN"))

from ablation_models import ABLATION_VARIANTS, ThermoStateAblation
from thermostate_model import AA_TO_IDX, helmholtz_hodge_potentials

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEFAULT_CONFIG = {
    "lr_head": 1.2e-3,
    "lr_mpnn": 2.0e-4,
    "w_l2sp": 1.5,
    "lp_warmup": 5,
    "epochs": 40,
    "decomp_reg": 3.5e-4,
    "batch_sites": 128,
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GPUSiteStore:
    """Keeps site-level tensors permanently resident in GPU VRAM for fast site-grouped training."""

    MS_KEYS = ["evol_emb", "evol_logp", "focal_geom", "ms_logp", "emb_002", "emb_020", "emb_030", "clash_e", "cavity_e"]

    def __init__(self, feat_dir: Path, site_keys: List[str], device: torch.device, prefix: str = "all_sites"):
        self.device = device
        self.site_key_to_idx = {k: i for i, k in enumerate(site_keys)}
        feat_p = feat_dir / f"{prefix}_features.npz"
        if not feat_p.exists():
            raise FileNotFoundError(f"Feature cache not found at {feat_p}")
        d = np.load(feat_p)
        self.tensors = {k: torch.from_numpy(d[k].astype(np.float32)).to(device) for k in self.MS_KEYS}
        self.tensors["h_V_in"] = torch.from_numpy(d["h_V_in"].astype(np.float32)).to(device)
        self.tensors["h_ESV_in"] = torch.from_numpy(d["h_ESV_in"]).to(device=device, dtype=torch.float16)
        self.tensors["k_mask"] = torch.from_numpy(d["k_mask"]).to(device=device, dtype=torch.bool)

    def gather(self, site_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {k: v[site_ids] for k, v in self.tensors.items()}


class SiteSplit:
    def __init__(self, df: pd.DataFrame, store: GPUSiteStore):
        device = store.device
        s_idx, wt_i, mt_i, ddg_v, valid_r = [], [], [], [], []
        for row_i, r in enumerate(df.itertuples(index=False)):
            skey = f"{r.pdb_path}|{r.chain}|{int(r.pos_idx)}"
            if skey not in store.site_key_to_idx:
                continue
            s_idx.append(store.site_key_to_idx[skey])
            wt_i.append(AA_TO_IDX[r.wt_aa])
            mt_i.append(AA_TO_IDX[r.mt_aa])
            ddg_v.append(float(r.ddG))
            valid_r.append(row_i)

        self.valid_rows = np.array(valid_r, dtype=np.int64)
        self.site_idx = torch.tensor(s_idx, dtype=torch.long, device=device)
        self.wt_idx = torch.tensor(wt_i, dtype=torch.long, device=device)
        self.mt_idx = torch.tensor(mt_i, dtype=torch.long, device=device)
        self.ddg = torch.tensor(ddg_v, dtype=torch.float32, device=device)

        uniq_sites, inv = torch.unique(self.site_idx, sorted=True, return_inverse=True)
        self.uniq_sites = uniq_sites
        self.mut_to_local_site = inv
        self.sorted_mut_order = torch.argsort(inv)
        counts = torch.bincount(inv, minlength=len(uniq_sites))
        offs = torch.zeros(len(uniq_sites) + 1, dtype=torch.long, device=device)
        offs[1:] = torch.cumsum(counts, dim=0)

        U = len(uniq_sites)
        y_sum = torch.zeros((U, 20), dtype=torch.float32, device=device)
        y_cnt = torch.zeros((U, 20), dtype=torch.float32, device=device)
        y_cnt.index_put_((inv, self.wt_idx), torch.ones_like(self.ddg), accumulate=True)
        y_sum.index_put_((inv, self.mt_idx), self.ddg, accumulate=True)
        y_cnt.index_put_((inv, self.mt_idx), torch.ones_like(self.ddg), accumulate=True)
        self.obs_mask = y_cnt > 0.5
        self.y_state = torch.where(self.obs_mask, y_sum / y_cnt.clamp(min=1.0), torch.zeros_like(y_sum))

        max_m = int(counts.max().item())
        self.site_mut_ids = torch.zeros((U, max_m), dtype=torch.long, device=device)
        self.site_mut_valid = torch.zeros((U, max_m), dtype=torch.bool, device=device)
        offs_cpu = offs.cpu().numpy()
        for u in range(U):
            s0, s1 = int(offs_cpu[u]), int(offs_cpu[u + 1])
            if s1 > s0:
                self.site_mut_ids[u, :s1 - s0] = self.sorted_mut_order[s0:s1]
                self.site_mut_valid[u, :s1 - s0] = True


def pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    vp, vt = pred - pred.mean(), target - target.mean()
    return 1.0 - (vp * vt).sum() / (torch.sqrt((vp ** 2).sum() + 1e-8) * torch.sqrt((vt ** 2).sum() + 1e-8))


@torch.no_grad()
def predict_ensemble(models: List[ThermoStateAblation], split: SiteSplit, store: GPUSiteStore, bs: int = 256, raw: bool = False):
    for m in models:
        m.eval()
    U = len(split.uniq_sites)
    M_ens = torch.stack(
        [
            torch.cat([m.full_landscape(store.gather(split.uniq_sites[s:s + bs]), raw=raw) for s in range(0, U, bs)], dim=0)
            for m in models
        ],
        dim=0,
    ).mean(dim=0)
    u_idx = split.mut_to_local_site
    return (
        split.ddg.cpu().numpy(),
        M_ens[u_idx, split.wt_idx, split.mt_idx].cpu().numpy(),
        M_ens[u_idx, split.mt_idx, split.wt_idx].cpu().numpy(),
    )


@torch.no_grad()
def audit_cycle_closure_fp64(models: List[ThermoStateAblation], split: SiteSplit, store: GPUSiteStore, bs: int = 128) -> Dict[str, float]:
    for m in models:
        m.eval()
    U = len(split.uniq_sites)
    M_ens = torch.stack(
        [
            torch.cat([m.full_landscape(store.gather(split.uniq_sites[s:s + bs])).to(torch.float64) for s in range(0, U, bs)], dim=0)
            for m in models
        ],
        dim=0,
    ).mean(dim=0)
    if models[0].apply_hodge:
        _, M_ens = helmholtz_hodge_potentials(M_ens)

    anti_max = float((M_ens + M_ens.transpose(1, 2)).abs().max().item())
    ar = torch.arange(20, device=M_ens.device)
    ii, jj, kk = torch.meshgrid(ar, ar, ar, indexing="ij")
    distinct = (ii != jj) & (jj != kk) & (ii != kk)
    cyc3 = (M_ens[:, :, :, None] + M_ens[:, None, :, :] + M_ens.transpose(1, 2)[:, :, None, :])[:, distinct]
    return {
        "n_sites": int(U),
        "n_cycles_3state": int(cyc3.numel()),
        "pairwise_antisym_max_fp64": anti_max,
        "cycle3_max_fp64": float(cyc3.abs().max().item()),
        "cycle3_mean_fp64": float(cyc3.abs().mean().item()),
    }


def train_one_fold(variant: str, cfg: dict, tr_sp: SiteSplit, va_sp: SiteSplit, store: GPUSiteStore, seed: int) -> dict:
    seed_everything(seed)
    device = store.device
    mpnn_020 = BASE_DIR / "data/ThermoMPNN/vanilla_model_weights/v_48_020.pt"
    model = ThermoStateAblation(variant=variant, mpnn_ckpt_path=mpnn_020).to(device)
    model.set_mpnn_trainable(False)

    mpnn_ids = set(id(p) for p in model.mpnn_adapter.parameters()) if (model.use_struct and model.tune_mpnn) else set()
    head_params = [p for p in model.parameters() if id(p) not in mpnn_ids and p.requires_grad]
    opt_groups = [{"params": head_params, "lr": cfg["lr_head"], "weight_decay": 1.5e-2}]
    if model.use_struct and model.tune_mpnn:
        mpnn_params = [p for p in model.mpnn_adapter.parameters()]
        opt_groups.append({"params": mpnn_params, "lr": cfg["lr_mpnn"], "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(opt_groups)
    epochs = int(cfg["epochs"])
    lp_warmup = int(cfg["lp_warmup"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    U_tr = len(tr_sp.uniq_sites)
    batch_sites = int(cfg.get("batch_sites", 128))
    best_score, best_state = -1e9, None
    off_diag = ~torch.eye(20, dtype=torch.bool, device=device).unsqueeze(0)

    for ep in range(1, epochs + 1):
        if ep == lp_warmup + 1 and model.use_struct and model.tune_mpnn:
            model.set_mpnn_trainable(True)
        model.train()
        perm = torch.randperm(U_tr, device=device)
        for s in range(0, U_tr, batch_sites):
            loc_u = perm[s:s + batch_sites]
            batch = store.gather(tr_sp.uniq_sites[loc_u])
            mut_mat = tr_sp.site_mut_ids[loc_u]
            valid_m = tr_sp.site_mut_valid[loc_u]
            b_grid = torch.arange(len(loc_u), device=device).unsqueeze(1).expand_as(mut_mat)
            b_flat = b_grid[valid_m]
            m_flat = mut_mat[valid_m]
            wt_b = tr_sp.wt_idx[m_flat]
            mt_b = tr_sp.mt_idx[m_flat]
            y_b = tr_sp.ddg[m_flat]

            M_raw, aux = model.forward_raw_matrix(batch)
            pred_wt = M_raw[b_flat, wt_b, mt_b]
            loss_wt = F.huber_loss(pred_wt, y_b, delta=1.0) + 0.35 * pearson_loss(pred_wt, y_b)

            obs_b = tr_sp.obs_mask[loc_u]
            ys_b = tr_sp.y_state[loc_u]
            pmask = obs_b.unsqueeze(2) & obs_b.unsqueeze(1) & off_diag
            target_M = ys_b.unsqueeze(1) - ys_b.unsqueeze(2)
            loss_pairs = F.huber_loss(M_raw[pmask], target_M[pmask], delta=1.0)

            loss = (
                loss_wt
                + 0.55 * loss_pairs
                + cfg["decomp_reg"] * aux["decomp_l2"]
                + cfg["w_l2sp"] * model.l2sp_loss()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        if ep >= max(10, lp_warmup + 2):
            yt, yp, _ = predict_ensemble([model], va_sp, store, raw=True)
            pcc = float(pearsonr(yt, yp)[0])
            rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
            sc = pcc - 0.12 * rmse
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 5-Fold ThermoState and architectural ablations.")
    parser.add_argument("--variant", type=str, default="full", choices=list(ABLATION_VARIANTS))
    parser.add_argument("--ckpt_dir", type=str, default=str(BASE_DIR / "checkpoints"))
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    feat_dir = BASE_DIR / "features"
    data_dir = BASE_DIR / "data" / "processed"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(feat_dir / "site_keys.json") as f:
        site_keys = json.load(f)
    store = GPUSiteStore(feat_dir, site_keys, device)

    df_tr = pd.read_parquet(data_dir / "mega_train.parquet")
    df_va = pd.read_parquet(data_dir / "mega_val.parquet")
    df_dev = pd.concat([df_tr, df_va], ignore_index=True)

    prots = sorted(df_dev["prot_id"].unique().tolist())
    rng = np.random.default_rng(2027)
    rng.shuffle(prots)
    fold_prots = [set(arr.tolist()) for arr in np.array_split(prots, 5)]

    mpnn_020 = BASE_DIR / "data/ThermoMPNN/vanilla_model_weights/v_48_020.pt"
    models = []
    for f_i in range(5):
        cp = ckpt_dir / f"{args.variant}_fold{f_i}.pt"
        if args.variant == "full" and not cp.exists():
            alt_cp = ckpt_dir / f"thermostate_fold{f_i}.pt"
            if alt_cp.exists() or args.eval_only:
                cp = alt_cp
        if not args.eval_only and not cp.exists():
            t0 = time.time()
            val_set = fold_prots[f_i]
            tr_sp = SiteSplit(df_dev[~df_dev["prot_id"].isin(val_set)].reset_index(drop=True), store)
            va_sp = SiteSplit(df_dev[df_dev["prot_id"].isin(val_set)].reset_index(drop=True), store)
            sd = train_one_fold(args.variant, DEFAULT_CONFIG, tr_sp, va_sp, store, seed=42 + f_i)
            torch.save(sd, cp)
            print(f"[{args.variant} fold {f_i}] trained in {time.time() - t0:.1f}s -> {cp}")
        m = ThermoStateAblation(variant=args.variant, mpnn_ckpt_path=mpnn_020).to(device)
        m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
        m.set_mpnn_trainable(False)
        if m.use_struct and m.tune_mpnn:
            m.mpnn_adapter.is_active_ft = True
        m.eval()
        models.append(m)

    for name in ["mega_test", "s669", "tp53"]:
        pq = data_dir / f"{name}.parquet"
        if pq.exists():
            sp = SiteSplit(pd.read_parquet(pq), store)
            yt, yp, _ = predict_ensemble(models, sp, store)
            msg = f"[{args.variant}] {name}: r={pearsonr(yt, yp)[0]:.4f}, rho={spearmanr(yt, yp)[0]:.4f}, RMSE={np.sqrt(np.mean((yt - yp) ** 2)):.4f}"
            if name == "s669":
                cyc = audit_cycle_closure_fp64(models, sp, store)
                msg += f", FP64 cycle_max={cyc['cycle3_max_fp64']:.2e}"
            print(msg)

    if (data_dir / "ssym_dir.parquet").exists() and (data_dir / "ssym_inv.parquet").exists():
        sp_d = SiteSplit(pd.read_parquet(data_dir / "ssym_dir.parquet"), store)
        sp_i = SiteSplit(pd.read_parquet(data_dir / "ssym_inv.parquet"), store)
        yd, pd_dir, _ = predict_ensemble(models, sp_d, store)
        yi, pd_inv, _ = predict_ensemble(models, sp_i, store)
        rev_err = float(np.mean(np.abs(pd_dir + pd_inv)))
        print(
            f"[{args.variant}] ssym_dual: r_dir={pearsonr(yd, pd_dir)[0]:.4f} (RMSE={np.sqrt(np.mean((yd - pd_dir) ** 2)):.4f}), "
            f"r_inv={pearsonr(yi, pd_inv)[0]:.4f} (RMSE={np.sqrt(np.mean((yi - pd_inv) ** 2)):.4f}), <|delta|>={rev_err:.4f}"
        )


if __name__ == "__main__":
    main()
