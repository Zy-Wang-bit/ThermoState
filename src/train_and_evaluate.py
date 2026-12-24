"""
243-Scaffold 5-Fold Training & Helmholtz-Hodge Conservative Evaluation Engine for ThermoState.

Implements:
  - 5-fold scaffold-ID cross-validation across 243 wild-type Mega-Scale scaffolds (`default_rng(2027)`)
  - Site-grouped random cross-protein mini-batching (`128` sites/step)
  - 5-epoch head warmup followed by L2SP-anchored focal-masked ProteinMPNN fine-tuning (`epochs 6..40`)
  - Antisymmetric pairwise transition supervision on observed WT->Mut (with 50% direction flipping)
    and site-normalized derived intra-site pairs
  - Parameter-free Helmholtz-Hodge orthogonal projection (`G_b = (1/20) sum_a M_ab`) at inference
  - Exhaustive 526-site 3-state thermodynamic cycle-closure auditing (`3,597,840` ordered 3-state cycles in IEEE FP64).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(BASE_DIR / "src"))
for _mpnn_p in (
    BASE_DIR / "data" / "ThermoMPNN",
    BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights",
    BASE_DIR / "vanilla_model_weights",
):
    if str(_mpnn_p) not in sys.path:
        sys.path.append(str(_mpnn_p))

from ablation_models import ABLATION_VARIANTS, ThermoStateAblation
from thermostate_model import AA_TO_IDX, helmholtz_hodge_potentials

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEFAULT_CONFIG = {
    "lr_head": 1.2e-3,
    "lr_mpnn": 2.0e-4,
    "weight_decay": 3.0e-4,
    "w_l2sp": 1.5,
    "lp_warmup": 5,
    "epochs": 40,
    "w_allpairs": 0.55,
    "huber_delta": 2.0,
    "grad_clip": 2.0,
    "decomp_reg": 3.5e-4,
    "batch_sites": 128,
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_mpnn_020(explicit_dir: str = "") -> Optional[Path]:
    cands = []
    if explicit_dir:
        cands.append(Path(explicit_dir) / "v_48_020.pt")
    cands.extend([
        BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights" / "v_48_020.pt",
        BASE_DIR / "vanilla_model_weights" / "v_48_020.pt",
    ])
    for p in cands:
        if p.exists():
            return p
    return None


def _parse_site_key_parts(skey: str) -> Optional[Tuple[str, str, str, int]]:
    parts = str(skey).rsplit("|", 2)
    if len(parts) != 3:
        return None
    p = Path(parts[0].replace("\\", "/"))
    try:
        return (p.parent.name, p.name, str(parts[1]), int(parts[2]))
    except ValueError:
        return None


class GPUSiteStore:
    """Keeps site-level tensors resident in device memory for site-grouped training and evaluation."""

    MS_KEYS = ["evol_emb", "evol_logp", "focal_geom", "ms_logp", "emb_002", "emb_020", "emb_030", "clash_e", "cavity_e"]

    def __init__(
        self,
        feat_dir: Path,
        site_keys: Optional[List[str]],
        device: torch.device,
        prefix: str = "all_sites",
    ):
        self.device = device
        feat_dir = Path(feat_dir)
        feat_p = feat_dir / f"{prefix}_features.npz"
        used_fallback = False
        if not feat_p.exists():
            fallback_p = feat_dir / "all_sites_features.npz"
            if fallback_p.exists():
                feat_p = fallback_p
                used_fallback = True
            else:
                raise FileNotFoundError(f"Feature cache not found at {feat_p}")

        d = np.load(feat_p)
        n_rows = int(d["evol_logp"].shape[0])

        resolved_keys = site_keys
        fallback_keys_p = feat_dir / "site_keys.json"
        if (
            resolved_keys is None
            or (used_fallback and fallback_keys_p.exists())
            or (len(resolved_keys) != n_rows and fallback_keys_p.exists())
        ):
            if fallback_keys_p.exists():
                resolved_keys = json.loads(fallback_keys_p.read_text())
        if resolved_keys is None:
            raise FileNotFoundError(f"Site keys list was not provided and {fallback_keys_p} was not found.")

        self.site_keys = list(resolved_keys)
        self.site_key_to_idx: Dict[str, int] = {}
        self.parent_key_to_idx: Dict[Tuple[str, str, str, int], int] = {}
        self.base_key_to_idx: Dict[Tuple[str, str, int], int] = {}
        for i, k in enumerate(self.site_keys):
            self.site_key_to_idx[k] = i
            parsed = _parse_site_key_parts(k)
            if parsed is not None:
                parent_name, base_name, ch, pos = parsed
                self.parent_key_to_idx.setdefault((parent_name, base_name, ch, pos), i)
                self.base_key_to_idx.setdefault((base_name, ch, pos), i)

        self.tensors = {k: torch.from_numpy(d[k].astype(np.float32)).to(device) for k in self.MS_KEYS}
        self.tensors["h_V_in"] = torch.from_numpy(d["h_V_in"].astype(np.float32)).to(device)
        self.tensors["h_ESV_in"] = torch.from_numpy(d["h_ESV_in"]).to(device=device, dtype=torch.float16)
        self.tensors["k_mask"] = torch.from_numpy(d["k_mask"]).to(device=device, dtype=torch.bool)

    def lookup(self, pdb_path: str, chain: str, pos_idx: int) -> Optional[int]:
        pos_i = int(pos_idx)
        ch_s = str(chain)
        skey = f"{pdb_path}|{ch_s}|{pos_i}"
        idx = self.site_key_to_idx.get(skey)
        if idx is not None:
            return idx
        p = Path(str(pdb_path).replace("\\", "/"))
        idx = self.parent_key_to_idx.get((p.parent.name, p.name, ch_s, pos_i))
        if idx is not None:
            return idx
        return self.base_key_to_idx.get((p.name, ch_s, pos_i))

    def gather(self, site_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {k: v[site_ids] for k, v in self.tensors.items()}


class SiteSplit:
    def __init__(self, df: pd.DataFrame, store: GPUSiteStore):
        device = store.device
        has_lookup = hasattr(store, "lookup")
        parent_map: Dict[Tuple[str, str, str, int], int] = {}
        base_map: Dict[Tuple[str, str, int], int] = {}
        if not has_lookup:
            for k, i in store.site_key_to_idx.items():
                parsed = _parse_site_key_parts(k)
                if parsed is not None:
                    parent_name, base_name, ch, pos = parsed
                    parent_map.setdefault((parent_name, base_name, ch, pos), i)
                    base_map.setdefault((base_name, ch, pos), i)

        s_idx, wt_i, mt_i, ddg_v, valid_r = [], [], [], [], []
        for row_i, r in enumerate(df.itertuples(index=False)):
            pos_i = int(r.pos_idx)
            if has_lookup:
                matched = store.lookup(str(r.pdb_path), str(r.chain), pos_i)
            else:
                skey = f"{r.pdb_path}|{r.chain}|{pos_i}"
                matched = store.site_key_to_idx.get(skey)
                if matched is None:
                    p = Path(str(r.pdb_path).replace("\\", "/"))
                    matched = parent_map.get((p.parent.name, p.name, str(r.chain), pos_i))
                if matched is None:
                    p = Path(str(r.pdb_path).replace("\\", "/"))
                    matched = base_map.get((p.name, str(r.chain), pos_i))
            if matched is None:
                continue
            s_idx.append(matched)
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

        max_m = int(counts.max().item()) if U > 0 else 1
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

    off_diag = ~torch.eye(20, dtype=torch.bool, device=M_ens.device)
    anti_pairs = (M_ens + M_ens.transpose(1, 2)).abs()[:, off_diag]
    anti_max = float(anti_pairs.max().item())
    anti_mae = float(anti_pairs.mean().item())

    ar = torch.arange(20, device=M_ens.device)
    ii, jj, kk = torch.meshgrid(ar, ar, ar, indexing="ij")
    distinct = (ii != jj) & (jj != kk) & (ii != kk)
    cyc3 = (M_ens[:, :, :, None] + M_ens[:, None, :, :] + M_ens.transpose(1, 2)[:, :, None, :])[:, distinct]
    return {
        "n_sites": int(U),
        "n_cycles_3state": int(cyc3.numel()),
        "pairwise_antisym_mae_fp64": anti_mae,
        "pairwise_antisym_max_fp64": anti_max,
        "cycle3_max_fp64": float(cyc3.abs().max().item()),
        "cycle3_mean_fp64": float(cyc3.abs().mean().item()),
    }


def train_one_fold(
    variant: str,
    cfg: dict,
    tr_sp: SiteSplit,
    va_sp: SiteSplit,
    store: GPUSiteStore,
    seed: int,
    mpnn_020: Optional[Path] = None,
) -> dict:
    seed_everything(seed)
    device = store.device
    if mpnn_020 is None:
        mpnn_020 = _resolve_mpnn_020()
    model = ThermoStateAblation(variant=variant, mpnn_ckpt_path=mpnn_020).to(device)
    model.set_mpnn_trainable(False)

    lr_head = float(cfg["lr_head"])
    lr_mpnn = float(cfg["lr_mpnn"])
    weight_decay = float(cfg.get("weight_decay", 3.0e-4))
    w_l2sp = float(cfg["w_l2sp"])
    lp_warmup = int(cfg["lp_warmup"])
    epochs = int(cfg["epochs"])
    w_allpairs = float(cfg.get("w_allpairs", 0.55))
    huber_delta = float(cfg.get("huber_delta", 2.0))
    grad_clip = float(cfg.get("grad_clip", 2.0))
    decomp_reg = float(cfg["decomp_reg"])
    batch_sites = int(cfg.get("batch_sites", 128))

    mpnn_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("mpnn_adapter."):
            if model.use_struct and model.tune_mpnn:
                mpnn_params.append(p)
        elif p.requires_grad:
            head_params.append(p)

    opt_groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if mpnn_params:
        opt_groups.append({"params": mpnn_params, "lr": 0.0, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(opt_groups)

    U_tr = len(tr_sp.uniq_sites)
    min_batch = min(16, U_tr)
    best_score, best_state = -1e9, None

    for ep in range(1, epochs + 1):
        cos_head = 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1)))
        optimizer.param_groups[0]["lr"] = lr_head * cos_head
        if mpnn_params:
            if ep <= lp_warmup:
                model.set_mpnn_trainable(False)
                optimizer.param_groups[1]["lr"] = 0.0
            else:
                model.set_mpnn_trainable(True)
                ft_t = (ep - lp_warmup - 1) / max(epochs - lp_warmup, 1)
                cos_ft = 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * ft_t))
                optimizer.param_groups[1]["lr"] = lr_mpnn * cos_ft

        model.train()
        perm = torch.randperm(U_tr, device=device)
        for s in range(0, U_tr, batch_sites):
            loc_u = perm[s:s + batch_sites]
            if len(loc_u) < min_batch:
                continue
            batch = store.gather(tr_sp.uniq_sites[loc_u])
            mut_mat = tr_sp.site_mut_ids[loc_u]
            valid_m = tr_sp.site_mut_valid[loc_u]
            b_grid = torch.arange(len(loc_u), device=device).unsqueeze(1).expand_as(mut_mat)
            b_flat = b_grid[valid_m]
            m_flat = mut_mat[valid_m]
            wt_b = tr_sp.wt_idx[m_flat]
            mt_b = tr_sp.mt_idx[m_flat]
            y_b = tr_sp.ddg[m_flat]

            # 50% random forward/reverse flip on observed wild-type edges
            flip = torch.rand(len(m_flat), device=device) < 0.5
            wt_in = torch.where(flip, mt_b, wt_b)
            mt_in = torch.where(flip, wt_b, mt_b)
            y_in = torch.where(flip, -y_b, y_b)

            M_raw, aux = model.forward_raw_matrix(batch)
            pred_wt = M_raw[b_flat, wt_in, mt_in]
            loss = (
                0.50 * F.huber_loss(pred_wt, y_in, delta=huber_delta)
                + 0.25 * F.mse_loss(pred_wt, y_in)
                + 0.35 * pearson_loss(pred_wt, y_in)
            )

            obs_b = tr_sp.obs_mask[loc_u]
            ys_b = tr_sp.y_state[loc_u]
            om_f = obs_b.to(M_raw.dtype)
            n_obs = om_f.sum(dim=-1, keepdim=True).clamp(min=2.0)
            pm_f = (obs_b.unsqueeze(2) & obs_b.unsqueeze(1)).to(M_raw.dtype)
            target_M = ys_b.unsqueeze(1) - ys_b.unsqueeze(2)
            diff_p = (M_raw - target_M) * pm_f
            site_w = 0.5 / n_obs.squeeze(-1)
            l_hub = (
                (F.huber_loss(M_raw * pm_f, target_M * pm_f, reduction="none", delta=huber_delta) * pm_f)
                .sum(dim=(1, 2))
                * site_w
            ).sum() / om_f.sum()
            l_mse = (diff_p.pow(2).sum(dim=(1, 2)) * site_w).sum() / om_f.sum()
            loss = loss + w_allpairs * (0.6 * l_hub + 0.4 * l_mse) + decomp_reg * aux["decomp_l2"]
            if model.use_struct and model.tune_mpnn and ep > lp_warmup and w_l2sp > 0.0:
                loss = loss + w_l2sp * model.l2sp_loss()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        yt, yp, _ = predict_ensemble([model], va_sp, store, raw=True)
        pcc = float(np.corrcoef(yt, yp)[0, 1]) if (len(yt) > 1 and np.std(yt) > 1e-9 and np.std(yp) > 1e-9) else 0.0
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        sc = pcc - 0.12 * rmse
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_state


def _orient_s669_inv_df(df_s669: pd.DataFrame, df_s669_inv: pd.DataFrame) -> pd.DataFrame:
    """Ensure s669_inv DataFrame represents MT->WT transitions on mutant PDBs with ddG = -ddG_dir."""
    df_inv = df_s669_inv.copy().reset_index(drop=True)
    if (
        len(df_inv) == len(df_s669)
        and (df_inv["wt_aa"].astype(str).values == df_s669["wt_aa"].astype(str).values).all()
    ):
        orig_wt = df_inv["wt_aa"].copy()
        df_inv["wt_aa"] = df_inv["mt_aa"]
        df_inv["mt_aa"] = orig_wt
        df_inv["ddG"] = -df_inv["ddG"].astype(float)
    return df_inv


def _resolve_checkpoint_path(ckpt_dir: Path, variant: str, fold_i: int, eval_only: bool) -> Path:
    cp = ckpt_dir / f"{variant}_fold{fold_i}.pt"
    if cp.exists():
        return cp
    if variant in ("full", "pairwise_antisym"):
        for cand_name in (f"thermostate_fold{fold_i}.pt", f"full_fold{fold_i}.pt"):
            alt = ckpt_dir / cand_name
            if alt.exists():
                return alt
        if eval_only:
            return ckpt_dir / f"thermostate_fold{fold_i}.pt"
    elif variant == "no_esfd_gateonly":
        alt = ckpt_dir / f"no_esfd_fold{fold_i}.pt"
        if alt.exists():
            return alt
    elif variant == "no_esfd":
        alt = ckpt_dir / f"no_esfd_gateonly_fold{fold_i}.pt"
        if alt.exists():
            return alt
    return cp


def _save_clean_pred_csv(out_dir: Path, filename: str, df_bench: pd.DataFrame, split: SiteSplit, ddg_pred: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = df_bench.iloc[split.valid_rows].reset_index(drop=True)
    out_df = pd.DataFrame({
        "prot_id": sub["prot_id"],
        "chain": sub["chain"],
        "pos_idx": sub["pos_idx"].astype(int),
        "wt_aa": sub["wt_aa"],
        "mt_aa": sub["mt_aa"],
        "ddG": sub["ddG"].astype(float),
        "ddG_pred": np.asarray(ddg_pred, dtype=np.float32),
    })
    out_p = out_dir / filename
    out_df.to_csv(out_p, index=False)
    print(f"[save_preds] Saved {len(out_df)} predictions -> {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 5-Fold ThermoState and architectural ablations.")
    parser.add_argument("--variant", type=str, default="full", choices=list(ABLATION_VARIANTS))
    parser.add_argument("--ckpt_dir", type=str, default=str(BASE_DIR / "checkpoints"))
    parser.add_argument("--mpnn_weights_dir", type=str, default="", help="Optional path to ProteinMPNN v_48_020.pt directory.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"], help="Training epochs per fold (default: 40).")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate existing checkpoints without retraining.")
    parser.add_argument(
        "--save_preds_dir",
        type=str,
        default="",
        help="Optional directory to save per-benchmark ThermoState prediction CSVs.",
    )
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    feat_dir = BASE_DIR / "features"
    data_dir = BASE_DIR / "data" / "processed"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_preds_dir = Path(args.save_preds_dir) if args.save_preds_dir else None

    with open(feat_dir / "site_keys.json") as f:
        site_keys = json.load(f)
    store = GPUSiteStore(feat_dir, site_keys, device)

    df_dev: Optional[pd.DataFrame] = None
    fold_prots: Optional[List[set]] = None

    def _ensure_dev_splits() -> Tuple[pd.DataFrame, List[set]]:
        nonlocal df_dev, fold_prots
        if df_dev is None or fold_prots is None:
            df_tr = pd.read_parquet(data_dir / "mega_train.parquet")
            df_va = pd.read_parquet(data_dir / "mega_val.parquet")
            df_dev = pd.concat([df_tr, df_va], ignore_index=True)
            prots = sorted(df_dev["prot_id"].unique().tolist())
            rng = np.random.default_rng(2027)
            rng.shuffle(prots)
            fold_prots = [set(arr.tolist()) for arr in np.array_split(prots, 5)]
        return df_dev, fold_prots

    cfg = dict(DEFAULT_CONFIG)
    cfg["epochs"] = int(args.epochs)
    mpnn_020 = _resolve_mpnn_020(args.mpnn_weights_dir)

    models: List[ThermoStateAblation] = []
    for f_i in range(5):
        cp = _resolve_checkpoint_path(ckpt_dir, args.variant, f_i, args.eval_only)
        if not args.eval_only and not cp.exists():
            dev_df_cur, folds_cur = _ensure_dev_splits()
            t0 = time.time()
            val_set = folds_cur[f_i]
            tr_sp = SiteSplit(dev_df_cur[~dev_df_cur["prot_id"].isin(val_set)].reset_index(drop=True), store)
            va_sp = SiteSplit(dev_df_cur[dev_df_cur["prot_id"].isin(val_set)].reset_index(drop=True), store)
            sd = train_one_fold(args.variant, cfg, tr_sp, va_sp, store, seed=42 + f_i, mpnn_020=mpnn_020)
            torch.save(sd, cp)
            print(f"[{args.variant} fold {f_i}] trained in {time.time() - t0:.1f}s -> {cp}")
        m = ThermoStateAblation(variant=args.variant, mpnn_ckpt_path=mpnn_020).to(device)
        raw_sd = torch.load(cp, map_location="cpu", weights_only=True)
        sd_load = {k.replace("core.", "", 1): v for k, v in raw_sd.items()} if any(k.startswith("core.") for k in raw_sd) else raw_sd
        m.load_state_dict(sd_load, strict=True)
        m.set_mpnn_trainable(False)
        if m.use_struct and m.tune_mpnn:
            m.mpnn_adapter.is_active_ft = True
        m.eval()
        models.append(m)

    for name in ("mega_test", "s669", "tp53", "fireprot_hf"):
        pq = data_dir / f"{name}.parquet"
        if pq.exists():
            df_b = pd.read_parquet(pq).reset_index(drop=True)
            sp = SiteSplit(df_b, store)
            if len(sp.valid_rows) == 0:
                continue
            yt, yp, _ = predict_ensemble(models, sp, store)
            msg = f"[{args.variant}] {name} (N={len(yt)}): r={pearsonr(yt, yp)[0]:.4f}, rho={spearmanr(yt, yp)[0]:.4f}, RMSE={np.sqrt(np.mean((yt - yp) ** 2)):.4f}"
            if name == "s669":
                cyc = audit_cycle_closure_fp64(models, sp, store)
                msg += f", FP64 cycle_max={cyc['cycle3_max_fp64']:.2e}"
            print(msg)
            if save_preds_dir is not None:
                _save_clean_pred_csv(save_preds_dir, f"{args.variant}_{name}.csv", df_b, sp, yp)

    if (data_dir / "s669.parquet").exists() and (data_dir / "s669_inv.parquet").exists():
        df_s6_d = pd.read_parquet(data_dir / "s669.parquet").reset_index(drop=True)
        df_s6_i = _orient_s669_inv_df(df_s6_d, pd.read_parquet(data_dir / "s669_inv.parquet"))
        sp_d = SiteSplit(df_s6_d, store)
        sp_i = SiteSplit(df_s6_i, store)
        if len(sp_d.valid_rows) > 0 and len(sp_i.valid_rows) > 0:
            yd, pd_dir, _ = predict_ensemble(models, sp_d, store)
            yi, pd_inv, _ = predict_ensemble(models, sp_i, store)
            rev_err = float(np.mean(np.abs(pd_dir + pd_inv)))
            print(
                f"[{args.variant}] s669_dual3d: r_dir={pearsonr(yd, pd_dir)[0]:.4f} (RMSE={np.sqrt(np.mean((yd - pd_dir) ** 2)):.4f}), "
                f"r_inv={pearsonr(yi, pd_inv)[0]:.4f} (RMSE={np.sqrt(np.mean((yi - pd_inv) ** 2)):.4f}), <|delta|>={rev_err:.4f}"
            )
            if save_preds_dir is not None:
                _save_clean_pred_csv(save_preds_dir, f"{args.variant}_s669_inv3d.csv", df_s6_i, sp_i, pd_inv)

    if (data_dir / "ssym_dir.parquet").exists() and (data_dir / "ssym_inv.parquet").exists():
        df_ss_d = pd.read_parquet(data_dir / "ssym_dir.parquet").reset_index(drop=True)
        df_ss_i = pd.read_parquet(data_dir / "ssym_inv.parquet").reset_index(drop=True)
        sp_d = SiteSplit(df_ss_d, store)
        sp_i = SiteSplit(df_ss_i, store)
        if len(sp_d.valid_rows) > 0 and len(sp_i.valid_rows) > 0:
            yd, pd_dir, _ = predict_ensemble(models, sp_d, store)
            yi, pd_inv, _ = predict_ensemble(models, sp_i, store)
            rev_err = float(np.mean(np.abs(pd_dir + pd_inv)))
            print(
                f"[{args.variant}] ssym_dual: r_dir={pearsonr(yd, pd_dir)[0]:.4f} (RMSE={np.sqrt(np.mean((yd - pd_dir) ** 2)):.4f}), "
                f"r_inv={pearsonr(yi, pd_inv)[0]:.4f} (RMSE={np.sqrt(np.mean((yi - pd_inv) ** 2)):.4f}), <|delta|>={rev_err:.4f}"
            )
            if save_preds_dir is not None:
                _save_clean_pred_csv(save_preds_dir, f"{args.variant}_ssym_dir.csv", df_ss_d, sp_d, pd_dir)
                _save_clean_pred_csv(save_preds_dir, f"{args.variant}_ssym_inv.csv", df_ss_i, sp_i, pd_inv)


if __name__ == "__main__":
    main()
