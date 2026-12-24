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
sys.path.insert(0, str(BASE_DIR / "data" / "ThermoMPNN"))

from ablation_models import ABLATION_VARIANTS, ThermoStateAblation
from thermostate_model import AA_PHYSICOCHEMICAL_RAW, AA_TO_IDX, helmholtz_hodge_potentials

CANONICAL_EXPORT_VARIANTS = (
    "full",
    "no_mpnn_ft",
    "no_multiscale",
    "no_esfd_gateonly",
    "no_esfd_naive",
    "struct_only",
    "mpnn_hollow_state",
    "seq_only",
    "pairwise_antisym",
    "unconstrained_mlp",
)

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

    def resolve_site_key(self, skey: str) -> int:
        idx = self.site_key_to_idx.get(skey)
        if idx is not None:
            return idx
        parsed = _parse_site_key_parts(skey)
        if parsed is not None:
            parent_name, base_name, ch, pos = parsed
            idx = self.parent_key_to_idx.get((parent_name, base_name, ch, pos))
            if idx is not None:
                return idx
            idx = self.base_key_to_idx.get((base_name, ch, pos))
            if idx is not None:
                return idx
        raise KeyError(skey)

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


def train_one_fold(variant: str, cfg: dict, tr_sp: SiteSplit, va_sp: SiteSplit, store: GPUSiteStore, seed: int) -> dict:
    seed_everything(seed)
    device = store.device
    mpnn_020 = BASE_DIR / "data/ThermoMPNN/vanilla_model_weights/v_48_020.pt"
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
            if len(loc_u) < 16:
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
        pcc = float(np.corrcoef(yt, yp)[0, 1])
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        sc = pcc - 0.12 * rmse
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_state


@torch.no_grad()
def predict_ensemble_with_diagnostics(
    models: List[ThermoStateAblation],
    split: SiteSplit,
    store: GPUSiteStore,
    bs: int = 256,
) -> Dict[str, np.ndarray]:
    """Run 5-fold ensemble inference returning predictions and site/mutation physical diagnostics."""
    for m in models:
        m.eval()
    U = len(split.uniq_sites)
    m_folds, raw_folds, curl_folds = [], [], []
    strain_folds, frust_folds, gate_folds, kl_folds = [], [], [], []
    for m in models:
        m_c, raw_c, curl_c, str_c, fru_c, gat_c, kl_c = [], [], [], [], [], [], []
        for s in range(0, U, bs):
            batch = store.gather(split.uniq_sites[s:s + bs])
            mat, diag = m.forward_batch(batch)
            m_c.append(mat)
            raw_c.append(diag["raw_M"])
            curl_c.append(diag["curl_M"])
            str_c.append(diag["u_strain"])
            fru_c.append(diag["u_frust"])
            gat_c.append(diag["aa_evol_gate"])
            kl_c.append(diag["kl_evol_struct"])
        m_folds.append(torch.cat(m_c, dim=0))
        raw_folds.append(torch.cat(raw_c, dim=0))
        curl_folds.append(torch.cat(curl_c, dim=0))
        strain_folds.append(torch.cat(str_c, dim=0))
        frust_folds.append(torch.cat(fru_c, dim=0))
        gate_folds.append(torch.cat(gat_c, dim=0))
        kl_folds.append(torch.cat(kl_c, dim=0))

    M_ens = torch.stack(m_folds, dim=0).mean(dim=0)
    raw_ens = torch.stack(raw_folds, dim=0).mean(dim=0)
    curl_ens = torch.stack(curl_folds, dim=0).mean(dim=0)
    u_strain = torch.stack(strain_folds, dim=0).mean(dim=0)
    u_frust = torch.stack(frust_folds, dim=0).mean(dim=0)
    alpha_gate = torch.stack(gate_folds, dim=0).mean(dim=0)
    kl_site = torch.stack(kl_folds, dim=0).mean(dim=0)
    strain_rms = torch.sqrt(u_strain.pow(2).mean(dim=-1))

    u_idx = split.mut_to_local_site
    wt = split.wt_idx
    mt = split.mt_idx

    evol_lp = store.tensors["evol_logp"][split.site_idx]
    ref_lp = store.tensors["ms_logp"][split.site_idx, 2, :]
    m_ar = torch.arange(len(wt), device=wt.device)
    zs_esm2 = (evol_lp[m_ar, wt] - evol_lp[m_ar, mt]).cpu().numpy().astype(np.float32)
    zs_mpnn = (ref_lp[m_ar, wt] - ref_lp[m_ar, mt]).cpu().numpy().astype(np.float32)

    alpha_wt = alpha_gate[u_idx, wt].cpu().numpy().astype(np.float32)
    alpha_mt = alpha_gate[u_idx, mt].cpu().numpy().astype(np.float32)
    kl_arr = kl_site[u_idx].cpu().numpy().astype(np.float32)

    return {
        "y_true": split.ddg.cpu().numpy().astype(np.float32),
        "ddG_pred": M_ens[u_idx, wt, mt].cpu().numpy().astype(np.float32),
        "ddG_pred_inv_single_bb": M_ens[u_idx, mt, wt].cpu().numpy().astype(np.float32),
        "ddG_raw_pair": raw_ens[u_idx, wt, mt].cpu().numpy().astype(np.float32),
        "ddG_curl_residual": curl_ens[u_idx, wt, mt].cpu().numpy().astype(np.float32),
        "dU_strain": (u_strain[u_idx, mt] - u_strain[u_idx, wt]).cpu().numpy().astype(np.float32),
        "dU_frust": (u_frust[u_idx, mt] - u_frust[u_idx, wt]).cpu().numpy().astype(np.float32),
        "site_strain_rms": strain_rms[u_idx].cpu().numpy().astype(np.float32),
        "alpha_wt": alpha_wt,
        "alpha_mt": alpha_mt,
        "kl_evol_struct": kl_arr,
        "frustration_index": (kl_arr * (1.0 - 0.5 * (alpha_wt + alpha_mt))).astype(np.float32),
        "pred_zs_esm2_3b": zs_esm2,
        "pred_zs_mpnn": zs_mpnn,
    }


def _find_reference_csv(filename: str, out_dir: Path) -> Optional[Path]:
    for cand in (out_dir / filename, BASE_DIR / "results" / filename):
        if cand.exists():
            return cand
    return None


def _merge_aligned_columns(
    base_df: pd.DataFrame,
    ref_df: Optional[pd.DataFrame],
    key_cols: List[str],
    col_map: Dict[str, str],
) -> Dict[str, np.ndarray]:
    """Read-only merge of reference baseline columns by key (or row order if exact length match)."""
    n = len(base_df)
    out = {dst: np.full(n, np.nan, dtype=np.float64) for dst in col_map.values()}
    if ref_df is None or len(ref_df) == 0:
        return out
    avail = {src: dst for src, dst in col_map.items() if src in ref_df.columns}
    if not avail:
        return out

    if all(k in base_df.columns and k in ref_df.columns for k in key_cols):
        ref_dedup = ref_df[key_cols + list(avail.keys())].drop_duplicates(subset=key_cols, keep="first")
        merged = base_df[key_cols].merge(ref_dedup, on=key_cols, how="left")
        if len(merged) == n and not merged[next(iter(avail.keys()))].isna().all():
            for src, dst in avail.items():
                out[dst] = merged[src].to_numpy(dtype=np.float64)
            return out

    if len(ref_df) == n:
        for src, dst in avail.items():
            out[dst] = ref_df[src].to_numpy(dtype=np.float64)
    return out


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


def _export_downstream_predictions(
    out_dir: Path,
    bench_dfs: Dict[str, pd.DataFrame],
    bench_splits: Dict[str, SiteSplit],
    variant_preds: Dict[str, Dict[str, np.ndarray]],
    full_diags: Optional[Dict[str, Dict[str, np.ndarray]]],
) -> None:
    """
    Export downstream prediction CSVs and `preds_all_variants_blind.npz` matching the exact
    column and key schemas consumed by `statistical_bootstrap_audit.py` and downstream audits.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. preds_all_variants_blind.npz (preserve existing keys if exporting a single variant)
    npz_path = out_dir / "preds_all_variants_blind.npz"
    npz_arrays: Dict[str, np.ndarray] = {}
    if npz_path.exists():
        with np.load(npz_path) as existing:
            for k in existing.files:
                npz_arrays[k] = existing[k].astype(np.float32)

    bench_order = ("mega_test", "fireprot", "s669", "s669_inv3d", "ssym_dir", "ssym_inv", "tp53", "myoglobin")
    for v_name, b_dict in variant_preds.items():
        v_key = "no_esfd_gateonly" if v_name == "no_esfd" else v_name
        for b_name in bench_order:
            if b_name in b_dict:
                npz_arrays[f"{v_key}__{b_name}"] = np.asarray(b_dict[b_name], dtype=np.float32)

    if npz_arrays:
        np.savez(npz_path, **npz_arrays)
        print(f"[export] Saved {len(npz_arrays)} arrays -> {npz_path}")

    if full_diags is None:
        return

    # 2. preds_thermostate_mega_test.csv
    if "mega_test" in full_diags and "mega_test" in bench_dfs:
        sp = bench_splits["mega_test"]
        df_m = bench_dfs["mega_test"].iloc[sp.valid_rows].reset_index(drop=True)
        d = full_diags["mega_test"]
        out_mega = pd.DataFrame({
            "prot_id": df_m["prot_id"],
            "chain": df_m["chain"],
            "pos_idx": df_m["pos_idx"].astype(int),
            "wt_aa": df_m["wt_aa"],
            "mt_aa": df_m["mt_aa"],
            "ddG": df_m["ddG"].astype(float),
            "ddG_pred": d["ddG_pred"],
            "ddG_raw_pair": d["ddG_raw_pair"],
            "ddG_curl_residual": d["ddG_curl_residual"],
        })
        p_out = out_dir / "preds_thermostate_mega_test.csv"
        out_mega.to_csv(p_out, index=False)
        print(f"[export] Saved {len(out_mega)} rows -> {p_out}")

    # 3. preds_thermostate_fireprot_hf.csv & fireprot_hf_metadata_and_baselines.csv
    if "fireprot" in full_diags and "fireprot" in bench_dfs:
        sp = bench_splits["fireprot"]
        df_f = bench_dfs["fireprot"].iloc[sp.valid_rows].reset_index(drop=True)
        d = full_diags["fireprot"]
        n_fp = len(df_f)

        ref_fp_meta_p = _find_reference_csv("fireprot_hf_metadata_and_baselines.csv", out_dir)
        ref_fp_meta = pd.read_csv(ref_fp_meta_p) if ref_fp_meta_p is not None else None
        meta_cols = _merge_aligned_columns(
            df_f,
            ref_fp_meta,
            ["prot_id", "pos_idx", "wt_aa", "mt_aa"],
            {
                "pred_zs_esm2_3b": "pred_zs_esm2_3b",
                "pred_zs_mpnn": "pred_zs_mpnn",
                "pred_thermompnn": "pred_thermompnn",
            },
        )
        pred_zs_esm2 = np.where(np.isnan(meta_cols["pred_zs_esm2_3b"]), d["pred_zs_esm2_3b"], meta_cols["pred_zs_esm2_3b"])
        pred_zs_mpnn = np.where(np.isnan(meta_cols["pred_zs_mpnn"]), d["pred_zs_mpnn"], meta_cols["pred_zs_mpnn"])

        ref_fp_2526_p = _find_reference_csv("preds_2025_2026_fireprot.csv", out_dir)
        ref_fp_2526 = pd.read_csv(ref_fp_2526_p) if ref_fp_2526_p is not None else None
        ext_fp = _merge_aligned_columns(
            df_f,
            ref_fp_2526,
            ["prot_id", "pos_idx", "wt_aa", "mt_aa"],
            {"spurs": "pred_spurs", "proteindpo": "pred_proteindpo", "fampnn": "pred_fampnn"},
        )

        core_fp_cols = [
            "pdb_id", "chain", "prot_id", "protein_name", "uniprot_id", "pdb_path",
            "pos_idx", "res_id_pdb", "wt_aa", "mt_aa", "seq", "ddG",
            "is_in_catalytic_pocket", "is_in_tunnel_bottleneck", "dist_to_bio_ligand",
            "dist_to_ppi", "rsa_proxy", "is_functional_site", "site_class", "max_seq_id_to_trainval",
        ]
        fp_meta_dict: Dict[str, object] = {}
        for c in core_fp_cols:
            if c in df_f.columns:
                fp_meta_dict[c] = df_f[c]
            elif c == "pdb_id" and "prot_id" in df_f.columns:
                fp_meta_dict[c] = df_f["prot_id"].astype(str).str.split("_").str[0]
            else:
                fp_meta_dict[c] = np.nan
        fp_meta_dict["kl_evol_struct"] = d["kl_evol_struct"]
        fp_meta_dict["pred_zs_esm2_3b"] = pred_zs_esm2
        fp_meta_dict["pred_zs_mpnn"] = pred_zs_mpnn
        fp_meta_dict["pred_thermompnn"] = meta_cols["pred_thermompnn"]

        df_fp_meta_out = pd.DataFrame(fp_meta_dict)
        fp_meta_out_p = out_dir / "fireprot_hf_metadata_and_baselines.csv"
        df_fp_meta_out.to_csv(fp_meta_out_p, index=False)

        fp_pred_dict = dict(fp_meta_dict)
        for v_key in CANONICAL_EXPORT_VARIANTS:
            arr_v = npz_arrays.get(f"{v_key}__fireprot")
            if arr_v is not None and len(arr_v) == n_fp:
                fp_pred_dict[f"pred_{v_key}"] = arr_v
            else:
                fp_pred_dict[f"pred_{v_key}"] = np.full(n_fp, np.nan, dtype=np.float32)

        fp_pred_dict["ddG_pred"] = d["ddG_pred"]
        fp_pred_dict["ddG_raw_pair"] = d["ddG_raw_pair"]
        fp_pred_dict["ddG_curl_residual"] = d["ddG_curl_residual"]
        fp_pred_dict["dU_strain"] = d["dU_strain"]
        fp_pred_dict["dU_frust"] = d["dU_frust"]
        fp_pred_dict["alpha_wt"] = d["alpha_wt"]
        fp_pred_dict["alpha_mt"] = d["alpha_mt"]
        fp_pred_dict["frustration_index"] = d["frustration_index"]
        fp_pred_dict["pred_spurs"] = ext_fp["pred_spurs"]
        fp_pred_dict["pred_proteindpo"] = ext_fp["pred_proteindpo"]
        fp_pred_dict["pred_fampnn"] = ext_fp["pred_fampnn"]

        out_fp = pd.DataFrame(fp_pred_dict)
        p_out = out_dir / "preds_thermostate_fireprot_hf.csv"
        out_fp.to_csv(p_out, index=False)
        print(f"[export] Saved {len(out_fp)} rows -> {p_out}")

    # 4. preds_thermostate_s669_dual3d.csv & s669_dual3d_metadata_and_baselines.csv
    if "s669" in full_diags and "s669" in bench_dfs:
        sp_d = bench_splits["s669"]
        df_s6 = bench_dfs["s669"].iloc[sp_d.valid_rows].reset_index(drop=True)
        d_dir = full_diags["s669"]
        n_s6 = len(df_s6)
        has_inv3d = ("s669_inv3d" in full_diags) and (len(full_diags["s669_inv3d"]["ddG_pred"]) == n_s6)
        d_inv = full_diags["s669_inv3d"] if has_inv3d else None
        if not has_inv3d:
            print(
                "[export][WARN] `s669_inv.parquet` / S669 Dual-3D relaxed structures absent "
                "(e.g. `--skip_s669_openmm`); populating `ddG_pred_inv3d` with single-backbone "
                "inverse predictions (`ddG_pred_inv_single_bb`)."
            )

        ref_s6_meta_p = _find_reference_csv("s669_dual3d_metadata_and_baselines.csv", out_dir)
        ref_s6_meta = pd.read_csv(ref_s6_meta_p) if ref_s6_meta_p is not None else None
        s6_meta_cols = _merge_aligned_columns(
            df_s6,
            ref_s6_meta,
            ["prot_id", "pos_idx", "wt_aa", "mt_aa"],
            {
                "thermompnn_dir": "thermompnn_dir",
                "thermompnn_inv_seqswap": "thermompnn_inv_seqswap",
                "thermompnn_inv_foldx": "thermompnn_inv_foldx",
                "thermompnn_inv_relaxed": "thermompnn_inv_relaxed",
                "local_bb_rmsd_10A": "local_bb_rmsd_10A",
            },
        )

        ref_s6_2526_p = _find_reference_csv("preds_2025_2026_s669.csv", out_dir)
        ref_s6_2526 = pd.read_csv(ref_s6_2526_p) if ref_s6_2526_p is not None else None
        ext_s6 = _merge_aligned_columns(
            df_s6,
            ref_s6_2526,
            ["prot_id", "mut_pdb"],
            {
                "spurs_dir": "spurs_dir",
                "spurs_inv_dual": "spurs_inv_dual",
                "proteindpo_dir": "proteindpo_dir",
                "proteindpo_inv_dual": "proteindpo_inv_dual",
                "janusddg_dir": "janusddg_dir",
                "janusddg_inv": "janusddg_inv",
                "fampnn_dir": "fampnn_dir",
                "fampnn_inv_dual": "fampnn_inv_dual",
            },
        )

        mut_pdb_col = (
            df_s6["mut_pdb"]
            if "mut_pdb" in df_s6.columns
            else df_s6["wt_aa"].astype(str) + (df_s6["pos_idx"].astype(int) + 1).astype(str) + df_s6["mt_aa"].astype(str)
        )
        ddg_s6 = df_s6["ddG"].astype(float)
        s6_meta_dict = {
            "prot_id": df_s6["prot_id"],
            "chain": df_s6["chain"],
            "pos_idx": df_s6["pos_idx"].astype(int),
            "wt_aa": df_s6["wt_aa"],
            "mt_aa": df_s6["mt_aa"],
            "mut_pdb": mut_pdb_col,
            "ddG": ddg_s6,
            "y_dir": ddg_s6,
            "y_inv": -ddg_s6,
            "thermompnn_dir": s6_meta_cols["thermompnn_dir"],
            "thermompnn_inv_seqswap": s6_meta_cols["thermompnn_inv_seqswap"],
            "thermompnn_inv_foldx": s6_meta_cols["thermompnn_inv_foldx"],
            "thermompnn_inv_relaxed": s6_meta_cols["thermompnn_inv_relaxed"],
            "local_bb_rmsd_10A": s6_meta_cols["local_bb_rmsd_10A"],
        }
        pd.DataFrame(s6_meta_dict).to_csv(out_dir / "s669_dual3d_metadata_and_baselines.csv", index=False)

        s6_pred_dict = {
            **s6_meta_dict,
            "ddG_pred_dir": d_dir["ddG_pred"],
            "ddG_pred_inv3d": d_inv["ddG_pred"] if d_inv is not None else d_dir["ddG_pred_inv_single_bb"],
            "ddG_pred_inv_single_bb": d_dir["ddG_pred_inv_single_bb"],
            "ddG_raw_dir": d_dir["ddG_raw_pair"],
            "ddG_raw_inv3d": d_inv["ddG_raw_pair"] if d_inv is not None else (-d_dir["ddG_raw_pair"]),
            "ddG_curl_dir": d_dir["ddG_curl_residual"],
            "ddG_curl_inv3d": d_inv["ddG_curl_residual"] if d_inv is not None else (-d_dir["ddG_curl_residual"]),
            "dU_strain_dir": d_dir["dU_strain"],
            "dU_frust_dir": d_dir["dU_frust"],
            "alpha_wt_dir": d_dir["alpha_wt"],
            "alpha_mt_dir": d_dir["alpha_mt"],
            "D_KL_site": d_dir["kl_evol_struct"],
            "spurs_dir": ext_s6["spurs_dir"],
            "spurs_inv_dual": ext_s6["spurs_inv_dual"],
            "proteindpo_dir": ext_s6["proteindpo_dir"],
            "proteindpo_inv_dual": ext_s6["proteindpo_inv_dual"],
            "janusddg_dir": ext_s6["janusddg_dir"],
            "janusddg_inv": ext_s6["janusddg_inv"],
            "fampnn_dir": ext_s6["fampnn_dir"],
            "fampnn_inv_dual": ext_s6["fampnn_inv_dual"],
        }
        out_s6 = pd.DataFrame(s6_pred_dict)
        p_out = out_dir / "preds_thermostate_s669_dual3d.csv"
        out_s6.to_csv(p_out, index=False)
        print(f"[export] Saved {len(out_s6)} rows -> {p_out}")

    # 5. preds_thermostate_ssym_dual.csv
    if "ssym_dir" in full_diags and "ssym_inv" in full_diags:
        sp_d = bench_splits["ssym_dir"]
        sp_i = bench_splits["ssym_inv"]
        df_sd = bench_dfs["ssym_dir"].iloc[sp_d.valid_rows].reset_index(drop=True)
        df_si = bench_dfs["ssym_inv"].iloc[sp_i.valid_rows].reset_index(drop=True)
        d_dir = full_diags["ssym_dir"]
        d_inv = full_diags["ssym_inv"]
        if len(df_sd) == len(df_si):
            vdw = AA_PHYSICOCHEMICAL_RAW[:, 1].numpy()
            abs_dvol = np.array(
                [abs(float(vdw[AA_TO_IDX[w]]) - float(vdw[AA_TO_IDX[m]])) for w, m in zip(df_sd["wt_aa"], df_sd["mt_aa"])],
                dtype=np.float32,
            )
            ref_ss_2526_p = _find_reference_csv("preds_2025_2026_ssym.csv", out_dir)
            ref_ss_2526 = pd.read_csv(ref_ss_2526_p) if ref_ss_2526_p is not None else None
            ext_ss = _merge_aligned_columns(
                df_sd,
                ref_ss_2526,
                ["__row_order__"],
                {
                    "spurs_dir": "spurs_dir",
                    "spurs_inv": "spurs_inv",
                    "proteindpo_dir": "proteindpo_dir",
                    "proteindpo_inv": "proteindpo_inv",
                    "janusddg_dir": "janusddg_dir",
                    "janusddg_inv": "janusddg_inv",
                    "fampnn_dir": "fampnn_dir",
                    "fampnn_inv": "fampnn_inv",
                },
            )
            rmsd_col = (
                df_sd["exp_local_rmsd"]
                if "exp_local_rmsd" in df_sd.columns
                else (df_sd["exp_local_rmsd_10A"] if "exp_local_rmsd_10A" in df_sd.columns else np.nan)
            )
            out_ss = pd.DataFrame({
                "pair_id": df_sd["pair_id"] if "pair_id" in df_sd.columns else np.arange(len(df_sd)),
                "prot_id_dir": df_sd["prot_id"],
                "prot_id_inv": df_si["prot_id"],
                "pos_idx_dir": df_sd["pos_idx"].astype(int),
                "pos_idx_inv": df_si["pos_idx"].astype(int),
                "wt_aa": df_sd["wt_aa"],
                "mt_aa": df_sd["mt_aa"],
                "mut_pdb_dir": df_sd["mut_pdb"] if "mut_pdb" in df_sd.columns else "",
                "mut_pdb_inv": df_si["mut_pdb"] if "mut_pdb" in df_si.columns else "",
                "ddG_dir": df_sd["ddG"].astype(float),
                "ddG_inv": df_si["ddG"].astype(float),
                "exp_local_rmsd_10A": rmsd_col,
                "abs_delta_vdw_vol": abs_dvol,
                "ddG_pred_dir": d_dir["ddG_pred"],
                "ddG_pred_inv": d_inv["ddG_pred"],
                "ddG_raw_dir": d_dir["ddG_raw_pair"],
                "ddG_raw_inv": d_inv["ddG_raw_pair"],
                "hysteresis_abs": np.abs(d_dir["ddG_pred"] + d_inv["ddG_pred"]).astype(np.float32),
                "dU_strain_dir": d_dir["dU_strain"],
                "dU_strain_inv": d_inv["dU_strain"],
                "site_strain_rms_dir": d_dir["site_strain_rms"],
                "D_KL_dir": d_dir["kl_evol_struct"],
                "spurs_dir": ext_ss["spurs_dir"],
                "spurs_inv": ext_ss["spurs_inv"],
                "proteindpo_dir": ext_ss["proteindpo_dir"],
                "proteindpo_inv": ext_ss["proteindpo_inv"],
                "janusddg_dir": ext_ss["janusddg_dir"],
                "janusddg_inv": ext_ss["janusddg_inv"],
                "fampnn_dir": ext_ss["fampnn_dir"],
                "fampnn_inv": ext_ss["fampnn_inv"],
            })
            p_out = out_dir / "preds_thermostate_ssym_dual.csv"
            out_ss.to_csv(p_out, index=False)
            print(f"[export] Saved {len(out_ss)} rows -> {p_out}")

    # 6. preds_thermostate_tp53.csv & preds_thermostate_myoglobin.csv (optional)
    for b_name, fname in (("tp53", "preds_thermostate_tp53.csv"), ("myoglobin", "preds_thermostate_myoglobin.csv")):
        if b_name in full_diags and b_name in bench_dfs:
            sp = bench_splits[b_name]
            df_b = bench_dfs[b_name].iloc[sp.valid_rows].reset_index(drop=True)
            d = full_diags[b_name]
            base_cols = ["dataset", "row_idx", "prot_id", "pdb_path", "chain", "pos_idx", "wt_aa", "mt_aa", "mut_pdb", "res_num", "ddG", "seq"]
            row_dict: Dict[str, object] = {}
            for c in base_cols:
                if c in df_b.columns:
                    row_dict[c] = df_b[c]
                elif c == "dataset":
                    row_dict[c] = "TP53" if b_name == "tp53" else "Myoglobin"
                elif c == "row_idx":
                    row_dict[c] = np.arange(len(df_b), dtype=np.int64)
                else:
                    row_dict[c] = np.nan
            row_dict.update({
                "ddG_pred": d["ddG_pred"],
                "ddG_raw_pair": d["ddG_raw_pair"],
                "ddG_curl_residual": d["ddG_curl_residual"],
                "dU_strain": d["dU_strain"],
                "dU_frust": d["dU_frust"],
                "alpha_wt": d["alpha_wt"],
                "alpha_mt": d["alpha_mt"],
                "D_KL_site": d["kl_evol_struct"],
            })
            out_b = pd.DataFrame(row_dict)
            p_out = out_dir / fname
            out_b.to_csv(p_out, index=False)
            print(f"[export] Saved {len(out_b)} rows -> {p_out}")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 5-Fold ThermoState and architectural ablations.")
    parser.add_argument("--variant", type=str, default="full", choices=list(ABLATION_VARIANTS))
    parser.add_argument("--all_variants", action="store_true", help="Train/evaluate all 10 canonical ablation variants.")
    parser.add_argument("--export_preds", action="store_true", help="Export benchmark prediction CSVs and preds_all_variants_blind.npz.")
    parser.add_argument("--ckpt_dir", type=str, default=str(BASE_DIR / "checkpoints"))
    parser.add_argument("--out_dir", type=str, default=str(BASE_DIR / "results"))
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    feat_dir = BASE_DIR / "features"
    data_dir = BASE_DIR / "data" / "processed"
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(feat_dir / "site_keys.json") as f:
        site_keys = json.load(f)
    store = GPUSiteStore(feat_dir, site_keys, device)

    # Optional dedicated benchmark stores (fall back cleanly to unified `all_sites_features.npz`)
    fp_keys_p = feat_dir / "fireprot_nonhomol_keys.json"
    if (feat_dir / "fireprot_features.npz").exists() and fp_keys_p.exists():
        fp_store = GPUSiteStore(feat_dir, json.loads(fp_keys_p.read_text()), device, prefix="fireprot")
    else:
        fp_store = store

    # Pre-load benchmark DataFrames and SiteSplits once across all variants
    bench_dfs: Dict[str, pd.DataFrame] = {}
    bench_stores: Dict[str, GPUSiteStore] = {}
    bench_splits: Dict[str, SiteSplit] = {}

    for b_name in ("mega_test", "s669", "ssym_dir", "ssym_inv", "tp53", "myoglobin"):
        pq = data_dir / f"{b_name}.parquet"
        if pq.exists():
            df_b = pd.read_parquet(pq).reset_index(drop=True)
            sp_b = SiteSplit(df_b, store)
            if len(sp_b.valid_rows) > 0:
                bench_dfs[b_name] = df_b
                bench_stores[b_name] = store
                bench_splits[b_name] = sp_b

    if "s669" in bench_dfs:
        s669_inv_pq = data_dir / "s669_inv.parquet"
        df_s669_inv: Optional[pd.DataFrame] = None
        if s669_inv_pq.exists():
            df_s669_inv = _orient_s669_inv_df(bench_dfs["s669"], pd.read_parquet(s669_inv_pq))
        else:
            dual3d_dir = BASE_DIR / "pdb" / "s669_dual3d" / "openmm_relaxed"
            mut_rel_dir = BASE_DIR / "pdb" / "s669_mut_relaxed"
            rel_dir = dual3d_dir if dual3d_dir.exists() else (mut_rel_dir if mut_rel_dir.exists() else None)
            if rel_dir is not None or (feat_dir / "s669_mut_features.npz").exists():
                use_dir = rel_dir if rel_dir is not None else dual3d_dir
                df_tmp = bench_dfs["s669"].copy().reset_index(drop=True)
                df_tmp["pdb_path"] = [str(use_dir / f"row_{i:03d}.pdb") for i in range(len(df_tmp))]
                df_tmp["chain"] = "A"
                df_s669_inv = _orient_s669_inv_df(bench_dfs["s669"], df_tmp)

        if df_s669_inv is not None:
            if (feat_dir / "s669_mut_features.npz").exists():
                s669_mut_keys = [
                    f"{r.pdb_path}|{r.chain}|{int(r.pos_idx)}"
                    for r in df_s669_inv.itertuples(index=False)
                ]
                s669_inv_store = GPUSiteStore(feat_dir, s669_mut_keys, device, prefix="s669_mut")
            else:
                s669_inv_store = store
            sp_inv = SiteSplit(df_s669_inv, s669_inv_store)
            if len(sp_inv.valid_rows) > 0:
                bench_dfs["s669_inv3d"] = df_s669_inv
                bench_stores["s669_inv3d"] = s669_inv_store
                bench_splits["s669_inv3d"] = sp_inv

    fp_pq = data_dir / "fireprot_hf.parquet"
    df_fp: Optional[pd.DataFrame] = None
    if fp_pq.exists():
        df_fp = pd.read_parquet(fp_pq).reset_index(drop=True)
    else:
        ref_fp_p = _find_reference_csv("fireprot_hf_metadata_and_baselines.csv", out_dir)
        if ref_fp_p is not None:
            df_fp = pd.read_csv(ref_fp_p).reset_index(drop=True)
    if df_fp is not None:
        sp_fp = SiteSplit(df_fp, fp_store)
        if len(sp_fp.valid_rows) > 0:
            bench_dfs["fireprot"] = df_fp
            bench_stores["fireprot"] = fp_store
            bench_splits["fireprot"] = sp_fp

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

    mpnn_020_p = BASE_DIR / "data/ThermoMPNN/vanilla_model_weights/v_48_020.pt"
    mpnn_020 = mpnn_020_p if mpnn_020_p.exists() else None
    run_variants = list(CANONICAL_EXPORT_VARIANTS) if args.all_variants else [args.variant]

    variant_preds: Dict[str, Dict[str, np.ndarray]] = {}
    full_diags: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    skipped_missing_variants: List[str] = []

    for variant in run_variants:
        fold_cps = [_resolve_checkpoint_path(ckpt_dir, variant, f_i, args.eval_only) for f_i in range(5)]
        if args.eval_only:
            missing_cps = [cp for cp in fold_cps if not cp.exists()]
            if missing_cps:
                if args.all_variants:
                    skipped_missing_variants.append(variant)
                    continue
                raise FileNotFoundError(
                    f"Missing checkpoint(s) for --eval_only variant '{variant}' in {ckpt_dir}: "
                    + ", ".join(str(p.name) for p in missing_cps)
                )

        models: List[ThermoStateAblation] = []
        for f_i, cp in enumerate(fold_cps):
            if not args.eval_only and not cp.exists():
                dev_df_cur, folds_cur = _ensure_dev_splits()
                t0 = time.time()
                val_set = folds_cur[f_i]
                tr_sp = SiteSplit(dev_df_cur[~dev_df_cur["prot_id"].isin(val_set)].reset_index(drop=True), store)
                va_sp = SiteSplit(dev_df_cur[dev_df_cur["prot_id"].isin(val_set)].reset_index(drop=True), store)
                sd = train_one_fold(variant, DEFAULT_CONFIG, tr_sp, va_sp, store, seed=42 + f_i)
                torch.save(sd, cp)
                print(f"[{variant} fold {f_i}] trained in {time.time() - t0:.1f}s -> {cp}")
            m = ThermoStateAblation(variant=variant, mpnn_ckpt_path=mpnn_020).to(device)
            raw_sd = torch.load(cp, map_location="cpu", weights_only=True)
            sd_load = {k.replace("core.", "", 1): v for k, v in raw_sd.items()} if any(k.startswith("core.") for k in raw_sd) else raw_sd
            m.load_state_dict(sd_load, strict=True)
            m.set_mpnn_trainable(False)
            if m.use_struct and m.tune_mpnn:
                m.mpnn_adapter.is_active_ft = True
            m.eval()
            models.append(m)

        need_diag = args.export_preds and (variant == "full")
        v_preds: Dict[str, np.ndarray] = {}
        v_diags: Dict[str, Dict[str, np.ndarray]] = {}

        for b_name in ("mega_test", "fireprot", "s669", "s669_inv3d", "ssym_dir", "ssym_inv", "tp53", "myoglobin"):
            if b_name not in bench_splits:
                continue
            sp_b = bench_splits[b_name]
            st_b = bench_stores[b_name]
            if need_diag:
                diag_b = predict_ensemble_with_diagnostics(models, sp_b, st_b)
                v_diags[b_name] = diag_b
                v_preds[b_name] = diag_b["ddG_pred"]
            else:
                _, yp_b, yp_inv = predict_ensemble(models, sp_b, st_b)
                v_preds[b_name] = yp_b.astype(np.float32)
                if b_name == "s669" and "s669_inv3d" not in bench_splits and args.export_preds:
                    v_preds["s669_inv3d"] = yp_inv.astype(np.float32)

        if need_diag and "s669" in v_diags and "s669_inv3d" not in v_preds:
            v_preds["s669_inv3d"] = v_diags["s669"]["ddG_pred_inv_single_bb"].astype(np.float32)

        if "s669" in bench_splits and "s669_inv3d" not in bench_splits and args.export_preds and variant == run_variants[0]:
            print(
                "[export][WARN] `s669_inv.parquet` / Dual-3D relaxed structures not found; "
                "using single-backbone inverse predictions for `*__s669_inv3d` in `preds_all_variants_blind.npz`."
            )

        variant_preds[variant] = v_preds
        if need_diag:
            full_diags = v_diags

        for name in ("mega_test", "s669", "tp53", "myoglobin"):
            if name in v_preds:
                yt = bench_splits[name].ddg.cpu().numpy()
                yp = v_preds[name]
                msg = f"[{variant}] {name}: r={pearsonr(yt, yp)[0]:.4f}, rho={spearmanr(yt, yp)[0]:.4f}, RMSE={np.sqrt(np.mean((yt - yp) ** 2)):.4f}"
                if name == "s669":
                    cyc = audit_cycle_closure_fp64(models, bench_splits[name], bench_stores[name])
                    msg += f", FP64 cycle_max={cyc['cycle3_max_fp64']:.2e}"
                print(msg)

        if "s669" in v_preds and "s669_inv3d" in v_preds:
            yd = bench_splits["s669"].ddg.cpu().numpy()
            has_dual3d = "s669_inv3d" in bench_splits
            yi = bench_splits["s669_inv3d"].ddg.cpu().numpy() if has_dual3d else (-yd)
            pd_dir = v_preds["s669"]
            pd_inv = v_preds["s669_inv3d"]
            rev_err = float(np.mean(np.abs(pd_dir + pd_inv)))
            tag_s6 = "s669_dual3d" if has_dual3d else "s669_single_bb_fallback"
            print(
                f"[{variant}] {tag_s6}: r_dir={pearsonr(yd, pd_dir)[0]:.4f} (RMSE={np.sqrt(np.mean((yd - pd_dir) ** 2)):.4f}), "
                f"r_inv={pearsonr(yi, pd_inv)[0]:.4f} (RMSE={np.sqrt(np.mean((yi - pd_inv) ** 2)):.4f}), <|delta|>={rev_err:.4f}"
            )

        if "fireprot" in v_preds:
            yt_fp = bench_splits["fireprot"].ddg.cpu().numpy()
            yp_fp = v_preds["fireprot"]
            print(
                f"[{variant}] fireprot_hf (all N={len(yt_fp)}): r={pearsonr(yt_fp, yp_fp)[0]:.4f}, "
                f"rho={spearmanr(yt_fp, yp_fp)[0]:.4f}, RMSE={np.sqrt(np.mean((yt_fp - yp_fp) ** 2)):.4f}"
            )

        if "ssym_dir" in v_preds and "ssym_inv" in v_preds:
            yd = bench_splits["ssym_dir"].ddg.cpu().numpy()
            yi = bench_splits["ssym_inv"].ddg.cpu().numpy()
            pd_dir = v_preds["ssym_dir"]
            pd_inv = v_preds["ssym_inv"]
            rev_err = float(np.mean(np.abs(pd_dir + pd_inv)))
            print(
                f"[{variant}] ssym_dual: r_dir={pearsonr(yd, pd_dir)[0]:.4f} (RMSE={np.sqrt(np.mean((yd - pd_dir) ** 2)):.4f}), "
                f"r_inv={pearsonr(yi, pd_inv)[0]:.4f} (RMSE={np.sqrt(np.mean((yi - pd_inv) ** 2)):.4f}), <|delta|>={rev_err:.4f}"
            )

    if skipped_missing_variants:
        print(
            f"[WARN] --eval_only --all_variants skipped {len(skipped_missing_variants)} variant(s) "
            f"without checkpoints in {ckpt_dir}: {', '.join(skipped_missing_variants)}. "
            "Train them without --eval_only or extract `thermostate_benchmark_results_v1.0.0.tar.gz` "
            "for complete 10-variant ablation arrays."
        )
        if not variant_preds:
            raise FileNotFoundError(f"No variant checkpoints found in {ckpt_dir} for --eval_only --all_variants.")

    if args.export_preds:
        _export_downstream_predictions(out_dir, bench_dfs, bench_splits, variant_preds, full_diags)


if __name__ == "__main__":
    main()
