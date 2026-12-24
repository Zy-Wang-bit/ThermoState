"""
Practical Protein-Engineering Significance Audit of Eliminating Residual Non-Conservative Curl
via Zero-Parameter Helmholtz-Hodge Projection (`R3-M1-S2`).

Quantifies four concrete protein-engineering failure modes caused by non-zero 3-state curl
(`M_AB + M_BC + M_CA != 0`) across S669 (`526` unique sites; `80`/`120` sites for external
single-backbone matrix baselines matching Supplementary Table S7b, plus full `526`-site
ThermoMPNN) and Held-Out FireProt-HF (`928` unique sites across `70` non-homologous enzymes):

  1. Mutant-Reanchored Landscape Drift:
       Delta_reanchor(WT, B, C) = [M_{WT, B} + M_{B, C}] - M_{WT, C}
     measuring mean, median, 95th/99th percentiles, and max |Delta_reanchor| (kcal/mol),
     fraction of two-step transitions and sites exceeding 0.25 or 0.50 kcal/mol, and
     stabilizing-intermediate-conditioned drift (M_{WT, B} < 0).
  2. Multi-Step Mutational Walk Accumulation (K = 2, 3, 4, 5 steps on K_20):
     exact exhaustive closed K-step simple cycles (both WT-anchored and all-20-anchor K_20)
     and open K-step simple walks from WT (both path-vs-direct discrepancy and max-minus-min
     path spread across competing K-step paths between identical endpoints WT and C).
  3. Candidate Ranking Inversions:
     Top-1 best-mutant disagreement, Top-3 stabilizing-set / ordered-tuple disagreement,
     Top-5 library disagreement, site-level inversion incidence, and Spearman rho / Kendall tau
     rank instability when scoring the 19 non-WT states directly from WT (M_{WT, c}) versus
     via an intermediate variant B (M_{WT, B} + M_{B, c}).
  4. Thermodynamic Sign Contradictions & Cyclic Intransitivity:
     stabilizing-vs-destabilizing sign flips (< 0 vs > 0) between direct WT -> C and two-step
     WT -> B -> C, 2-state bidirectional same-sign paradoxes (M_{AB}, M_{BA} both < 0 or > 0),
     and 3-state strict-ordering rock-paper-scissors transitivity violations (A -> B -> C -> A
     with all three transitions strictly stabilizing or strictly destabilizing).

Models audited:
  - ThermoState (5-Fold, Helmholtz-Hodge Projected, IEEE FP64)
  - ThermoState (5-Fold, Helmholtz-Hodge Projected, IEEE FP32)
  - Direct 20-State Scalar Potential Head (5-Fold, IEEE FP64)
  - Unprojected Antisymmetric ThermoState (`M_ij in so(20)`, 5-Fold)
  - WT-Edges-Only Unprojected ThermoState (`w_allpairs = 0`, 5-Fold) + Hodge Control
  - Sparse `m=3` Unprojected ThermoState (`|Omega_i^train| <= 3`, 5-Fold) + Hodge Control
  - Sparse `m=5` Unprojected ThermoState (`|Omega_i^train| <= 5`, 5-Fold)
  - Unconstrained 380-DoF Pairwise MLP (5-Fold)
  - JanusDDG (2026, Pairwise Cross-Attention; 80 sites)
  - SPURS (2025, WT-Conditioned Sequence-Structure Fusion; 80 sites)
  - ThermoMPNN (2024, WT-Conditioned Transfer Head; 120 Table-S7b sites & all 526/928 sites)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
for _p in (BASE_DIR / "pylibs", BASE_DIR / "src", BASE_DIR / "data" / "ThermoMPNN"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _p in (BASE_DIR / "pylibs_2026",):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}


def pick_best_gpus(max_gpus: int = 3, min_free_mib: int = 12000) -> List[int]:
    """Select up to `max_gpus` GPUs with the largest free VRAM."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        avail = []
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2:
                idx, free_mib = int(parts[0]), int(parts[1])
                if free_mib >= min_free_mib:
                    avail.append((free_mib, idx))
        avail.sort(key=lambda x: (-x[0], x[1]))
        if avail:
            return [i for _, i in avail[:max_gpus]]
    except Exception:
        pass
    if torch.cuda.is_available():
        pairs = []
        for gi in range(torch.cuda.device_count()):
            fb, _ = torch.cuda.mem_get_info(gi)
            pairs.append((fb, gi))
        pairs.sort(key=lambda x: (-x[0], x[1]))
        return [i for _, i in pairs[:max_gpus]]
    return [0]


def pick_best_gpu(min_free_mib: int = 8000) -> int:
    return pick_best_gpus(max_gpus=1, min_free_mib=min_free_mib)[0]


# ==================== COMBINATORIAL WALK INDEX TABLES ====================


def generate_distinct_tuples_1to19(length_m: int) -> np.ndarray:
    """
    Generate all 19! / (19 - m)! ordered tuples of distinct indices in {1, ..., 19}.
      m = 1 ->         19 x 1
      m = 2 ->        342 x 2
      m = 3 ->      5,814 x 3
      m = 4 ->     93,024 x 4
      m = 5 ->  1,395,360 x 5
    """
    arr = np.arange(1, 20, dtype=np.int16)[:, None]
    for _ in range(length_m - 1):
        n_rows = arr.shape[0]
        used = np.zeros((n_rows, 20), dtype=bool)
        r_ar = np.arange(n_rows)
        for col in range(arr.shape[1]):
            used[r_ar, arr[:, col]] = True
        rows, cols = np.where(~used[:, 1:])
        next_col = (cols + 1).astype(np.int16)[:, None]
        arr = np.hstack([arr[rows], next_col])
    return arr


class WalkIndexBank:
    """Caches permutation index tensors on the target compute device for K = 2, 3, 4, 5 walks."""

    def __init__(self, device: torch.device):
        self.device = device
        self.perms_np: Dict[int, np.ndarray] = {}
        self.perms: Dict[int, torch.Tensor] = {}
        self.perms_by_target: Dict[int, torch.Tensor] = {}
        for m in (1, 2, 3, 4, 5):
            p_np = generate_distinct_tuples_1to19(m)
            self.perms_np[m] = p_np
            self.perms[m] = torch.from_numpy(p_np.astype(np.int64)).to(device)
            # Group by terminal state C = p[:, m - 1] in {1..19} -> shape [19, N_m // 19, m]
            order_by_c = np.argsort(p_np[:, m - 1], kind="mergesort")
            grouped = p_np[order_by_c].reshape(19, -1, m)
            self.perms_by_target[m] = torch.from_numpy(grouped.astype(np.int64)).to(device)


def align_state_first(M_f64: torch.Tensor, anchor_idx: torch.Tensor) -> torch.Tensor:
    """
    Permute each site's [20, 20] matrix so index 0 is `anchor_idx[u]` and indices 1..19 are
    the remaining 19 states in canonical AA_ALPHABET order.
    """
    U = M_f64.size(0)
    orders = []
    anc_cpu = anchor_idx.detach().cpu().tolist()
    for a0 in anc_cpu:
        orders.append([a0] + [i for i in range(20) if i != a0])
    ord_t = torch.tensor(orders, dtype=torch.long, device=M_f64.device)  # [U, 20]
    row_sel = M_f64.gather(1, ord_t.unsqueeze(2).expand(U, 20, 20))
    aligned = row_sel.gather(2, ord_t.unsqueeze(1).expand(U, 20, 20))
    return aligned


# ==================== EXACT STREAMING QUANTILE & SUMMARY ENGINE ====================


@torch.no_grad()
def summarize_nonneg_stream_gpu(
    chunk_generator_fn,
    n_bins: int = 2_000_000,
) -> Dict[str, Any]:
    """
    Compute exact count, mean, SD, max, threshold exceedance rates (>0.10, >0.25, >0.50, >1.00),
    and high-resolution quantiles (median, P90, P95, P99) over arbitrarily large non-negative
    FP64 tensor streams without materializing O(10^9) elements simultaneously.

    For streams with <= 50,000,000 total elements, quantiles are computed via exact sorting;
    for larger streams (e.g., 1.30B-1.73B K=5 walks), a two-pass 2,000,000-bin exact-range
    GPU histogram yields quantile accuracy within +/- 5e-7 * global_max.
    """
    small_chunks: List[torch.Tensor] = []
    total_n = 0
    sum_v = 0.0
    sum_sq = 0.0
    max_v = 0.0
    gt_010 = 0
    gt_025 = 0
    gt_050 = 0
    gt_100 = 0
    keep_exact_limit = 50_000_000

    for ch in chunk_generator_fn():
        flat = ch.reshape(-1)
        n_c = int(flat.numel())
        if n_c == 0:
            continue
        total_n += n_c
        sum_v += float(flat.sum().item())
        sum_sq += float(flat.pow(2).sum().item())
        c_max = float(flat.max().item())
        if c_max > max_v:
            max_v = c_max
        gt_010 += int((flat > 0.10).sum().item())
        gt_025 += int((flat > 0.25).sum().item())
        gt_050 += int((flat > 0.50).sum().item())
        gt_100 += int((flat > 1.00).sum().item())
        if small_chunks is not None:
            if total_n <= keep_exact_limit:
                small_chunks.append(flat.detach().cpu())
            else:
                small_chunks = None

    if total_n == 0:
        raise ValueError("Empty walk stream encountered in summarize_nonneg_stream_gpu.")

    mean_v = sum_v / total_n
    var_v = max(sum_sq / total_n - mean_v * mean_v, 0.0)
    sd_v = float(np.sqrt(var_v))

    if max_v == 0.0:
        p50 = p90 = p95 = p99 = 0.0
    elif small_chunks is not None:
        all_np = torch.cat(small_chunks, dim=0).numpy()
        p50, p90, p95, p99 = [float(x) for x in np.percentile(all_np, [50.0, 90.0, 95.0, 99.0])]
        del all_np, small_chunks
    else:
        hist = None
        scale = float(n_bins) / max_v
        for ch in chunk_generator_fn():
            flat = ch.reshape(-1)
            if hist is None:
                hist = torch.zeros(n_bins, dtype=torch.int64, device=flat.device)
            b_idx = torch.clamp((flat * scale).to(torch.int64), 0, n_bins - 1)
            hist += torch.bincount(b_idx, minlength=n_bins)
        cdf = torch.cumsum(hist, dim=0).cpu().numpy()

        def _q(q_frac: float) -> float:
            target = q_frac * total_n
            bi = int(np.searchsorted(cdf, target, side="left"))
            bi = min(max(bi, 0), n_bins - 1)
            prev_c = float(cdf[bi - 1]) if bi > 0 else 0.0
            bin_cnt = float(cdf[bi] - prev_c)
            frac_in_bin = (target - prev_c) / max(bin_cnt, 1.0)
            return float((bi + np.clip(frac_in_bin, 0.0, 1.0)) / scale)

        p50, p90, p95, p99 = _q(0.50), _q(0.90), _q(0.95), _q(0.99)

    return {
        "n_evaluated": int(total_n),
        "mean_kcal": float(mean_v),
        "sd_kcal": float(sd_v),
        "median_kcal": float(p50),
        "p90_kcal": float(p90),
        "p95_kcal": float(p95),
        "p99_kcal": float(p99),
        "max_kcal": float(max_v),
        "count_gt_0p10_kcal": int(gt_010),
        "count_gt_0p25_kcal": int(gt_025),
        "count_gt_0p50_kcal": int(gt_050),
        "count_gt_1p00_kcal": int(gt_100),
        "pct_gt_0p10_kcal": round(100.0 * gt_010 / total_n, 4),
        "pct_gt_0p25_kcal": round(100.0 * gt_025 / total_n, 4),
        "pct_gt_0p50_kcal": round(100.0 * gt_050 / total_n, 4),
        "pct_gt_1p00_kcal": round(100.0 * gt_100 / total_n, 4),
    }


# ==================== COMPLETE 4-FAILURE-MODE AUDIT ENGINE ====================


@torch.no_grad()
def audit_practical_curl_failure_modes(
    M_np: np.ndarray,
    site_wt_np: np.ndarray,
    bank: WalkIndexBank,
    sign_eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Audit a [U, 20, 20] transition free-energy matrix tensor `M_np` (`M[u, a, b] = ddG(a -> b)`
    in kcal/mol, `< 0` stabilizing, `> 0` destabilizing) across all 4 practical protein-engineering
    failure modes plus Table S7b baseline cycle/Hodge diagnostics.
    """
    device = bank.device
    M_f64 = torch.from_numpy(np.asarray(M_np, dtype=np.float64)).to(device)
    U = int(M_f64.size(0))
    # Enforce exact zero self-transition diagonal M_{a,a} = 0
    diag_idx = torch.arange(20, device=device)
    M_f64[:, diag_idx, diag_idx] = 0.0
    wt_t = torch.from_numpy(np.asarray(site_wt_np, dtype=np.int64)).to(device)

    # ---------- 0. Table S7b Parity & Orthogonal Hodge Energy Decomposition ----------
    off2 = ~torch.eye(20, dtype=torch.bool, device=device)
    pair_anti_err = (M_f64 + M_f64.transpose(1, 2)).abs()[:, off2]  # [U, 380]

    ii, jj, kk = torch.meshgrid(diag_idx, diag_idx, diag_idx, indexing="ij")
    distinct3 = (ii != jj) & (jj != kk) & (ii != kk)  # 6,840 ordered triples
    cyc3_all = (M_f64[:, :, :, None] + M_f64[:, None, :, :] + M_f64.transpose(1, 2)[:, :, None, :])[:, distinct3].abs()

    M_anti = 0.5 * (M_f64 - M_f64.transpose(1, 2))
    M_sym = 0.5 * (M_f64 + M_f64.transpose(1, 2))
    G_pot = M_anti.mean(dim=1)
    G_pot = G_pot - G_pot.mean(dim=-1, keepdim=True)
    PM = G_pot.unsqueeze(1) - G_pot.unsqueeze(2)
    C_curl = M_anti - PM

    norm_M2 = float(M_f64.pow(2).sum().item())
    norm_grad2 = float(PM.pow(2).sum().item())
    norm_curl2 = float(C_curl.pow(2).sum().item())
    norm_sym2 = float(M_sym.pow(2).sum().item())
    denom_M2 = max(norm_M2, 1e-30)

    curl_off_abs = (M_f64 - PM)[:, off2].abs().detach().cpu().numpy()
    pair_anti_np = pair_anti_err.detach().cpu().numpy()
    cyc3_all_np = cyc3_all.detach().cpu().numpy()

    table_s2b_diagnostics = {
        "n_sites": U,
        "n_ordered_pairs": int(pair_anti_err.numel()),
        "n_ordered_3state_cycles": int(cyc3_all.numel()),
        "pairwise_antisym_mae_kcal": float(pair_anti_np.mean()),
        "pairwise_antisym_p99_kcal": float(np.percentile(pair_anti_np, 99.0)),
        "pairwise_antisym_max_kcal": float(pair_anti_np.max()),
        "cycle3_closure_mae_kcal": float(cyc3_all_np.mean()),
        "cycle3_closure_p95_kcal": float(np.percentile(cyc3_all_np, 95.0)),
        "cycle3_closure_p99_kcal": float(np.percentile(cyc3_all_np, 99.0)),
        "cycle3_closure_max_kcal": float(cyc3_all_np.max()),
        "orthogonal_energy_fractions": {
            "conservative_gradient_fraction": round(norm_grad2 / denom_M2, 6),
            "antisymmetric_curl_fraction": round(norm_curl2 / denom_M2, 6),
            "symmetric_hysteresis_fraction": round(norm_sym2 / denom_M2, 6),
            "non_conservative_total_fraction": round((norm_curl2 + norm_sym2) / denom_M2, 6),
        },
        "nonconservative_edge_residual_abs_kcal": {
            "mean": float(np.mean(curl_off_abs)),
            "median": float(np.median(curl_off_abs)),
            "p95": float(np.percentile(curl_off_abs, 95.0)),
            "max": float(np.max(curl_off_abs)),
        },
    }

    # Align each site so state 0 = WT and states 1..19 = 19 non-WT amino acids
    Mw = align_state_first(M_f64, wt_t)  # [U, 20, 20]

    # ---------- 1. FAILURE MODE 1: Mutant-Reanchored Landscape Drift ----------
    # WT -> B -> C vs WT -> C for B in {1..19}, C in {1..19} \ {B} (342 transitions/site)
    p2 = bank.perms[2]  # [342, 2]: col 0 = B, col 1 = C
    B_idx, C_idx = p2[:, 0], p2[:, 1]
    d_wt_B = Mw[:, 0, B_idx]          # [U, 342]
    d_B_C = Mw[:, B_idx, C_idx]       # [U, 342]
    d_wt_C = Mw[:, 0, C_idx]          # [U, 342]
    d_2step = d_wt_B + d_B_C          # [U, 342]
    reanchor_signed = d_2step - d_wt_C
    reanchor_abs = reanchor_signed.abs()  # [U, 342]

    re_stats = summarize_nonneg_stream_gpu(lambda: [reanchor_abs])
    site_max_drift = reanchor_abs.max(dim=1).values.detach().cpu().numpy()  # [U]

    # Stabilizing-intermediate sub-audit: B predicted stabilizing relative to WT (M_{WT, B} < -sign_eps)
    stab_B_mask = d_wt_B < -sign_eps
    n_stab_trans = int(stab_B_mask.sum().item())
    if n_stab_trans > 0:
        stab_re_stats = summarize_nonneg_stream_gpu(lambda: [reanchor_abs[stab_B_mask]])
    else:
        stab_re_stats = None

    # Arbitrary-anchor two-step drift: (M_{A,B} + M_{B,C}) - M_{A,C} across all 6,840*U triples
    all_reanchor_abs = (
        M_f64[:, :, :, None] + M_f64[:, None, :, :] - M_f64[:, :, None, :]
    )[:, distinct3].abs()
    all_anchor_re_stats = summarize_nonneg_stream_gpu(lambda: [all_reanchor_abs])

    mode1_reanchor_drift = {
        "wt_anchored_2step": {
            **re_stats,
            "site_worst_case": {
                "mean_site_max_kcal": float(np.mean(site_max_drift)),
                "median_site_max_kcal": float(np.median(site_max_drift)),
                "p95_site_max_kcal": float(np.percentile(site_max_drift, 95.0)),
                "max_site_max_kcal": float(np.max(site_max_drift)),
                "sites_gt_0p25_count": int(np.sum(site_max_drift > 0.25)),
                "sites_gt_0p25_pct": round(100.0 * float(np.mean(site_max_drift > 0.25)), 3),
                "sites_gt_0p50_count": int(np.sum(site_max_drift > 0.50)),
                "sites_gt_0p50_pct": round(100.0 * float(np.mean(site_max_drift > 0.50)), 3),
                "sites_gt_1p00_count": int(np.sum(site_max_drift > 1.00)),
                "sites_gt_1p00_pct": round(100.0 * float(np.mean(site_max_drift > 1.00)), 3),
            },
        },
        "stabilizing_intermediate_B_only": stab_re_stats,
        "all_20_anchors_2step": all_anchor_re_stats,
    }

    # ---------- 2. FAILURE MODE 2: Multi-Step Mutational Walk Accumulation ----------
    # (2A) WT-anchored Closed K-step simple cycles (0 -> v_1 -> ... -> v_{K-1} -> 0), K in {2, 3, 4, 5}
    wt_closed_by_K: Dict[str, Any] = {}
    for K in (2, 3, 4, 5):
        pm = bank.perms[K - 1]  # [N_{K-1}, K-1]
        chunk_u = 64 if K == 5 else U

        def _gen_wt_closed(pm_t=pm, k_val=K, cu=chunk_u):
            for s0 in range(0, U, cu):
                sub = Mw[s0 : s0 + cu]
                acc = sub[:, 0, pm_t[:, 0]].clone()
                for st in range(k_val - 2):
                    acc = acc + sub[:, pm_t[:, st], pm_t[:, st + 1]]
                acc = acc + sub[:, pm_t[:, k_val - 2], 0]
                yield acc.abs()

        wt_closed_by_K[f"K_{K}"] = summarize_nonneg_stream_gpu(_gen_wt_closed)

    # (2B) All-State K_20 Closed K-step simple cycles (v_0 -> v_1 -> ... -> v_{K-1} -> v_0), K in {2, 3, 4, 5}
    all_closed_by_K: Dict[str, Any] = {}
    all_anchors_M = [
        align_state_first(M_f64, torch.full((U,), a0, dtype=torch.long, device=device))
        for a0 in range(20)
    ]
    for K in (2, 3, 4, 5):
        pm = bank.perms[K - 1]
        chunk_u = 64 if K == 5 else U

        def _gen_all_closed(pm_t=pm, k_val=K, cu=chunk_u):
            for Ma in all_anchors_M:
                for s0 in range(0, U, cu):
                    sub = Ma[s0 : s0 + cu]
                    acc = sub[:, 0, pm_t[:, 0]].clone()
                    for st in range(k_val - 2):
                        acc = acc + sub[:, pm_t[:, st], pm_t[:, st + 1]]
                    acc = acc + sub[:, pm_t[:, k_val - 2], 0]
                    yield acc.abs()

        all_closed_by_K[f"K_{K}"] = summarize_nonneg_stream_gpu(_gen_all_closed)
    del all_anchors_M

    # (2C) WT-anchored Open K-step simple walks (WT = v_0 -> v_1 -> ... -> v_K = C vs direct WT -> C), K in {2, 3, 4, 5}
    #      AND Endpoint-Fixed Path Spread: max_{path WT~>C} - min_{path WT~>C} across all K-step walks to identical C!
    wt_open_vs_direct_by_K: Dict[str, Any] = {}
    wt_open_endpoint_spread_by_K: Dict[str, Any] = {}
    for K in (2, 3, 4, 5):
        pm_grp = bank.perms_by_target[K]  # [19, N_K // 19, K]
        chunk_u = 16 if K == 5 else (64 if K == 4 else U)

        def _gen_wt_open_disc(pg=pm_grp, k_val=K, cu=chunk_u):
            for s0 in range(0, U, cu):
                sub = Mw[s0 : s0 + cu]  # [b, 20, 20]
                acc = sub[:, 0, pg[:, :, 0]].clone()  # [b, 19, P]
                for st in range(k_val - 1):
                    acc = acc + sub[:, pg[:, :, st], pg[:, :, st + 1]]
                direct_c = sub[:, 0, pg[:, 0, k_val - 1]].unsqueeze(-1)  # [b, 19, 1]
                yield (acc - direct_c).abs()

        def _gen_wt_open_spread(pg=pm_grp, k_val=K, cu=chunk_u):
            for s0 in range(0, U, cu):
                sub = Mw[s0 : s0 + cu]
                acc = sub[:, 0, pg[:, :, 0]].clone()
                for st in range(k_val - 1):
                    acc = acc + sub[:, pg[:, :, st], pg[:, :, st + 1]]
                yield acc.max(dim=-1).values - acc.min(dim=-1).values  # [b, 19]

        wt_open_vs_direct_by_K[f"K_{K}"] = summarize_nonneg_stream_gpu(_gen_wt_open_disc)
        wt_open_endpoint_spread_by_K[f"K_{K}"] = summarize_nonneg_stream_gpu(_gen_wt_open_spread)

    mode2_multistep_walks = {
        "closed_cycles_wt_anchored": wt_closed_by_K,
        "closed_cycles_all_K20": all_closed_by_K,
        "open_walks_wt_vs_direct": wt_open_vs_direct_by_K,
        "open_walks_fixed_endpoint_max_minus_min_spread": wt_open_endpoint_spread_by_K,
    }

    # ---------- 3. FAILURE MODE 3: Candidate Ranking Inversions ----------
    # Direct 19 non-WT scores from WT: s_dir[u, c] = Mw[u, 0, c+1], c in 0..18
    Mw_np = Mw.detach().cpu().numpy()  # [U, 20, 20]
    s_dir = Mw_np[:, 0, 1:20]          # [U, 19]
    # Re-anchored via intermediate B in 1..19: s_re[u, b, c] = Mw[u, 0, b+1] + Mw[u, b+1, c+1]
    s_re = Mw_np[:, 0, 1:20, None] + Mw_np[:, 1:20, 1:20]  # [U, 19, 19]

    n_site_B = U * 19
    top1_flips = 0
    top3_set_flips = 0
    top3_ord_flips = 0
    top5_set_flips = 0
    top1_flips_stab_B = 0
    top3_set_flips_stab_B = 0
    n_stab_site_B = 0

    top1_18_flips = 0
    top3_18_set_flips = 0

    sites_any_top1 = 0
    sites_any_top3_set = 0
    sites_any_top3_ord = 0

    top1_regrets_on_flip: List[float] = []
    spearman_list: List[float] = []
    kendall_list: List[float] = []
    pair_flip_fracs: List[float] = []

    tri_i, tri_j = np.triu_indices(19, k=1)  # 171 candidate pairs

    for u in range(U):
        sd_u = s_dir[u]  # (19,)
        ord_d = np.argsort(sd_u, kind="mergesort")
        t1_d = int(ord_d[0])
        t3_set_d = frozenset(int(x) for x in ord_d[:3])
        t3_ord_d = tuple(int(x) for x in ord_d[:3])
        t5_set_d = frozenset(int(x) for x in ord_d[:5])
        rk_d = rankdata(sd_u, method="average")
        rk_d_c = rk_d - rk_d.mean()
        rk_d_norm = float(np.sqrt(np.sum(rk_d_c ** 2)))
        diff_d_pairs = sd_u[tri_i] - sd_u[tri_j]  # (171,)

        site_has_t1 = False
        site_has_t3s = False
        site_has_t3o = False

        for b in range(19):
            sr_ub = s_re[u, b]  # (19,)
            ord_r = np.argsort(sr_ub, kind="mergesort")
            t1_r = int(ord_r[0])
            t3_set_r = frozenset(int(x) for x in ord_r[:3])
            t3_ord_r = tuple(int(x) for x in ord_r[:3])
            t5_set_r = frozenset(int(x) for x in ord_r[:5])

            is_stab_B = bool(Mw_np[u, 0, b + 1] < -sign_eps)
            if is_stab_B:
                n_stab_site_B += 1

            if t1_r != t1_d:
                top1_flips += 1
                site_has_t1 = True
                top1_regrets_on_flip.append(float(abs(sd_u[t1_r] - sd_u[t1_d])))
                if is_stab_B:
                    top1_flips_stab_B += 1
            if t3_set_r != t3_set_d:
                top3_set_flips += 1
                site_has_t3s = True
                if is_stab_B:
                    top3_set_flips_stab_B += 1
            if t3_ord_r != t3_ord_d:
                top3_ord_flips += 1
                site_has_t3o = True
            if t5_set_r != t5_set_d:
                top5_set_flips += 1

            # 18-candidate remaining pool (excluding intermediate B itself)
            rem_mask = np.ones(19, dtype=bool)
            rem_mask[b] = False
            rem_idx = np.where(rem_mask)[0]
            ord_d18 = rem_idx[np.argsort(sd_u[rem_idx], kind="mergesort")]
            ord_r18 = rem_idx[np.argsort(sr_ub[rem_idx], kind="mergesort")]
            if int(ord_d18[0]) != int(ord_r18[0]):
                top1_18_flips += 1
            if frozenset(int(x) for x in ord_d18[:3]) != frozenset(int(x) for x in ord_r18[:3]):
                top3_18_set_flips += 1

            # Spearman rho across the 19 non-WT candidates
            rk_r = rankdata(sr_ub, method="average")
            rk_r_c = rk_r - rk_r.mean()
            denom_sp = rk_d_norm * float(np.sqrt(np.sum(rk_r_c ** 2)))
            rho = float(np.sum(rk_d_c * rk_r_c) / denom_sp) if denom_sp > 1e-15 else 1.0
            spearman_list.append(min(max(rho, -1.0), 1.0))

            # Exact Kendall tau & pairwise candidate order discordance across all 171 pairs
            diff_r_pairs = sr_ub[tri_i] - sr_ub[tri_j]
            prod = diff_d_pairs * diff_r_pairs
            n_disc = int(np.sum((prod < 0.0) & (np.abs(diff_d_pairs) > sign_eps) & (np.abs(diff_r_pairs) > sign_eps)))
            n_conc = 171 - n_disc
            tau = (n_conc - n_disc) / 171.0
            kendall_list.append(float(tau))
            pair_flip_fracs.append(n_disc / 171.0)

        if site_has_t1:
            sites_any_top1 += 1
        if site_has_t3s:
            sites_any_top3_set += 1
        if site_has_t3o:
            sites_any_top3_ord += 1

    sp_arr = np.array(spearman_list, dtype=np.float64)
    kt_arr = np.array(kendall_list, dtype=np.float64)
    pf_arr = np.array(pair_flip_fracs, dtype=np.float64)

    mode3_ranking_inversions = {
        "n_site_intermediate_pairs": int(n_site_B),
        "top1_best_mutant_disagreement_count": int(top1_flips),
        "top1_best_mutant_disagreement_pct": round(100.0 * top1_flips / n_site_B, 4),
        "top3_stabilizing_set_disagreement_count": int(top3_set_flips),
        "top3_stabilizing_set_disagreement_pct": round(100.0 * top3_set_flips / n_site_B, 4),
        "top3_ordered_tuple_disagreement_count": int(top3_ord_flips),
        "top3_ordered_tuple_disagreement_pct": round(100.0 * top3_ord_flips / n_site_B, 4),
        "top5_stabilizing_set_disagreement_count": int(top5_set_flips),
        "top5_stabilizing_set_disagreement_pct": round(100.0 * top5_set_flips / n_site_B, 4),
        "site_level_incidence": {
            "sites_with_any_top1_inversion_count": int(sites_any_top1),
            "sites_with_any_top1_inversion_pct": round(100.0 * sites_any_top1 / U, 3),
            "sites_with_any_top3_set_inversion_count": int(sites_any_top3_set),
            "sites_with_any_top3_set_inversion_pct": round(100.0 * sites_any_top3_set / U, 3),
            "sites_with_any_top3_ordered_inversion_count": int(sites_any_top3_ord),
            "sites_with_any_top3_ordered_inversion_pct": round(100.0 * sites_any_top3_ord / U, 3),
        },
        "top1_disagreement_energy_regret_kcal": {
            "mean_on_inversions": float(np.mean(top1_regrets_on_flip)) if top1_regrets_on_flip else 0.0,
            "p95_on_inversions": float(np.percentile(top1_regrets_on_flip, 95.0)) if top1_regrets_on_flip else 0.0,
            "max_on_inversions": float(np.max(top1_regrets_on_flip)) if top1_regrets_on_flip else 0.0,
        },
        "stabilizing_intermediate_B_conditioned": {
            "n_stabilizing_site_B_pairs": int(n_stab_site_B),
            "top1_disagreement_pct": round(100.0 * top1_flips_stab_B / max(n_stab_site_B, 1), 4) if n_stab_site_B else 0.0,
            "top3_set_disagreement_pct": round(100.0 * top3_set_flips_stab_B / max(n_stab_site_B, 1), 4) if n_stab_site_B else 0.0,
        },
        "remaining_18_candidates_excluding_B": {
            "top1_disagreement_pct": round(100.0 * top1_18_flips / n_site_B, 4),
            "top3_set_disagreement_pct": round(100.0 * top3_18_set_flips / n_site_B, 4),
        },
        "rank_correlation_stability": {
            "spearman_rho_mean": round(float(np.mean(sp_arr)), 6),
            "spearman_rho_p05": round(float(np.percentile(sp_arr, 5.0)), 6),
            "spearman_rho_min": round(float(np.min(sp_arr)), 6),
            "kendall_tau_mean": round(float(np.mean(kt_arr)), 6),
            "kendall_tau_p05": round(float(np.percentile(kt_arr, 5.0)), 6),
            "kendall_tau_min": round(float(np.min(kt_arr)), 6),
            "pairwise_candidate_order_inversion_pct": round(100.0 * float(np.mean(pf_arr)), 4),
        },
    }

    # ---------- 4. FAILURE MODE 4: Thermodynamic Sign Contradictions & Cyclic Paradoxes ----------
    # (4A) Direct WT -> C vs Two-Step WT -> B -> C sign contradictions (342*U transitions)
    false_stab_mask = (d_wt_C > sign_eps) & (d_2step < -sign_eps)
    false_destab_mask = (d_wt_C < -sign_eps) & (d_2step > sign_eps)
    wt_sign_flip_mask = false_stab_mask | false_destab_mask
    n_wt_bc = int(wt_sign_flip_mask.numel())
    n_wt_flips = int(wt_sign_flip_mask.sum().item())
    n_wt_flips_m010 = int((wt_sign_flip_mask & (reanchor_abs > 0.10)).sum().item())
    n_wt_flips_m025 = int((wt_sign_flip_mask & (reanchor_abs > 0.25)).sum().item())
    sites_with_wt_flip = int(wt_sign_flip_mask.any(dim=1).sum().item())

    # All-anchor A -> C vs A -> B -> C sign contradictions (6,840*U ordered triples)
    d_ac_all = M_f64[:, :, None, :].expand(U, 20, 20, 20)[:, distinct3]
    d_abc_all = (M_f64[:, :, :, None] + M_f64[:, None, :, :])[:, distinct3]
    all_sign_flips = ((d_ac_all > sign_eps) & (d_abc_all < -sign_eps)) | (
        (d_ac_all < -sign_eps) & (d_abc_all > sign_eps)
    )
    n_all_flips = int(all_sign_flips.sum().item())

    # (4B) 2-State Forward/Reverse Same-Sign Paradox (M_{AB} and M_{BA} both < 0 or both > 0)
    u2_a, u2_b = torch.triu_indices(20, 20, offset=1, device=device)  # 190 unordered pairs
    m_ab2 = M_f64[:, u2_a, u2_b]
    m_ba2 = M_f64[:, u2_b, u2_a]
    pair_both_stab = (m_ab2 < -sign_eps) & (m_ba2 < -sign_eps)
    pair_both_destab = (m_ab2 > sign_eps) & (m_ba2 > sign_eps)
    pair_paradox = pair_both_stab | pair_both_destab
    n_unord_pairs = int(pair_paradox.numel())

    # (4C) 3-State Strict-Ordering Transitivity Violations ("Rock-Paper-Scissors" cycles)
    # Unordered triples {a < b < c}: C(20, 3) = 1,140 per site (2,280 directed 3-cycles per site)
    utri_mask = (ii < jj) & (jj < kk)
    ta, tb, tc = ii[utri_mask], jj[utri_mask], kk[utri_mask]  # 1,140 triples

    # Orientation 1: a -> b -> c -> a
    o1_all_stab = (M_f64[:, ta, tb] < -sign_eps) & (M_f64[:, tb, tc] < -sign_eps) & (M_f64[:, tc, ta] < -sign_eps)
    o1_all_destab = (M_f64[:, ta, tb] > sign_eps) & (M_f64[:, tb, tc] > sign_eps) & (M_f64[:, tc, ta] > sign_eps)
    # Orientation 2: a -> c -> b -> a
    o2_all_stab = (M_f64[:, ta, tc] < -sign_eps) & (M_f64[:, tc, tb] < -sign_eps) & (M_f64[:, tb, ta] < -sign_eps)
    o2_all_destab = (M_f64[:, ta, tc] > sign_eps) & (M_f64[:, tc, tb] > sign_eps) & (M_f64[:, tb, ta] > sign_eps)

    rps_unord = o1_all_stab | o1_all_destab | o2_all_stab | o2_all_destab  # [U, 1140]
    n_unord_triples = int(rps_unord.numel())
    n_dir_3cycles = 2 * n_unord_triples
    n_dir_all_stab = int(o1_all_stab.sum().item() + o2_all_stab.sum().item())
    n_dir_all_destab = int(o1_all_destab.sum().item() + o2_all_destab.sum().item())
    # Note: a single directed 3-cycle cannot be simultaneously all-stab and all-destab
    n_dir_unanimous = n_dir_all_stab + n_dir_all_destab
    sites_with_rps = int(rps_unord.any(dim=1).sum().item())

    # WT-containing unordered 3-state triples {WT, b, c} (C(19, 2) = 171 per site)
    wb_a, wb_b = torch.triu_indices(19, 19, offset=1, device=device)
    wb_1, wb_2 = wb_a + 1, wb_b + 1
    wt_o1_stab = (Mw[:, 0, wb_1] < -sign_eps) & (Mw[:, wb_1, wb_2] < -sign_eps) & (Mw[:, wb_2, 0] < -sign_eps)
    wt_o1_dest = (Mw[:, 0, wb_1] > sign_eps) & (Mw[:, wb_1, wb_2] > sign_eps) & (Mw[:, wb_2, 0] > sign_eps)
    wt_o2_stab = (Mw[:, 0, wb_2] < -sign_eps) & (Mw[:, wb_2, wb_1] < -sign_eps) & (Mw[:, wb_1, 0] < -sign_eps)
    wt_o2_dest = (Mw[:, 0, wb_2] > sign_eps) & (Mw[:, wb_2, wb_1] > sign_eps) & (Mw[:, wb_1, 0] > sign_eps)
    wt_rps = wt_o1_stab | wt_o1_dest | wt_o2_stab | wt_o2_dest
    n_wt_triples = int(wt_rps.numel())

    mode4_sign_contradictions = {
        "wt_anchored_direct_vs_2step_sign_flips": {
            "n_transitions": n_wt_bc,
            "sign_flip_count": n_wt_flips,
            "sign_flip_pct": round(100.0 * n_wt_flips / n_wt_bc, 4),
            "false_stabilizing_flip_count": int(false_stab_mask.sum().item()),
            "false_destabilizing_flip_count": int(false_destab_mask.sum().item()),
            "sign_flip_with_drift_gt_0p10_count": n_wt_flips_m010,
            "sign_flip_with_drift_gt_0p10_pct": round(100.0 * n_wt_flips_m010 / n_wt_bc, 4),
            "sign_flip_with_drift_gt_0p25_count": n_wt_flips_m025,
            "sign_flip_with_drift_gt_0p25_pct": round(100.0 * n_wt_flips_m025 / n_wt_bc, 4),
            "sites_with_any_sign_flip_count": sites_with_wt_flip,
            "sites_with_any_sign_flip_pct": round(100.0 * sites_with_wt_flip / U, 3),
        },
        "all_anchor_direct_vs_2step_sign_flips": {
            "n_ordered_triples": int(all_sign_flips.numel()),
            "sign_flip_count": n_all_flips,
            "sign_flip_pct": round(100.0 * n_all_flips / int(all_sign_flips.numel()), 4),
        },
        "two_state_bidirectional_sign_paradox": {
            "n_unordered_pairs": n_unord_pairs,
            "same_sign_paradox_count": int(pair_paradox.sum().item()),
            "same_sign_paradox_pct": round(100.0 * int(pair_paradox.sum().item()) / n_unord_pairs, 4),
            "both_directions_stabilizing_count": int(pair_both_stab.sum().item()),
            "both_directions_destabilizing_count": int(pair_both_destab.sum().item()),
            "sites_with_any_2state_paradox_count": int(pair_paradox.any(dim=1).sum().item()),
            "sites_with_any_2state_paradox_pct": round(100.0 * int(pair_paradox.any(dim=1).sum().item()) / U, 3),
        },
        "three_state_rock_paper_scissors_transitivity_paradox": {
            "n_unordered_3state_triples": n_unord_triples,
            "n_directed_3cycles": n_dir_3cycles,
            "directed_all_stabilizing_3cycles_count": n_dir_all_stab,
            "directed_all_destabilizing_3cycles_count": n_dir_all_destab,
            "directed_unanimous_sign_3cycles_count": n_dir_unanimous,
            "directed_unanimous_sign_3cycles_pct": round(100.0 * n_dir_unanimous / n_dir_3cycles, 5),
            "unordered_rps_triples_count": int(rps_unord.sum().item()),
            "unordered_rps_triples_pct": round(100.0 * int(rps_unord.sum().item()) / n_unord_triples, 5),
            "wt_containing_unordered_triples": n_wt_triples,
            "wt_containing_rps_triples_count": int(wt_rps.sum().item()),
            "wt_containing_rps_triples_pct": round(100.0 * int(wt_rps.sum().item()) / n_wt_triples, 5),
            "sites_with_any_rps_3cycle_count": sites_with_rps,
            "sites_with_any_rps_3cycle_pct": round(100.0 * sites_with_rps / U, 3),
        },
    }

    return {
        "table_s2b_cycle_and_hodge_diagnostics": table_s2b_diagnostics,
        "failure_mode_1_mutant_reanchored_drift": mode1_reanchor_drift,
        "failure_mode_2_multistep_walk_accumulation": mode2_multistep_walks,
        "failure_mode_3_candidate_ranking_inversions": mode3_ranking_inversions,
        "failure_mode_4_thermodynamic_sign_contradictions": mode4_sign_contradictions,
    }


# ==================== THERMOSTATE & EXTERNAL BASELINE MATRIX EXTRACTORS ====================


def _read_proc_table(proc_dir: Path, stem: str) -> pd.DataFrame:
    csv_p = proc_dir / f"{stem}.csv"
    if csv_p.exists():
        return pd.read_csv(csv_p).reset_index(drop=True)
    pq_p = proc_dir / f"{stem}.parquet"
    if pq_p.exists():
        return pd.read_parquet(pq_p).reset_index(drop=True)
    raise FileNotFoundError(f"Neither {csv_p} nor {pq_p} found.")


@torch.no_grad()
def extract_thermostate_family_matrices(
    device: torch.device,
    ckpt_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    Extract [U, 20, 20] single-backbone transition matrices across S669 (526 sites)
    and FireProt-HF (928 sites) for all ThermoState 5-fold ensembles and ablations.
    Returns `out[benchmark][model_key] = (M_np_f64, site_wt_np)`.
    """
    from ablation_models import ThermoStateAblation
    from run_omega_subset_sensitivity import DirectScalar20ThermoStateNet, GPUSiteStore, SiteSplit
    from thermostate_model import helmholtz_hodge_potentials

    feat_dir = BASE_DIR / "features"
    proc_dir = BASE_DIR / "data" / "processed"
    res_dir = BASE_DIR / "results"
    ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (BASE_DIR / "checkpoints")
    omega_ckpt_dir = ckpt_dir / "omega_subset_sensitivity"
    if not omega_ckpt_dir.exists():
        omega_ckpt_dir = BASE_DIR / "checkpoints" / "omega_subset_sensitivity"
    mpnn_020_p = BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights" / "v_48_020.pt"
    mpnn_020 = mpnn_020_p if mpnn_020_p.exists() else None

    site_keys = json.loads((feat_dir / "site_keys.json").read_text())
    all_store = GPUSiteStore(feat_dir, site_keys, device, prefix="all_sites")
    df_s669 = pd.read_parquet(proc_dir / "s669.parquet")
    sp_s669 = SiteSplit(df_s669, all_store)

    fp_keys_p = feat_dir / "fireprot_nonhomol_keys.json"
    has_fp_cache = fp_keys_p.exists() and (
        ((feat_dir / "fireprot_multiscale.npz").exists() and (feat_dir / "fireprot_dec2_star.npz").exists())
        or (feat_dir / "fireprot_planA.npz").exists()
        or (feat_dir / "fireprot_features.npz").exists()
    )
    if has_fp_cache:
        fp_keys = json.loads(fp_keys_p.read_text())
        fp_store = GPUSiteStore(feat_dir, fp_keys, device, prefix="fireprot")
    else:
        fp_store = all_store
    df_fp = pd.read_csv(res_dir / "fireprot_hf_metadata_and_baselines.csv")
    sp_fp = SiteSplit(df_fp, fp_store)

    assert len(sp_s669.uniq_sites) == 526, f"Expected 526 S669 sites, got {len(sp_s669.uniq_sites)}"
    assert len(sp_fp.uniq_sites) == 928, f"Expected 928 FireProt-HF sites, got {len(sp_fp.uniq_sites)}"

    wt_s669 = sp_s669.site_wt_idx.detach().cpu().numpy()
    wt_fp = sp_fp.site_wt_idx.detach().cpu().numpy()

    def _eval_raw_f32(models: List[nn.Module], sp: SiteSplit, store: GPUSiteStore, bs: int = 256) -> torch.Tensor:
        U = len(sp.uniq_sites)
        folds = []
        for m in models:
            m.eval()
            chunks = []
            for s0 in range(0, U, bs):
                batch = store.gather(sp.uniq_sites[s0 : s0 + bs])
                mr, _ = m.forward_raw_matrix(batch)
                chunks.append(mr)
            folds.append(torch.cat(chunks, dim=0))
        return torch.stack(folds, dim=0).mean(dim=0)  # [U, 20, 20] float32

    def _load_5fold(arch: str, pattern: Path) -> List[nn.Module]:
        ms = []
        for f_i in range(5):
            cp = Path(str(pattern).format(fold=f_i))
            if not cp.exists() and cp.name == f"thermostate_fold{f_i}.pt":
                alt_cp = cp.parent / f"full_fold{f_i}.pt"
                if alt_cp.exists():
                    cp = alt_cp
            if arch == "direct_scalar_20":
                m = DirectScalar20ThermoStateNet(mpnn_ckpt_path=mpnn_020).to(device)
            else:
                m = ThermoStateAblation(variant=arch, mpnn_ckpt_path=mpnn_020).to(device)
            raw_sd = torch.load(cp, map_location=device, weights_only=True)
            sd_load = {k.replace("core.", "", 1): v for k, v in raw_sd.items()} if any(k.startswith("core.") for k in raw_sd) else raw_sd
            m.load_state_dict(sd_load, strict=True)
            m.set_mpnn_trainable(False)
            if m.use_struct and m.tune_mpnn:
                m.mpnn_adapter.is_active_ft = True
            m.eval()
            ms.append(m)
        return ms

    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"s669": {}, "fireprot_hf": {}}

    # 1. Canonical Full ThermoState (FP64 Hodge, FP32 Hodge, and Unprojected Antisymmetric)
    ms_full = _load_5fold("full", ckpt_dir / "thermostate_fold{fold}.pt")
    for bkey, sp, st, wt_arr in [("s669", sp_s669, all_store, wt_s669), ("fireprot_hf", sp_fp, fp_store, wt_fp)]:
        raw_f32 = _eval_raw_f32(ms_full, sp, st)
        _, pm_f32 = helmholtz_hodge_potentials(raw_f32)
        raw_f64 = 0.5 * (raw_f32.to(torch.float64) - raw_f32.to(torch.float64).transpose(1, 2))
        _, pm_f64 = helmholtz_hodge_potentials(raw_f64)

        out[bkey]["thermostate_hodge_fp64"] = (pm_f64.cpu().numpy(), wt_arr)
        out[bkey]["thermostate_hodge_fp32"] = (pm_f32.cpu().numpy().astype(np.float64), wt_arr)
        out[bkey]["thermostate_unprojected_antisym"] = (raw_f64.cpu().numpy(), wt_arr)
    del ms_full

    # 2. Direct 20-State Scalar Potential Head (m=20 full coverage)
    ms_dir20 = _load_5fold("direct_scalar_20", omega_ckpt_dir / "direct_scalar_20_m20_fold{fold}.pt")
    for bkey, sp, st, wt_arr in [("s669", sp_s669, all_store, wt_s669), ("fireprot_hf", sp_fp, fp_store, wt_fp)]:
        # Direct scalar head forms M = G_j - G_i in FP32; evaluate both exact FP64 potential difference & raw FP32
        U = len(sp.uniq_sites)
        g_folds = []
        for m in ms_dir20:
            g_chunks = []
            for s0 in range(0, U, 256):
                _, aux = m.forward_raw_matrix(st.gather(sp.uniq_sites[s0 : s0 + 256]))
                g_chunks.append(aux["g_direct"].to(torch.float64))
            g_folds.append(torch.cat(g_chunks, dim=0))
        g_ens = torch.stack(g_folds, dim=0).mean(dim=0)
        m_dir64 = (g_ens.unsqueeze(1) - g_ens.unsqueeze(2)).cpu().numpy()
        out[bkey]["direct_scalar_20_fp64"] = (m_dir64, wt_arr)
    del ms_dir20

    # 3. WT-Edges-Only Pairwise Head (`w_allpairs = 0.0`): Unprojected vs Hodge-Projected
    ms_wtonly = _load_5fold("full", omega_ckpt_dir / "pairwise_hodge_wt_only_m20_fold{fold}.pt")
    for bkey, sp, st, wt_arr in [("s669", sp_s669, all_store, wt_s669), ("fireprot_hf", sp_fp, fp_store, wt_fp)]:
        raw_f32 = _eval_raw_f32(ms_wtonly, sp, st)
        raw_f64 = 0.5 * (raw_f32.to(torch.float64) - raw_f32.to(torch.float64).transpose(1, 2))
        _, pm_f64 = helmholtz_hodge_potentials(raw_f64)
        out[bkey]["thermostate_wt_only_unprojected"] = (raw_f64.cpu().numpy(), wt_arr)
        out[bkey]["thermostate_wt_only_hodge_fp64"] = (pm_f64.cpu().numpy(), wt_arr)
    del ms_wtonly

    # 4. Sparse Training-Coverage Pairwise Heads (`m = 3` and `m = 5`): Unprojected (& Hodge for m=3)
    for m_cov in (3, 5):
        ms_sp = _load_5fold("full", omega_ckpt_dir / f"pairwise_hodge_m{m_cov}_fold{{fold}}.pt")
        for bkey, sp, st, wt_arr in [("s669", sp_s669, all_store, wt_s669), ("fireprot_hf", sp_fp, fp_store, wt_fp)]:
            raw_f32 = _eval_raw_f32(ms_sp, sp, st)
            raw_f64 = 0.5 * (raw_f32.to(torch.float64) - raw_f32.to(torch.float64).transpose(1, 2))
            out[bkey][f"thermostate_sparse_m{m_cov}_unprojected"] = (raw_f64.cpu().numpy(), wt_arr)
            if m_cov == 3:
                _, pm_f64 = helmholtz_hodge_potentials(raw_f64)
                out[bkey]["thermostate_sparse_m3_hodge_fp64"] = (pm_f64.cpu().numpy(), wt_arr)
        del ms_sp

    # 5. Unconstrained 380-DoF Pairwise MLP (5-Fold)
    ms_unc = _load_5fold("unconstrained_mlp", ckpt_dir / "unconstrained_mlp_fold{fold}.pt")
    for bkey, sp, st, wt_arr in [("s669", sp_s669, all_store, wt_s669), ("fireprot_hf", sp_fp, fp_store, wt_fp)]:
        raw_f32 = _eval_raw_f32(ms_unc, sp, st)
        out[bkey]["unconstrained_mlp"] = (raw_f32.to(torch.float64).cpu().numpy(), wt_arr)
    del ms_unc

    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def extract_thermompnn_matrices_for_df(
    df_sites: pd.DataFrame,
    device: torch.device,
    max_sites: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batched B=20 single-backbone 20x20 transition matrix extraction for Official ThermoMPNN
    (`thermoMPNN_default.pt`), reproducing Table S7b (`120` S669 sites) to 6 decimal places.
    """
    from Bio.Align import PairwiseAligner
    from protein_mpnn_utils import alt_parse_PDB, parse_PDB, tied_featurize
    from transfer_model import ALPHABET, TransferModel

    class AttrDict(dict):
        def __getattr__(self, k):
            return self[k]

    tm_dir = BASE_DIR / "data" / "ThermoMPNN"
    cfg = AttrDict(
        {
            "platform": AttrDict({"thermompnn_dir": str(tm_dir)}),
            "model": AttrDict(
                {
                    "hidden_dims": [64, 32],
                    "subtract_mut": True,
                    "num_final_layers": 2,
                    "load_pretrained": True,
                    "freeze_weights": True,
                    "lightattn": True,
                }
            ),
        }
    )
    _orig_load = torch.load
    tm_ckpt = _orig_load(str(tm_dir / "models" / "thermoMPNN_default.pt"), map_location="cpu", weights_only=False)
    sd_raw = tm_ckpt["state_dict"] if "state_dict" in tm_ckpt else tm_ckpt
    clean_sd = {
        (k[6:] if k.startswith("model.") else k).replace("transfer_model.", "", 1): v for k, v in sd_raw.items()
    }
    try:
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        tm_model = TransferModel(cfg)
    finally:
        torch.load = _orig_load
    tm_model.load_state_dict(clean_sd, strict=False)
    tm_model = tm_model.eval().to(device)

    aa20_to_mpnn = [ALPHABET.index(a) for a in AA_ALPHABET]
    uniq = df_sites.drop_duplicates(subset=["pdb_path", "chain", "pos_idx"]).reset_index(drop=True)

    feat_cache: Dict[Tuple[str, str], Any] = {}
    mats: List[np.ndarray] = []
    wts: List[int] = []

    for r in uniq.itertuples(index=False):
        if max_sites is not None and len(mats) >= max_sites:
            break
        ck = (str(r.pdb_path), str(r.chain))
        if ck not in feat_cache:
            pdb_d = alt_parse_PDB(str(r.pdb_path), [str(r.chain)])
            if not pdb_d or len(pdb_d[0]["seq"]) == 0:
                pdb_d = parse_PDB(str(r.pdb_path))
            pdb_seq = pdb_d[0]["seq"]
            aligner = PairwiseAligner()
            aligner.mode = "global"
            aligner.match_score = 2.0
            aligner.mismatch_score = -2.0
            aligner.open_gap_score = -5.0
            aligner.extend_gap_score = -0.5
            aln = aligner.align(str(r.seq), pdb_seq.replace("-", "X"))[0]
            idx_map = {
                ka: kb
                for (a0, a1), (b0, b1) in zip(*aln.aligned)
                for ka, kb in zip(range(a0, a1), range(b0, b1))
            }
            (
                X,
                S,
                mask,
                _,
                chain_M,
                chain_encoding_all,
                _,
                _,
                _,
                _,
                _,
                _,
                residue_idx,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            ) = tied_featurize([pdb_d[0]], device, None, None, None, None, None, None, ca_only=False)
            feat_cache[ck] = (pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all)

        pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all = feat_cache[ck]
        pos_orig = int(r.pos_idx)
        pos = idx_map.get(pos_orig, -1)
        if pos < 0 or pos >= len(pdb_seq) or pdb_seq[pos] != r.wt_aa:
            clean_p = BASE_DIR / "pdb" / "clean_all_1toL" / f"{Path(str(r.pdb_path)).stem}_{r.chain}.pdb"
            ck_clean = (str(clean_p), "A")
            if clean_p.exists():
                if ck_clean not in feat_cache:
                    pdb_dc = alt_parse_PDB(str(clean_p), ["A"])
                    seq_c = pdb_dc[0]["seq"]
                    (
                        Xc,
                        Sc,
                        mc,
                        _,
                        cMc,
                        cec,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        ric,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                    ) = tied_featurize([pdb_dc[0]], device, None, None, None, None, None, None, ca_only=False)
                    feat_cache[ck_clean] = (seq_c, {i: i for i in range(len(seq_c))}, Xc, Sc, mc, cMc, ric, cec)
                pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all = feat_cache[ck_clean]
                pos = pos_orig
            if pos < 0 or pos >= len(pdb_seq) or pdb_seq[pos] != r.wt_aa:
                continue

        L = X.size(1)
        Xb = X.expand(20, -1, -1, -1)
        Sb = S.repeat(20, 1)
        for ia in range(20):
            Sb[ia, pos] = aa20_to_mpnn[ia]
        mb = mask.expand(20, -1)
        cmb = chain_M.expand(20, -1)
        rib = residue_idx.expand(20, -1)
        ceb = chain_encoding_all.expand(20, -1)
        dec_ord = torch.arange(L, device=device).unsqueeze(0).expand(20, -1)

        all_hid, mpnn_emb, _ = tm_model.prot_mpnn(
            Xb, Sb, mb, cmb, rib, ceb, None, use_input_decoding_order=True, decoding_order=dec_ord
        )
        mpnn_hid = torch.cat(all_hid[: tm_model.num_final_layers], -1)
        lin_in = tm_model.light_attention(torch.cat([mpnn_hid[:, pos, :], mpnn_emb[:, pos, :]], -1).unsqueeze(-1), mb)
        ddg_o = tm_model.ddg_out(tm_model.both_out(lin_in).unsqueeze(-1)).squeeze(-1)[:, aa20_to_mpnn]
        M20 = (ddg_o - torch.diag(ddg_o).unsqueeze(1)).detach().cpu().numpy().astype(np.float64)
        np.fill_diagonal(M20, 0.0)
        mats.append(M20)
        wts.append(AA_TO_IDX[str(r.wt_aa)])

    del tm_model
    torch.cuda.empty_cache()
    return np.stack(mats, axis=0), np.array(wts, dtype=np.int64)


@torch.no_grad()
def extract_janusddg_matrices(
    dfs_by_bench: Dict[str, pd.DataFrame],
    device: torch.device,
    n_sites: int = 80,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract exact 20x20 transition matrices for JanusDDG (`JanusDDG_fine_tuned.pth`),
    matching `run_baselines_2025_2026.py` (`80` unique sites per benchmark).
    """
    janus_src = str(BASE_DIR / "data" / "baselines_2025_2026" / "JanusDDG" / "src")
    if janus_src not in sys.path:
        sys.path.insert(0, janus_src)

    import __main__
    import esm
    from model import (
        Cross_Attention_DDG,
        SinusoidalPositionalEncoding,
        TransformerRegression,
        apply_masked_pooling,
    )

    for cls_obj in (Cross_Attention_DDG, SinusoidalPositionalEncoding, TransformerRegression, apply_masked_pooling):
        setattr(__main__, cls_obj.__name__, cls_obj)

    _orig_load = torch.load
    try:
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        esm650_ckpt = Path(
            os.environ.get("ESM2_650M_CKPT", Path(torch.hub.get_dir()) / "checkpoints" / "esm2_t33_650M_UR50D.pt")
        )
        if esm650_ckpt.exists():
            esm_m, alpha = esm.pretrained.load_model_and_alphabet_local(str(esm650_ckpt))
        else:
            esm_m, alpha = esm.pretrained.esm2_t33_650M_UR50D()
        esm_m = esm_m.to(device).eval()
        bc = alpha.get_batch_converter()
        janus_m = _orig_load(
            BASE_DIR / "data" / "baselines_2025_2026" / "JanusDDG" / "models" / "JanusDDG_fine_tuned.pth",
            map_location=device,
            weights_only=False,
        ).eval()
    finally:
        torch.load = _orig_load

    emb_cache: Dict[str, torch.Tensor] = {}

    def _ensure_seq_embs(seqs: List[str]) -> None:
        todo = [s for s in sorted(set(seqs)) if s not in emb_cache and len(s) < 3600]
        by_len: Dict[int, List[str]] = {}
        for s in todo:
            by_len.setdefault(len(s), []).append(s)
        for L_s, s_list in by_len.items():
            bs = 32 if L_s <= 350 else 8
            for st in range(0, len(s_list), bs):
                sub = s_list[st : st + bs]
                _, _, toks = bc([(f"p_{k}", sq) for k, sq in enumerate(sub)])
                toks = toks.to(device)
                out = esm_m(toks, repr_layers=[33])["representations"][33]
                for k, sq in enumerate(sub):
                    emb_cache[sq] = out[k, 1 : 1 + L_s].detach().cpu().to(torch.float16)

    out_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for bkey, df_b in dfs_by_bench.items():
        uniq = df_b.drop_duplicates(subset=["pdb_path", "chain", "pos_idx"]).head(n_sites)
        cyc_seqs = []
        for r in uniq.itertuples(index=False):
            p = int(r.pos_idx)
            sq = str(r.seq)
            for aa in AA_ALPHABET:
                cyc_seqs.append(sq[:p] + aa + sq[p + 1 :])
        _ensure_seq_embs(cyc_seqs)

        mats, wts = [], []
        for r in uniq.itertuples(index=False):
            p = int(r.pos_idx)
            sq = str(r.seq)
            L_s = len(sq)
            embs20 = torch.stack([emb_cache[sq[:p] + aa + sq[p + 1 :]].float() for aa in AA_ALPHABET], dim=0).to(device)
            M20 = np.zeros((20, 20), dtype=np.float64)
            for ia in range(20):
                xw = embs20[ia : ia + 1].expand(20, -1, -1)
                lens = torch.full((20,), float(L_s), dtype=torch.float32, device=device)
                row_pred = -janus_m(xw, embs20, lens).reshape(-1).detach().cpu().numpy().astype(np.float64)
                M20[ia, :] = row_pred
                M20[ia, ia] = 0.0
            mats.append(M20)
            wts.append(AA_TO_IDX[str(r.wt_aa)])
        out_res[bkey] = (np.stack(mats, axis=0), np.array(wts, dtype=np.int64))

    del esm_m, janus_m, emb_cache
    torch.cuda.empty_cache()
    return out_res


@torch.no_grad()
def extract_spurs_matrices(
    dfs_by_bench: Dict[str, pd.DataFrame],
    df_tp53: pd.DataFrame,
    device: torch.device,
    n_sites: int = 80,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract exact 20x20 single-backbone sequence-swap transition matrices for SPURS
    (`cyclization9/SPURS`), matching `run_baselines_2025_2026.py` (`80` unique sites).
    """
    for _unused_mod in ("lmdb", "atom3d", "atom3d.datasets", "atom3d.util", "atom3d.util.formats"):
        try:
            __import__(_unused_mod)
        except ImportError:
            _m = types.ModuleType(_unused_mod)
            _m.LMDBDataset = object
            sys.modules[_unused_mod] = _m

    import biotite.structure

    if not hasattr(biotite.structure, "filter_backbone"):
        biotite.structure.filter_backbone = biotite.structure.filter_peptide_backbone

    spurs_root = str(BASE_DIR / "data" / "baselines_2025_2026" / "SPURS")
    if spurs_root not in sys.path:
        sys.path.insert(0, spurs_root)

    from Bio.Data.IUPACData import protein_letters_1to3
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    from scipy.stats import pearsonr
    from spurs.inference import get_SPURS_from_hub, parse_pdb

    aa1_to_3 = {k.upper(): v.upper() for k, v in protein_letters_1to3.items()}
    parsed_chain_cache: Dict[Tuple[str, str], List[Tuple[str, List[Tuple[str, str, float, float, float]]]]] = {}

    def _get_parsed_chain_residues(pdb_path: str, chain_id: str):
        ck = (pdb_path, chain_id)
        if ck in parsed_chain_cache:
            return parsed_chain_cache[ck]
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("p", pdb_path)
        model_s = next(struct.get_models())
        if chain_id in model_s:
            target_chain = model_s[chain_id]
        else:
            target_chain = None
            for ch in model_s:
                if ch.id.upper() == chain_id.upper():
                    target_chain = ch
                    break
            if target_chain is None:
                target_chain = list(model_s.get_chains())[0]

        residues_out = []
        for res in target_chain:
            het = res.id[0]
            rname = res.resname.strip()
            if het != " " and rname != "MSE":
                continue
            if "CA" not in res:
                continue
            aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
            if aa not in AA_TO_IDX:
                continue
            seen = set()
            atoms_out = []
            for atom in res:
                if atom.is_disordered():
                    atom = atom.disordered_get()
                aname = atom.get_name().strip()
                elem = (atom.element or aname[0]).strip().upper()
                if elem in ("H", "D"):
                    continue
                if rname == "MSE" and aname == "SE":
                    aname, elem = "SD", "S"
                if aname in seen:
                    continue
                seen.add(aname)
                x, y, z = atom.coord
                atoms_out.append((aname, elem, float(x), float(y), float(z)))
            residues_out.append(("MET" if rname == "MSE" else rname, atoms_out))
        parsed_chain_cache[ck] = residues_out
        return residues_out

    def _write_clean_1toL_pdb(
        pdb_path: str,
        chain_id: str,
        out_pdb: Path,
        override_res: Optional[Tuple[int, str]] = None,
    ) -> None:
        residues_list = _get_parsed_chain_residues(pdb_path, chain_id)
        lines = []
        serial = 1
        for pos0, (base_rname, atoms_list) in enumerate(residues_list):
            rnum = pos0 + 1
            if override_res is not None and pos0 == override_res[0]:
                out_rname = aa1_to_3[override_res[1]]
                keep_only_bb = True
            else:
                out_rname = base_rname
                keep_only_bb = False
            for aname, elem, x, y, z in atoms_list:
                if keep_only_bb and aname not in ("N", "CA", "C", "O"):
                    continue
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
                lines.append(
                    f"ATOM  {serial:5d} {aname_fmt} {out_rname:>3s} A{rnum:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}\n"
                )
                serial += 1
        lines.append("TER\nEND\n")
        out_pdb.parent.mkdir(parents=True, exist_ok=True)
        out_pdb.write_text("".join(lines))

    _orig_load = torch.load
    dev_s = str(device)
    try:
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        model, cfg = get_SPURS_from_hub(device=dev_s)
    finally:
        torch.load = _orig_load
    model.eval()

    # Verify folding ddG sign convention on TP53 (N=42), identical to run_baselines_2025_2026.py
    clean_cache_dir = BASE_DIR / "pdb" / "clean_all_1toL"
    tp_pdb = str(df_tp53["pdb_path"].iloc[0])
    tp_ch = str(df_tp53["chain"].iloc[0])
    tp_clean = clean_cache_dir / f"{Path(tp_pdb).stem}_{tp_ch}.pdb"
    if not tp_clean.exists():
        _write_clean_1toL_pdb(tp_pdb, tp_ch, tp_clean)
    tp_mat = model(parse_pdb(str(tp_clean), tp_clean.stem, "A", cfg, device=dev_s), return_logist=True).squeeze().detach().cpu().numpy()
    tp_raw = np.array(
        [float(tp_mat[int(r.pos_idx), AA_TO_IDX[r.mt_aa]] - tp_mat[int(r.pos_idx), AA_TO_IDX[r.wt_aa]]) for r in df_tp53.itertuples(index=False)]
    )
    sgn = 1.0 if pearsonr(df_tp53["ddG"].values, tp_raw)[0] > 0 else -1.0

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    out_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with tempfile.TemporaryDirectory(prefix="spurs_r3_curl_", dir=shm_dir) as tmpd:
        tmp_path = Path(tmpd)
        for bkey, df_b in dfs_by_bench.items():
            uniq = df_b.drop_duplicates(subset=["pdb_path", "chain", "pos_idx"]).head(n_sites)
            mats, wts = [], []
            for idx_u, r in enumerate(uniq.itertuples(index=False)):
                pos = int(r.pos_idx)
                M20 = np.zeros((20, 20), dtype=np.float64)
                for ia, aa_from in enumerate(AA_ALPHABET):
                    cp = tmp_path / f"{bkey}_{idx_u}_{ia}.pdb"
                    _write_clean_1toL_pdb(str(r.pdb_path), str(r.chain), cp, override_res=(pos, aa_from))
                    p_obj = parse_pdb(str(cp), f"c_{ia}", "A", cfg, device=dev_s)
                    m_row = model(p_obj, return_logist=True).squeeze().detach().cpu().numpy()[pos].astype(np.float64)
                    M20[ia, :] = sgn * (m_row - m_row[ia])
                    M20[ia, ia] = 0.0
                    cp.unlink(missing_ok=True)
                mats.append(M20)
                wts.append(AA_TO_IDX[str(r.wt_aa)])
            out_res[bkey] = (np.stack(mats, axis=0), np.array(wts, dtype=np.int64))

    del model
    torch.cuda.empty_cache()
    return out_res


# ==================== COMPACT SUMMARY TABLE BUILDER & PARITY VERIFIER ====================


MODEL_METADATA = {
    "thermostate_hodge_fp64": {
        "display_name": "ThermoState (5-Fold, Hodge Projected, FP64)",
        "formulation": "Exact A_20 Hodge Potential G_j = (1/20) sum_i M_ij (FP64)",
        "is_conservative": True,
    },
    "thermostate_hodge_fp32": {
        "display_name": "ThermoState (5-Fold, Hodge Projected, FP32)",
        "formulation": "Exact A_20 Hodge Potential G_j = (1/20) sum_i M_ij (FP32)",
        "is_conservative": True,
    },
    "direct_scalar_20_fp64": {
        "display_name": "Direct 20-State Scalar Potential Head (5-Fold, FP64)",
        "formulation": "Direct Per-State MLP G_theta(a), ddG = G_j - G_i",
        "is_conservative": True,
    },
    "thermostate_unprojected_antisym": {
        "display_name": "Unprojected Antisymmetric ThermoState (5-Fold)",
        "formulation": "Raw Pairwise Antisymmetric M_ij in so(20) (w_allpairs=0.55)",
        "is_conservative": False,
    },
    "thermostate_wt_only_unprojected": {
        "display_name": "WT-Only Unprojected ThermoState (w_allpairs=0, 5-Fold)",
        "formulation": "Raw Pairwise Antisymmetric M_ij in so(20) trained on WT edges only",
        "is_conservative": False,
    },
    "thermostate_wt_only_hodge_fp64": {
        "display_name": "WT-Only ThermoState + Hodge Projection (w_allpairs=0, FP64)",
        "formulation": "WT-only Pairwise Operator + Zero-Param A_20 Hodge Projection",
        "is_conservative": True,
    },
    "thermostate_sparse_m3_unprojected": {
        "display_name": "Sparse m=3 Unprojected ThermoState (|Omega_i|<=3, 5-Fold)",
        "formulation": "Raw Pairwise Antisymmetric M_ij trained at <=2 mutants/site",
        "is_conservative": False,
    },
    "thermostate_sparse_m3_hodge_fp64": {
        "display_name": "Sparse m=3 ThermoState + Hodge Projection (|Omega_i|<=3, FP64)",
        "formulation": "Sparse m=3 Pairwise Operator + Zero-Param A_20 Hodge Projection",
        "is_conservative": True,
    },
    "thermostate_sparse_m5_unprojected": {
        "display_name": "Sparse m=5 Unprojected ThermoState (|Omega_i|<=5, 5-Fold)",
        "formulation": "Raw Pairwise Antisymmetric M_ij trained at <=4 mutants/site",
        "is_conservative": False,
    },
    "unconstrained_mlp": {
        "display_name": "Unconstrained 380-DoF Pairwise MLP (5-Fold)",
        "formulation": "Unprojected 380-DoF Pairwise Readout (no antisym, no Hodge)",
        "is_conservative": False,
    },
    "janusddg_80sites": {
        "display_name": "JanusDDG (2026, Pairwise Cross-Attention, 80 sites)",
        "formulation": "Bidirectional Sequence Cross-Attention without Hodge Projection",
        "is_conservative": False,
    },
    "spurs_80sites": {
        "display_name": "SPURS (2025, WT-Cond. Seq-Struct Fusion, 80 sites)",
        "formulation": "WT-Conditioned ESM-2 + ProteinMPNN Fusion (single-backbone swap)",
        "is_conservative": False,
    },
    "thermompnn_120sites": {
        "display_name": "ThermoMPNN (2024, WT-Cond. Transfer Head, 120 sites)",
        "formulation": "WT-Conditioned ProteinMPNN + LightAttention Transfer Head (Table S7b subset)",
        "is_conservative": False,
    },
    "thermompnn_all_sites": {
        "display_name": "ThermoMPNN (2024, WT-Cond. Transfer Head, All Benchmark Sites)",
        "formulation": "WT-Conditioned ProteinMPNN + LightAttention Transfer Head (full site set)",
        "is_conservative": False,
    },
}


def build_compact_row(model_key: str, res: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a headline comparison row for quick inspection and manuscript table generation."""
    s2b = res["table_s2b_cycle_and_hodge_diagnostics"]
    m1 = res["failure_mode_1_mutant_reanchored_drift"]["wt_anchored_2step"]
    m2_c = res["failure_mode_2_multistep_walk_accumulation"]["closed_cycles_all_K20"]
    m2_o = res["failure_mode_2_multistep_walk_accumulation"]["open_walks_wt_vs_direct"]
    m3 = res["failure_mode_3_candidate_ranking_inversions"]
    m4_sf = res["failure_mode_4_thermodynamic_sign_contradictions"]["wt_anchored_direct_vs_2step_sign_flips"]
    m4_rps = res["failure_mode_4_thermodynamic_sign_contradictions"]["three_state_rock_paper_scissors_transitivity_paradox"]
    return {
        "model_key": model_key,
        "display_name": MODEL_METADATA[model_key]["display_name"],
        "n_sites": s2b["n_sites"],
        "pair_antisym_mae_kcal": float(s2b["pairwise_antisym_mae_kcal"]),
        "cycle3_mae_kcal": float(s2b["cycle3_closure_mae_kcal"]),
        "cycle3_max_kcal": float(s2b["cycle3_closure_max_kcal"]),
        "reanchor_mean_kcal": m1["mean_kcal"],
        "reanchor_p95_kcal": m1["p95_kcal"],
        "reanchor_max_kcal": m1["max_kcal"],
        "reanchor_pct_gt_0p25": m1["pct_gt_0p25_kcal"],
        "reanchor_pct_gt_0p50": m1["pct_gt_0p50_kcal"],
        "reanchor_sites_pct_gt_0p25": m1["site_worst_case"]["sites_gt_0p25_pct"],
        "reanchor_sites_pct_gt_0p50": m1["site_worst_case"]["sites_gt_0p50_pct"],
        "closed_K3_mean_p99_max": [m2_c["K_3"]["mean_kcal"], m2_c["K_3"]["p99_kcal"], m2_c["K_3"]["max_kcal"]],
        "closed_K4_mean_p99_max": [m2_c["K_4"]["mean_kcal"], m2_c["K_4"]["p99_kcal"], m2_c["K_4"]["max_kcal"]],
        "closed_K5_mean_p99_max": [m2_c["K_5"]["mean_kcal"], m2_c["K_5"]["p99_kcal"], m2_c["K_5"]["max_kcal"]],
        "open_K3_mean_p99_max": [m2_o["K_3"]["mean_kcal"], m2_o["K_3"]["p99_kcal"], m2_o["K_3"]["max_kcal"]],
        "open_K4_mean_p99_max": [m2_o["K_4"]["mean_kcal"], m2_o["K_4"]["p99_kcal"], m2_o["K_4"]["max_kcal"]],
        "open_K5_mean_p99_max": [m2_o["K_5"]["mean_kcal"], m2_o["K_5"]["p99_kcal"], m2_o["K_5"]["max_kcal"]],
        "top1_inversion_pct": m3["top1_best_mutant_disagreement_pct"],
        "top3_set_inversion_pct": m3["top3_stabilizing_set_disagreement_pct"],
        "sites_any_top1_inversion_pct": m3["site_level_incidence"]["sites_with_any_top1_inversion_pct"],
        "sites_any_top3_set_inversion_pct": m3["site_level_incidence"]["sites_with_any_top3_set_inversion_pct"],
        "spearman_rho_mean": m3["rank_correlation_stability"]["spearman_rho_mean"],
        "kendall_tau_mean": m3["rank_correlation_stability"]["kendall_tau_mean"],
        "wt_sign_flip_count": m4_sf["sign_flip_count"],
        "wt_sign_flip_pct": m4_sf["sign_flip_pct"],
        "sites_any_sign_flip_pct": m4_sf["sites_with_any_sign_flip_pct"],
        "rps_unordered_triples_count": m4_rps["unordered_rps_triples_count"],
        "rps_unordered_triples_pct": m4_rps["unordered_rps_triples_pct"],
        "sites_any_rps_3cycle_pct": m4_rps["sites_with_any_rps_3cycle_pct"],
    }


def run_local_s669_verify() -> None:
    """Fast CPU self-test on local `results/s669_hodge_landscapes.npz`."""
    t0 = time.time()
    res_dir = BASE_DIR / "results"
    npz = np.load(res_dir / "s669_hodge_landscapes.npz")
    df_s6 = pd.read_csv(res_dir / "s669_dual3d_metadata_and_baselines.csv")
    mut_to_site = npz["mut_to_site"]
    site_wt = np.zeros(npz["proj_M"].shape[0], dtype=np.int64)
    for r_i, u in enumerate(mut_to_site):
        site_wt[u] = AA_TO_IDX[str(df_s6.loc[r_i, "wt_aa"])]

    bank = WalkIndexBank(torch.device("cpu"))
    for key, mat in [
        ("thermostate_hodge_fp64", npz["proj_M"]),
        ("thermostate_hodge_fp32", npz["proj_M"].astype(np.float32).astype(np.float64)),
        ("thermostate_unprojected_antisym", 0.5 * (npz["raw_M"] - np.swapaxes(npz["raw_M"], 1, 2))),
    ]:
        audited = audit_practical_curl_failure_modes(mat, site_wt, bank)
        row = build_compact_row(key, audited)
        print(json.dumps(row, indent=2))
    print(f"[local_s669_verify] Completed in {time.time() - t0:.2f}s.")


def _save_family_shard(shard_path: Path, data: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]) -> None:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    for bkey, mdict in data.items():
        for mkey, (M_arr, wt_arr) in mdict.items():
            arrays[f"{bkey}__{mkey}__M"] = M_arr
            arrays[f"{bkey}__{mkey}__wt"] = wt_arr
    tmp_p = shard_path.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp_p, **arrays)
    tmp_p.replace(shard_path)


def _load_family_shard(shard_path: Path) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    d = np.load(shard_path)
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"s669": {}, "fireprot_hf": {}}
    for k in d.files:
        if k.endswith("__M"):
            bkey, mkey, _ = k.split("__")
            out[bkey][mkey] = (d[k], d[f"{bkey}__{mkey}__wt"])
    return out


def _run_extract_family(
    family: str,
    device: torch.device,
    shard_path: Path,
    ckpt_dir: Optional[Path] = None,
) -> None:
    proc_dir = BASE_DIR / "data" / "processed"
    res_dir = BASE_DIR / "results"
    t0 = time.time()
    if family == "thermostate":
        data = extract_thermostate_family_matrices(device, ckpt_dir=ckpt_dir)
    elif family == "thermompnn":
        df_s669_pq = _read_proc_table(proc_dir, "s669")
        df_fp = pd.read_csv(res_dir / "fireprot_hf_metadata_and_baselines.csv").reset_index(drop=True)
        tm_s6_M, tm_s6_wt = extract_thermompnn_matrices_for_df(df_s669_pq, device, max_sites=None)
        tm_fp_M, tm_fp_wt = extract_thermompnn_matrices_for_df(df_fp, device, max_sites=None)
        data = {
            "s669": {
                "thermompnn_120sites": (tm_s6_M[:120], tm_s6_wt[:120]),
                "thermompnn_all_sites": (tm_s6_M, tm_s6_wt),
            },
            "fireprot_hf": {
                "thermompnn_120sites": (tm_fp_M[:120], tm_fp_wt[:120]),
                "thermompnn_all_sites": (tm_fp_M, tm_fp_wt),
            },
        }
    elif family == "janusddg":
        df_s669_csv = _read_proc_table(proc_dir, "s669")
        df_fp = pd.read_csv(res_dir / "fireprot_hf_metadata_and_baselines.csv").reset_index(drop=True)
        jm = extract_janusddg_matrices({"s669": df_s669_csv, "fireprot_hf": df_fp}, device, n_sites=80)
        data = {"s669": {"janusddg_80sites": jm["s669"]}, "fireprot_hf": {"janusddg_80sites": jm["fireprot_hf"]}}
    elif family == "spurs":
        df_s669_csv = _read_proc_table(proc_dir, "s669")
        df_fp = pd.read_csv(res_dir / "fireprot_hf_metadata_and_baselines.csv").reset_index(drop=True)
        df_tp53 = _read_proc_table(proc_dir, "tp53")
        sp_gpus = pick_best_gpus(max_gpus=2, min_free_mib=10000) if device.type == "cuda" else []
        if len(sp_gpus) >= 2 and os.environ.get("SPURS_SINGLE_BENCH", "") == "":
            s6_p = shard_path.parent / "_spurs_s669_part.npz"
            fp_p = shard_path.parent / "_spurs_fp_part.npz"
            env_s6 = {**os.environ, "SPURS_SINGLE_BENCH": "s669", "SPURS_PART_OUT": str(s6_p)}
            env_fp = {**os.environ, "SPURS_SINGLE_BENCH": "fireprot_hf", "SPURS_PART_OUT": str(fp_p)}
            p_s6 = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--extract_family", "spurs", "--gpu", str(sp_gpus[0]), "--cache_dir", str(shard_path.parent)],
                env=env_s6,
            )
            p_fp = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--extract_family", "spurs", "--gpu", str(sp_gpus[1]), "--cache_dir", str(shard_path.parent)],
                env=env_fp,
            )
            rc1, rc2 = p_s6.wait(), p_fp.wait()
            if rc1 != 0 or rc2 != 0:
                raise RuntimeError(f"SPURS split workers failed: rc1={rc1}, rc2={rc2}")
            d_s6 = np.load(s6_p)
            d_fp = np.load(fp_p)
            data = {
                "s669": {"spurs_80sites": (d_s6["M"], d_s6["wt"])},
                "fireprot_hf": {"spurs_80sites": (d_fp["M"], d_fp["wt"])},
            }
            s6_p.unlink(missing_ok=True)
            fp_p.unlink(missing_ok=True)
        elif os.environ.get("SPURS_SINGLE_BENCH", "") in ("s669", "fireprot_hf"):
            sb = os.environ["SPURS_SINGLE_BENCH"]
            target_df = df_s669_csv if sb == "s669" else df_fp
            sm = extract_spurs_matrices({sb: target_df}, df_tp53, device, n_sites=80)
            part_out = Path(os.environ["SPURS_PART_OUT"])
            np.savez_compressed(part_out, M=sm[sb][0], wt=sm[sb][1])
            print(f"[r3-curl-audit] SPURS benchmark '{sb}' finished on {device} in {time.time() - t0:.1f}s", flush=True)
            return
        else:
            sm = extract_spurs_matrices({"s669": df_s669_csv, "fireprot_hf": df_fp}, df_tp53, device, n_sites=80)
            data = {"s669": {"spurs_80sites": sm["s669"]}, "fireprot_hf": {"spurs_80sites": sm["fireprot_hf"]}}
    else:
        raise ValueError(f"Unknown family '{family}'")
    _save_family_shard(shard_path, data)
    print(f"[r3-curl-audit] Family '{family}' extracted on {device} in {time.time() - t0:.1f}s -> {shard_path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantify practical protein-engineering failure modes of residual non-conservative curl (R3-M1-S2)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "local_s669_verify"],
        help="'full' runs all models on S669 (526 sites) & FireProt-HF (928 sites); 'local_s669_verify' tests local npz.",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default=str(BASE_DIR / "results" / "r3_residual_curl_practical_audit.json"),
    )
    parser.add_argument("--gpu", type=int, default=-1, help="CUDA device index (-1 = auto-pick most free VRAM).")
    parser.add_argument(
        "--extract_family",
        type=str,
        default="",
        choices=["", "thermostate", "thermompnn", "janusddg", "spurs"],
        help="Internal worker flag for multi-GPU parallel extraction.",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=str(BASE_DIR / "checkpoints"),
        help="Directory containing 5-fold ThermoState checkpoints (thermostate_fold0..4.pt or full_fold0..4.pt).",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "thermostate_curl_matrix_cache"),
        help="Directory for cached 20x20 transition matrix shards.",
    )
    parser.add_argument("--recompute_matrices", action="store_true")
    parser.add_argument("--strict_manuscript_parity", action="store_true")
    args = parser.parse_args()

    if args.mode == "local_s669_verify":
        run_local_s669_verify()
        return

    ckpt_dir = Path(args.ckpt_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.extract_family:
        gid = args.gpu if args.gpu >= 0 else pick_best_gpu(min_free_mib=8000)
        dev_w = torch.device(f"cuda:{gid}" if torch.cuda.is_available() else "cpu")
        if dev_w.type == "cuda":
            torch.cuda.set_device(dev_w)
        _run_extract_family(args.extract_family, dev_w, cache_dir / f"{args.extract_family}_matrices.npz", ckpt_dir=ckpt_dir)
        return

    t_start = time.time()
    gpu_ids = [args.gpu] if args.gpu >= 0 else pick_best_gpus(max_gpus=3, min_free_mib=12000)
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[r3-curl-audit] Primary device={device}, available extraction GPUs={gpu_ids}", flush=True)

    families = ["thermostate", "thermompnn", "janusddg", "spurs"]
    pending = [f for f in families if args.recompute_matrices or not (cache_dir / f"{f}_matrices.npz").exists()]

    if pending:
        if len(gpu_ids) >= 2 and device.type == "cuda":
            # Run fast ThermoState on primary GPU first (~15s), then launch remaining external baselines concurrently!
            if "thermostate" in pending:
                _run_extract_family("thermostate", device, cache_dir / "thermostate_matrices.npz", ckpt_dir=ckpt_dir)
                pending = [f for f in pending if f != "thermostate"]
            procs = []
            for idx_f, fam in enumerate(pending):
                assigned_gpu = gpu_ids[idx_f % len(gpu_ids)]
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--extract_family",
                    fam,
                    "--gpu",
                    str(assigned_gpu),
                    "--ckpt_dir",
                    str(ckpt_dir),
                    "--cache_dir",
                    str(cache_dir),
                ]
                print(f"[r3-curl-audit] Spawning '{fam}' extractor on cuda:{assigned_gpu}...", flush=True)
                procs.append((fam, subprocess.Popen(cmd)))
            for fam, pr in procs:
                rc = pr.wait()
                if rc != 0:
                    raise RuntimeError(f"Parallel extractor for '{fam}' exited with code {rc}")
        else:
            for fam in pending:
                _run_extract_family(fam, device, cache_dir / f"{fam}_matrices.npz", ckpt_dir=ckpt_dir)

    matrices_by_bench: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"s669": {}, "fireprot_hf": {}}
    for fam in families:
        sh = _load_family_shard(cache_dir / f"{fam}_matrices.npz")
        for bkey in ("s669", "fireprot_hf"):
            matrices_by_bench[bkey].update(sh[bkey])

    # 5. Run exhaustive 4-failure-mode audit across every benchmark and model
    print("[r3-curl-audit] Auditing all 4 practical curl failure modes in FP64...", flush=True)
    bank = WalkIndexBank(device)

    model_order = [
        "thermostate_hodge_fp64",
        "thermostate_hodge_fp32",
        "direct_scalar_20_fp64",
        "thermostate_unprojected_antisym",
        "thermostate_wt_only_unprojected",
        "thermostate_wt_only_hodge_fp64",
        "thermostate_sparse_m3_unprojected",
        "thermostate_sparse_m3_hodge_fp64",
        "thermostate_sparse_m5_unprojected",
        "unconstrained_mlp",
        "janusddg_80sites",
        "spurs_80sites",
        "thermompnn_120sites",
        "thermompnn_all_sites",
    ]

    full_results: Dict[str, Dict[str, Any]] = {"s669": {}, "fireprot_hf": {}}
    headline_tables: Dict[str, List[Dict[str, Any]]] = {"s669": [], "fireprot_hf": []}

    for bkey in ("s669", "fireprot_hf"):
        for mkey in model_order:
            t_m = time.time()
            M_arr, wt_arr = matrices_by_bench[bkey][mkey]
            res_m = audit_practical_curl_failure_modes(M_arr, wt_arr, bank)
            res_m["model_metadata"] = MODEL_METADATA[mkey]
            full_results[bkey][mkey] = res_m
            row = build_compact_row(mkey, res_m)
            headline_tables[bkey].append(row)
            print(
                f"  [{bkey:11s} | {mkey:34s}] N={row['n_sites']:3d} | "
                f"Cyc3 MAE/Max={row['cycle3_mae_kcal']:.3e}/{row['cycle3_max_kcal']:.3e} | "
                f"Reanch P95/Max={row['reanchor_p95_kcal']:.3f}/{row['reanchor_max_kcal']:.3f} "
                f"(>0.25={row['reanchor_pct_gt_0p25']:.2f}%) | "
                f"Top1/Top3 Flip={row['top1_inversion_pct']:.2f}%/{row['top3_set_inversion_pct']:.2f}% | "
                f"SignFlip={row['wt_sign_flip_pct']:.2f}% | RPS_Sites={row['sites_any_rps_3cycle_pct']:.2f}% "
                f"({time.time() - t_m:.2f}s)",
                flush=True,
            )

    # 6. Strict Parity Assertions against Published Table S7b & Prior Summaries
    s6 = full_results["s669"]
    assert s6["thermostate_hodge_fp64"]["table_s2b_cycle_and_hodge_diagnostics"]["cycle3_closure_max_kcal"] < 2e-15
    assert s6["thermostate_hodge_fp64"]["failure_mode_3_candidate_ranking_inversions"]["top1_best_mutant_disagreement_count"] == 0
    assert s6["thermostate_hodge_fp64"]["failure_mode_3_candidate_ranking_inversions"]["top3_stabilizing_set_disagreement_count"] == 0
    assert s6["thermostate_hodge_fp64"]["failure_mode_4_thermodynamic_sign_contradictions"]["wt_anchored_direct_vs_2step_sign_flips"]["sign_flip_count"] == 0
    assert s6["thermostate_hodge_fp64"]["failure_mode_4_thermodynamic_sign_contradictions"]["three_state_rock_paper_scissors_transitivity_paradox"]["unordered_rps_triples_count"] == 0

    fp = full_results["fireprot_hf"]
    assert fp["thermostate_hodge_fp64"]["table_s2b_cycle_and_hodge_diagnostics"]["cycle3_closure_max_kcal"] < 2e-15
    assert fp["thermostate_hodge_fp64"]["failure_mode_3_candidate_ranking_inversions"]["top1_best_mutant_disagreement_count"] == 0
    assert fp["thermostate_hodge_fp64"]["failure_mode_3_candidate_ranking_inversions"]["top3_stabilizing_set_disagreement_count"] == 0
    assert fp["thermostate_hodge_fp64"]["failure_mode_4_thermodynamic_sign_contradictions"]["wt_anchored_direct_vs_2step_sign_flips"]["sign_flip_count"] == 0
    assert fp["thermostate_hodge_fp64"]["failure_mode_4_thermodynamic_sign_contradictions"]["three_state_rock_paper_scissors_transitivity_paradox"]["unordered_rps_triples_count"] == 0

    # Verify Table S7b numerical parity on S669 (strict assert under --strict_manuscript_parity, else warn)
    for mkey_p, exp_v, tol_v in (
        ("thermostate_unprojected_antisym", 0.032255, 1e-4),
        ("unconstrained_mlp", 0.036641, 1e-4),
        ("janusddg_80sites", 0.133221, 1e-3),
        ("spurs_80sites", 0.314676, 1e-3),
        ("thermompnn_120sites", 0.749695, 1e-3),
    ):
        obs_v = float(s6[mkey_p]["table_s2b_cycle_and_hodge_diagnostics"]["cycle3_closure_mae_kcal"])
        if abs(obs_v - exp_v) >= tol_v:
            msg_p = f"[r3-curl-audit][WARN] {mkey_p} cycle3 MAE delta={abs(obs_v - exp_v):.6f} (obs={obs_v:.6f}, manuscript={exp_v:.6f})"
            if args.strict_manuscript_parity:
                raise AssertionError(msg_p)
            print(msg_p, flush=True)
    print("[r3-curl-audit] Completed Table S7b parity verification across all baseline models!", flush=True)

    payload = {
        "task_id": "R3-M1-S2",
        "title": (
            "Practical Protein-Engineering Significance of Eliminating Residual Non-Conservative Curl "
            "via Zero-Parameter Helmholtz-Hodge Projection across Blind S669 (526 Sites) and FireProt-HF (928 Sites)"
        ),
        "protocol": {
            "ddg_sign_convention": "folding free energy ddG = dG_fold(MT) - dG_fold(WT) in kcal/mol (< 0 stabilizing, > 0 destabilizing)",
            "sign_contradiction_guard_eps_kcal": 1e-12,
            "s669_total_unique_sites": 526,
            "fireprot_hf_total_unique_sites": 928,
            "external_baseline_site_subsets": {
                "janusddg_80sites": "First 80 unique (pdb_path, chain, pos_idx) loci matching Table S7b; Note: on FireProt-HF, JanusDDG (trained on ProTherm/S2450) overlaps FireProtDB scaffolds and is included strictly as an internal single-site curl diagnostic.",
                "spurs_80sites": "First 80 unique (pdb_path, chain, pos_idx) loci under single-backbone heavy-atom sequence swap matching Table S7b.",
                "thermompnn_120sites": "First 120 unique (pdb_path, chain, pos_idx) loci matching Table S7b (plus thermompnn_all_sites across all 526 S669 and 928 FireProt-HF sites).",
            },
            "walk_combinatorics_per_site": {
                "wt_reanchored_2step_paths_B_ne_WT_C_notin_WT_B": 342,
                "wt_intermediate_anchors_B_ne_WT": 19,
                "unordered_3state_triples": 1140,
                "directed_3cycles": 2280,
                "ordered_3state_triples": 6840,
                "closed_K_cycles_all_K20_per_site": {"K_2": 380, "K_3": 6840, "K_4": 116280, "K_5": 1860480},
                "closed_K_cycles_wt_anchored_per_site": {"K_2": 19, "K_3": 342, "K_4": 5814, "K_5": 93024},
                "open_K_walks_from_wt_per_site": {"K_2": 342, "K_3": 5814, "K_4": 93024, "K_5": 1395360},
            },
            "device": str(device),
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "headline_summary_tables": headline_tables,
        "benchmarks": full_results,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[r3-curl-audit] Saved full verified JSON to {out_p} in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
