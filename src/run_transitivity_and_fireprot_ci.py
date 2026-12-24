"""
Reproducible Evaluation Suite for Reviewer 3 Quantitative Benchmarks:
  1. Part 1 (`R3-M2-S2`): Compatible Single-Site Mutant-to-Mutant Transitivity Benchmark
     (`A -> B`, `A != WT`, `B != WT`, `A != B`), evaluating direct `A -> B` queries against
     experimental `ddG_exp(A -> B) = ddG_exp(WT -> B) - ddG_exp(WT -> A)`, pairwise
     antisymmetry error `eps_pair = |pred(A -> B) + pred(B -> A)|`, and exact empirical
     3-state transitivity / cycle-closure violation
     `eps_trans = |pred(WT -> A) + pred(A -> B) - pred(WT -> B)|` across:
       - Blind S669 multi-mutant loci (all same-site pairs and strict identical `(T, pH)` pairs)
       - Held-out FireProt-HF multi-mutant loci (all consensus same-site pairs, strict identical
         `(DOI, pH, method, technique)` assay pairs, and ProTherm/S2648-disjoint scaffold pairs)
       - Held-out Mega-Scale Test scaffolds (`28` scaffolds, `1,561` multi-mutant sites)
     comparing:
       - ThermoState (5-Fold, Helmholtz-Hodge Projected)
       - Unprojected Pairwise Antisymmetric ThermoState (5-Fold, direct `M_{A,B}`)
       - Direct 20-State Scalar Potential (5-Fold, `direct_scalar_20_m20`)
       - JanusDDG (direct sequence query `seq_with_A -> seq_with_B`)
       - SPURS (direct structure-sequence query `WT_struct + seq_with_A -> B`)
       - ThermoMPNN (direct structure-sequence query `WT_struct + seq_with_A -> B`)
     with 2,000-replicate wild-type protein-cluster bootstrap 95% confidence intervals (`seed=2027`).

  2. Part 2 (`R3-M3-S2`): Paired Wild-Type Protein-Cluster Bootstrap 95% CIs (`2,000` replicates,
     `seed=2027`), Paired Wilcoxon Signed-Rank Tests, and Benjamini-Hochberg FDR `q`-Values
     across all 5 Table 3 FireProt-HF Subsets (`FireProt All`, `Non-Functional`, `Functional All`,
     `Exposed Func. [r_ASA >= 0.50]`, and `High-D_KL Q75 [D_KL >= 1.514]`) for `ThermoState`,
     `SPURS`, `ThermoMPNN`, `ProteinDPO`, `FAMPNN`, and `ESM-2 3B Zero-Shot`.
"""

from __future__ import annotations

import argparse
import json
import math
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
from scipy.special import log_ndtr
from scipy.stats import norm, pearsonr, rankdata, spearmanr, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
# Insert pure-Python fair-esm (`pylibs`), `src`, and `ThermoMPNN` ahead of site-packages (where `esm` is ESM-3)
for _p in (BASE_DIR / "pylibs", BASE_DIR / "src", BASE_DIR / "data" / "ThermoMPNN"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# Append `pylibs_2026` after site-packages so native Python 3.12 C-extensions (e.g. biotite) are never shadowed
if (BASE_DIR / "pylibs_2026").exists() and str(BASE_DIR / "pylibs_2026") not in sys.path:
    sys.path.append(str(BASE_DIR / "pylibs_2026"))

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}


# ==================== STATISTICAL & BOOTSTRAP UTILITIES ====================


def benjamini_hochberg_fdr(pvals: List[float]) -> List[float]:
    """Exact step-up Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(running_min, float(ranked[i]) * m / float(rank))
        running_min = val
        q_sorted[i] = min(max(val, 0.0), 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q_sorted
    return [float(x) for x in out]


def safe_paired_wilcoxon_detailed(y_true: np.ndarray, p_full: np.ndarray, p_comp: np.ndarray) -> Dict[str, Any]:
    """
    Paired Wilcoxon signed-rank test on `d = |y - p_comp| - |y - p_full|`.
    Reports both one-sided `p_greater` (`H1: |e_comp| > |e_full|`, matching `statistical_bootstrap_audit.py`
    and Supplementary Table S4) and two-sided `p_two_sided`.
    """
    d = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(p_comp, dtype=np.float64)) - np.abs(
        np.asarray(y_true, dtype=np.float64) - np.asarray(p_full, dtype=np.float64)
    )
    return safe_wilcoxon_on_diff(d)


def safe_wilcoxon_on_diff(diff: np.ndarray) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test on precomputed differences `d` (`H1_greater: median(d) > 0`)."""
    d = np.asarray(diff, dtype=np.float64)
    d_nz = d[d != 0.0]
    n_nz = len(d_nz)
    if n_nz == 0:
        return {
            "n_nonzero": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "z_stat": 0.0,
            "p_greater": 1.0,
            "p_greater_str": "1.000e+00",
            "p_two_sided": 1.0,
            "p_two_sided_str": "1.000e+00",
        }

    res_gt = wilcoxon(d_nz, alternative="greater", method="approx")
    res_2s = wilcoxon(d_nz, alternative="two-sided", method="approx")
    pval_gt = float(res_gt.pvalue)
    pval_2s = float(res_2s.pvalue)

    ranks = rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0.0]))
    mean_w = n_nz * (n_nz + 1.0) / 4.0
    _, counts = np.unique(np.abs(d_nz), return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts)) / 48.0
    var_w = max(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0 - tie_term, 1e-12)
    z_cont = (w_plus - mean_w - 0.5) / math.sqrt(var_w)

    def _fmt_p(pv: float, z_v: float, two_sided: bool = False) -> str:
        if pv > 1e-300 and pv > 0.0:
            return f"{pv:.3e}"
        ln_p = float(log_ndtr(-abs(z_v) if two_sided else -z_v))
        if two_sided:
            ln_p += math.log(2.0)
        log10_p = ln_p / math.log(10.0)
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        return f"{mant:.2f}e{exp10:+03d}"

    return {
        "n_nonzero": int(n_nz),
        "mean_diff": round(float(np.mean(d)), 6),
        "median_diff": round(float(np.median(d)), 6),
        "z_stat": round(float(z_cont), 4),
        "p_greater": pval_gt,
        "p_greater_str": _fmt_p(pval_gt, z_cont, two_sided=False),
        "p_two_sided": pval_2s,
        "p_two_sided_str": _fmt_p(pval_2s, z_cont, two_sided=True),
    }


class ExactWeightedRankQuantileEngine:
    """
    Exact O(N) multiplicity-weighted midrank Spearman correlation & percentile engine for
    large cluster-bootstrapped arrays (e.g. Mega-Scale Test 487,212 A->B pairs across 28 clusters).

    By sorting each 1D vector once globally and collapsing identical values into tie groups with
    `K`-cluster incidence counts `G_counts [G, K]`, any cluster resample with integer cluster
    multiplicities `w [K]` yields the EXACT midranks and EXACT empirical percentiles of the
    expanded resampled vector `v[np.concatenate([c_idx[j] for j in pick])]` without re-sorting!
    """

    def __init__(self, values: np.ndarray, cluster_inv: np.ndarray, n_clusters: int):
        v = np.asarray(values, dtype=np.float64)
        c_inv = np.asarray(cluster_inv, dtype=np.int64)
        self.N = len(v)
        self.K = int(n_clusters)

        order = np.argsort(v, kind="mergesort")
        v_sorted = v[order]
        c_sorted = c_inv[order]

        # Identify distinct tie groups in sorted order
        if self.N == 0:
            self.group_vals = np.empty(0, dtype=np.float64)
            self.group_cluster_counts = np.empty((0, self.K), dtype=np.int64)
            self.elem_to_group = np.empty(0, dtype=np.int64)
        else:
            is_new = np.empty(self.N, dtype=bool)
            is_new[0] = True
            is_new[1:] = v_sorted[1:] != v_sorted[:-1]
            grp_id_sorted = np.cumsum(is_new) - 1
            n_grp = int(grp_id_sorted[-1]) + 1
            self.group_vals = v_sorted[is_new]

            # Build [G, K] cluster incidence matrix per tie group
            gc = np.zeros((n_grp, self.K), dtype=np.int64)
            np.add.at(gc, (grp_id_sorted, c_sorted), 1)
            self.group_cluster_counts = gc

            inv_order = np.empty(self.N, dtype=np.int64)
            inv_order[order] = grp_id_sorted
            self.elem_to_group = inv_order

    def midranks_for_weights(self, w: np.ndarray) -> np.ndarray:
        """Return exact midrank for every original element i in 0..N-1 (for elements with m_i > 0)."""
        grp_mult = self.group_cluster_counts @ w  # [G]
        cum = np.cumsum(grp_mult)
        prev = cum - grp_mult
        # Midrank (1-based) for tie group of multiplicity M starting after `prev`: prev + (M + 1)/2
        grp_midrank = prev.astype(np.float64) + 0.5 * (grp_mult.astype(np.float64) + 1.0)
        return grp_midrank[self.elem_to_group]

    def percentile_linear_for_weights(self, w: np.ndarray, q_percent: float) -> float:
        """Exact match to `np.percentile(v[idx], q_percent, method='linear')`."""
        grp_mult = self.group_cluster_counts @ w  # [G]
        total_n = int(grp_mult.sum())
        if total_n == 0:
            return float("nan")
        if total_n == 1:
            nz = np.flatnonzero(grp_mult > 0)[0]
            return float(self.group_vals[nz])
        cum = np.cumsum(grp_mult)
        pos = (q_percent / 100.0) * (total_n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        g_lo = int(np.searchsorted(cum, lo + 1, side="left"))
        g_hi = int(np.searchsorted(cum, hi + 1, side="left"))
        v_lo = float(self.group_vals[g_lo])
        v_hi = float(self.group_vals[g_hi])
        return v_lo + frac * (v_hi - v_lo)


def exact_weighted_spearman(
    eng_x: ExactWeightedRankQuantileEngine,
    eng_y: ExactWeightedRankQuantileEngine,
    elem_weights: np.ndarray,
    cluster_weights: np.ndarray,
) -> float:
    """Exact Spearman correlation matching `scipy.stats.spearmanr(x[idx], y[idx])`."""
    rx = eng_x.midranks_for_weights(cluster_weights)
    ry = eng_y.midranks_for_weights(cluster_weights)
    w = elem_weights.astype(np.float64)
    n_tot = float(w.sum())
    if n_tot < 2.0:
        return float("nan")
    mx = float(np.dot(w, rx) / n_tot)
    my = float(np.dot(w, ry) / n_tot)
    dx = rx - mx
    dy = ry - my
    vx = float(np.dot(w, dx * dx))
    vy = float(np.dot(w, dy * dy))
    if vx <= 1e-16 or vy <= 1e-16:
        return float("nan")
    return float(np.dot(w, dx * dy) / math.sqrt(vx * vy))


# ==================== PART 2: R3-M3-S2 FIREPROT-HF 5-SUBSET CLUSTER BOOTSTRAP ====================


def run_part2_fireprot_subsets_bootstrap(
    res_dir: Path,
    out_json: Path,
    n_boot: int = 2000,
    seed: int = 2027,
    strict_manuscript_parity: bool = False,
) -> Dict[str, Any]:
    """
    Compute 2,000-replicate wild-type protein-cluster bootstrap 95% CIs (`seed=2027`)
    across all 5 Table 3 FireProt-HF subsets and all 6 Table 3 methods, plus paired
    differences (`ThermoState - Comparator`), paired Wilcoxon signed-rank `p`-values,
    and Benjamini-Hochberg FDR `q`-values.
    """
    t0 = time.time()
    ts_csv = res_dir / "preds_thermostate_fireprot_hf.csv"
    meta_csv = res_dir / "fireprot_hf_metadata_and_baselines.csv"
    b26_csv = res_dir / "preds_2025_2026_fireprot.csv"

    df_ts = pd.read_csv(ts_csv)
    df_meta = pd.read_csv(meta_csv)
    df_26 = pd.read_csv(b26_csv)

    # Strict row-by-row integrity checks across all 3 local FireProt-HF CSVs
    assert len(df_ts) == 1696 and len(df_meta) == 1696 and len(df_26) == 1696
    for col in ("prot_id", "pos_idx", "wt_aa", "mt_aa"):
        assert (df_ts[col] == df_meta[col]).all(), f"Mismatch on {col} vs metadata CSV"
        assert (df_ts[col] == df_26[col]).all(), f"Mismatch on {col} vs 2025_2026 CSV"
    assert np.allclose(df_ts["ddG"].values, df_meta["ddG"].values, atol=1e-10)
    assert np.allclose(df_ts["ddG"].values, df_26["ddG"].values, atol=1e-10)
    assert np.allclose(df_ts["ddG_pred"].values, df_ts["pred_full"].values, atol=1e-10)
    assert np.allclose(df_ts["pred_spurs"].values, df_26["spurs"].values, atol=1e-10)
    assert np.allclose(df_ts["pred_proteindpo"].values, df_26["proteindpo"].values, atol=1e-10)
    assert np.allclose(df_ts["pred_fampnn"].values, df_26["fampnn"].values, atol=1e-10)
    assert np.allclose(df_ts["pred_thermompnn"].values, df_meta["pred_thermompnn"].values, atol=1e-10)
    assert np.allclose(df_ts["pred_zs_esm2_3b"].values, df_meta["pred_zs_esm2_3b"].values, atol=1e-10)

    q75_kl = float(np.percentile(df_ts["kl_evol_struct"].values, 75.0))
    is_func = df_ts["is_functional_site"].values.astype(bool)
    rsa = df_ts["rsa_proxy"].values.astype(np.float64)
    kl_vals = df_ts["kl_evol_struct"].values.astype(np.float64)

    subset_defs = [
        ("fireprot_all", "FireProt All", "All held-out FireProt-HF variants", np.ones(len(df_ts), dtype=bool)),
        ("non_functional", "Non-Functional", "Variants outside catalytic, tunnel-bottleneck, and <5.0 A ligand sites", ~is_func),
        ("functional_all", "Functional All", "Catalytic-pocket, tunnel-bottleneck, or <5.0 A biological ligand-contact sites", is_func),
        ("exposed_functional", "Exposed Func. (r_ASA >= 0.50)", "Solvent-exposed functional sites with r_ASA >= 0.50", is_func & (rsa >= 0.50)),
        ("high_dkl_q75", f"High-D_KL Q75 (D_KL >= {q75_kl:.3f})", f"Upper-quartile evolutionary-structural KL divergence (D_KL >= {q75_kl:.7f} nats)", kl_vals >= q75_kl),
    ]

    method_defs = [
        ("thermostate", "ThermoState (5-Fold)", "ddG_pred", True),
        ("spurs", "SPURS", "pred_spurs", True),
        ("thermompnn", "ThermoMPNN", "pred_thermompnn", True),
        ("proteindpo", "ProteinDPO", "pred_proteindpo", False),
        ("fampnn", "FAMPNN", "pred_fampnn", False),
        ("esm2_3b_zeroshot", "ESM-2 3B (Zero-Shot)", "pred_zs_esm2_3b", False),
    ]

    # Verify exact reproduction of Supplementary Table S4 reference CI on w/o MPNN Task Adapt. (`FireProt All`, K=70)
    lo_chk, hi_chk = None, None
    if "pred_no_mpnn_ft" in df_ts.columns and np.all(np.isfinite(df_ts["pred_no_mpnn_ft"].to_numpy(dtype=np.float64))):
        sub_all = df_ts.reset_index(drop=True)
        uniq_all = np.unique(sub_all["prot_id"].values)
        c_idx_all = [np.where(sub_all["prot_id"].values == c)[0] for c in uniq_all]
        rng_chk = np.random.default_rng(seed)
        drs_chk = []
        for _ in range(n_boot):
            pick = rng_chk.integers(0, len(uniq_all), size=len(uniq_all))
            idx = np.concatenate([c_idx_all[j] for j in pick])
            drs_chk.append(
                float(
                    np.corrcoef(sub_all["ddG"].values[idx], sub_all["pred_full"].values[idx])[0, 1]
                    - np.corrcoef(sub_all["ddG"].values[idx], sub_all["pred_no_mpnn_ft"].values[idx])[0, 1]
                )
            )
        lo_chk = round(float(np.percentile(drs_chk, 2.5)), 4)
        hi_chk = round(float(np.percentile(drs_chk, 97.5)), 4)
        if n_boot == 2000 and seed == 2027 and (lo_chk != 0.0021 or hi_chk != 0.0588):
            msg_ci = (
                f"[Part 2][WARN] Reference FireProt All w/o MPNN CI mismatch "
                f"(obs=[{lo_chk:.4f}, {hi_chk:.4f}], manuscript=[0.0021, 0.0588])"
            )
            if strict_manuscript_parity:
                raise AssertionError(msg_ci)
            print(msg_ci, flush=True)

    subsets_out: Dict[str, Any] = {}
    calibrated_wilcoxon_records: List[Tuple[str, str, float, float]] = []

    for skey, slabel, sdesc, msk in subset_defs:
        sub = df_ts.loc[msk].reset_index(drop=True)
        y = sub["ddG"].values.astype(np.float64)
        p_ts = sub["ddG_pred"].values.astype(np.float64)
        cid = sub["prot_id"].values
        uniq_c = np.unique(cid)
        c_idx = [np.where(cid == c)[0] for c in uniq_c]
        K = len(uniq_c)
        N = len(sub)

        # Pre-generate the exact 2,000 cluster draws for `rng = np.random.default_rng(seed)`
        rng_sub = np.random.default_rng(seed)
        boot_indices = [
            np.concatenate([c_idx[j] for j in rng_sub.integers(0, K, size=K)])
            for _ in range(n_boot)
        ]

        # 1. Single-method point estimates + 95% cluster-bootstrap CIs
        methods_res: Dict[str, Any] = {}
        for mkey, mlabel, col, is_cal in method_defs:
            pm = sub[col].values.astype(np.float64)
            r_pt = float(pearsonr(y, pm)[0])
            rho_pt = float(spearmanr(y, pm)[0])
            rmse_pt = float(np.sqrt(np.mean((y - pm) ** 2))) if is_cal else None
            mae_pt = float(np.mean(np.abs(y - pm))) if is_cal else None

            r_b, rho_b, rmse_b, mae_b = [], [], [], []
            for idx in boot_indices:
                yb, pmb = y[idx], pm[idx]
                if np.std(yb) < 1e-8 or np.std(pmb) < 1e-8:
                    continue
                r_b.append(float(np.corrcoef(yb, pmb)[0, 1]))
                rho_b.append(float(spearmanr(yb, pmb)[0]))
                if is_cal:
                    rmse_b.append(float(np.sqrt(np.mean((yb - pmb) ** 2))))
                    mae_b.append(float(np.mean(np.abs(yb - pmb))))

            entry: Dict[str, Any] = {
                "method_label": mlabel,
                "calibrated_kcal_mol": is_cal,
                "n_valid_bootstrap_replicates": len(r_b),
                "pcc": round(r_pt, 5),
                "pcc_ci95": [round(float(np.percentile(r_b, 2.5)), 5), round(float(np.percentile(r_b, 97.5)), 5)],
                "spearman": round(rho_pt, 5),
                "spearman_ci95": [round(float(np.percentile(rho_b, 2.5)), 5), round(float(np.percentile(rho_b, 97.5)), 5)],
                "rmse": round(rmse_pt, 5) if rmse_pt is not None else None,
                "rmse_ci95": (
                    [round(float(np.percentile(rmse_b, 2.5)), 5), round(float(np.percentile(rmse_b, 97.5)), 5)]
                    if is_cal
                    else None
                ),
                "mae": round(mae_pt, 5) if mae_pt is not None else None,
                "mae_ci95": (
                    [round(float(np.percentile(mae_b, 2.5)), 5), round(float(np.percentile(mae_b, 97.5)), 5)]
                    if is_cal
                    else None
                ),
            }
            methods_res[mkey] = entry

        # 2. Paired differences: ThermoState minus Comparator (exact seed=2027 draw sequence)
        paired_res: Dict[str, Any] = {}
        for mkey, mlabel, col, is_cal in method_defs[1:]:
            pc = sub[col].values.astype(np.float64)
            dr_pt = float(pearsonr(y, p_ts)[0] - pearsonr(y, pc)[0])
            drho_pt = float(spearmanr(y, p_ts)[0] - spearmanr(y, pc)[0])
            drmse_pt = float(np.sqrt(np.mean((y - p_ts) ** 2)) - np.sqrt(np.mean((y - pc) ** 2))) if is_cal else None
            dmae_pt = float(np.mean(np.abs(y - p_ts)) - np.mean(np.abs(y - pc))) if is_cal else None

            dr_b, drho_b, drmse_b, dmae_b = [], [], [], []
            for idx in boot_indices:
                yb, pfb, pcb = y[idx], p_ts[idx], pc[idx]
                if np.std(yb) < 1e-8 or np.std(pfb) < 1e-8 or np.std(pcb) < 1e-8:
                    continue
                dr_b.append(float(np.corrcoef(yb, pfb)[0, 1] - np.corrcoef(yb, pcb)[0, 1]))
                drho_b.append(float(spearmanr(yb, pfb)[0] - spearmanr(yb, pcb)[0]))
                if is_cal:
                    drmse_b.append(float(np.sqrt(np.mean((yb - pfb) ** 2)) - np.sqrt(np.mean((yb - pcb) ** 2))))
                    dmae_b.append(float(np.mean(np.abs(yb - pfb)) - np.mean(np.abs(yb - pcb))))

            dr_ci = [round(float(np.percentile(dr_b, 2.5)), 5), round(float(np.percentile(dr_b, 97.5)), 5)]
            drho_ci = [round(float(np.percentile(drho_b, 2.5)), 5), round(float(np.percentile(drho_b, 97.5)), 5)]

            p_entry: Dict[str, Any] = {
                "comparator_label": mlabel,
                "calibrated_kcal_mol": is_cal,
                "n_valid_bootstrap_replicates": len(dr_b),
                "delta_r": round(dr_pt, 5),
                "delta_r_ci95": dr_ci,
                "delta_r_ci95_excludes_zero": bool(dr_ci[0] > 0.0 or dr_ci[1] < 0.0),
                "delta_spearman": round(drho_pt, 5),
                "delta_spearman_ci95": drho_ci,
                "delta_spearman_ci95_excludes_zero": bool(drho_ci[0] > 0.0 or drho_ci[1] < 0.0),
            }

            if is_cal:
                drmse_ci = [round(float(np.percentile(drmse_b, 2.5)), 5), round(float(np.percentile(drmse_b, 97.5)), 5)]
                dmae_ci = [round(float(np.percentile(dmae_b, 2.5)), 5), round(float(np.percentile(dmae_b, 97.5)), 5)]
                wx = safe_paired_wilcoxon_detailed(y, p_ts, pc)
                p_entry.update(
                    {
                        "delta_rmse": round(float(drmse_pt), 5),
                        "delta_rmse_ci95": drmse_ci,
                        "delta_rmse_ci95_excludes_zero": bool(drmse_ci[0] > 0.0 or drmse_ci[1] < 0.0),
                        "delta_mae": round(float(dmae_pt), 5),
                        "delta_mae_ci95": dmae_ci,
                        "delta_mae_ci95_excludes_zero": bool(dmae_ci[0] > 0.0 or dmae_ci[1] < 0.0),
                        "paired_abs_error_wilcoxon": wx,
                    }
                )
                calibrated_wilcoxon_records.append((skey, mkey, float(wx["p_greater"]), float(wx["p_two_sided"])))
            else:
                p_entry.update(
                    {
                        "delta_rmse": None,
                        "delta_rmse_ci95": None,
                        "delta_rmse_ci95_excludes_zero": None,
                        "delta_mae": None,
                        "delta_mae_ci95": None,
                        "delta_mae_ci95_excludes_zero": None,
                        "paired_abs_error_wilcoxon": None,
                    }
                )
            paired_res[mkey] = p_entry

        c_sizes = [len(ix) for ix in c_idx]
        top_ci = int(np.argmax(c_sizes))
        subsets_out[skey] = {
            "subset_label": slabel,
            "description": sdesc,
            "n_variants": int(N),
            "n_protein_clusters": int(K),
            "cluster_variant_count_min": int(min(c_sizes)),
            "cluster_variant_count_median": float(np.median(c_sizes)),
            "cluster_variant_count_max": int(max(c_sizes)),
            "top_cluster_id": str(uniq_c[top_ci]),
            "top_cluster_variant_fraction": round(float(c_sizes[top_ci] / max(N, 1)), 5),
            "methods": methods_res,
            "paired_thermostate_minus_comparator": paired_res,
        }

    # 3. Benjamini-Hochberg FDR q-values across calibrated absolute-error Wilcoxon tests
    #    (a) Global across all 10 tests (5 subsets x 2 calibrated comparators)
    q_gt_10 = benjamini_hochberg_fdr([r[2] for r in calibrated_wilcoxon_records])
    q_2s_10 = benjamini_hochberg_fdr([r[3] for r in calibrated_wilcoxon_records])
    for idx_rec, (skey, mkey, _, _) in enumerate(calibrated_wilcoxon_records):
        wx_dict = subsets_out[skey]["paired_thermostate_minus_comparator"][mkey]["paired_abs_error_wilcoxon"]
        wx_dict["q_bh_global_10tests_greater"] = round(q_gt_10[idx_rec], 6)
        wx_dict["q_bh_global_10tests_two_sided"] = round(q_2s_10[idx_rec], 6)

    #    (b) Within each subset (2 calibrated comparators per subset)
    for skey in subsets_out:
        recs_s = [(mkey, subsets_out[skey]["paired_thermostate_minus_comparator"][mkey]["paired_abs_error_wilcoxon"]) for mkey in ("spurs", "thermompnn")]
        qs_gt = benjamini_hochberg_fdr([w["p_greater"] for _, w in recs_s])
        qs_2s = benjamini_hochberg_fdr([w["p_two_sided"] for _, w in recs_s])
        for j, (_, w) in enumerate(recs_s):
            w["q_bh_within_subset_2tests_greater"] = round(qs_gt[j], 6)
            w["q_bh_within_subset_2tests_two_sided"] = round(qs_2s[j], 6)

    #    (c) Within each calibrated comparator across the 5 subsets (5 tests per comparator)
    for mkey in ("spurs", "thermompnn"):
        recs_m = [subsets_out[skey]["paired_thermostate_minus_comparator"][mkey]["paired_abs_error_wilcoxon"] for skey, _, _, _ in subset_defs]
        qm_gt = benjamini_hochberg_fdr([w["p_greater"] for w in recs_m])
        qm_2s = benjamini_hochberg_fdr([w["p_two_sided"] for w in recs_m])
        for j, w in enumerate(recs_m):
            w["q_bh_within_comparator_5tests_greater"] = round(qm_gt[j], 6)
            w["q_bh_within_comparator_5tests_two_sided"] = round(qm_2s[j], 6)

    payload = {
        "benchmark": "R3-M3-S2: Paired Wild-Type Protein-Cluster Bootstrap 95% CIs Across All 5 FireProt-HF Subsets",
        "protocol": {
            "bootstrap_unit": "wild-type protein scaffold (`prot_id`)",
            "n_replicates": int(n_boot),
            "random_seed": int(seed),
            "ci_percentiles": [2.5, 97.5],
            "difference_convention": "Delta = ThermoState (5-Fold) - Comparator (positive Delta_r/Delta_rho and negative Delta_RMSE/Delta_MAE favor ThermoState)",
            "wilcoxon_definition": "Paired Wilcoxon signed-rank test on |e_comparator| - |e_ThermoState| (both one-sided H1: |e_comp| > |e_TS| matching Supplementary Table S4 and two-sided reported)",
            "fdr_method": "Benjamini-Hochberg step-up FDR across all 10 calibrated tests (5 subsets x 2 kcal/mol comparators), plus within-subset (2 tests) and within-comparator (5 tests)",
            "inferential_hierarchy_note": (
                "Primary multi-protein statistical inference uses 2,000-replicate paired wild-type protein-cluster "
                "bootstrap 95% percentile CIs (`prot_id`, seed=2027) accounting for intra-protein correlation; "
                "mutation-level paired Wilcoxon p-values and BH-FDR q-values are reported alongside as descriptive "
                "sensitivity checks matching Supplementary Table S4."
            ),
            "spearman_tie_precision_note": (
                "CSV-serialized float64 `ddG_pred` yields Spearman rho = 0.63474 on FireProt All (0.63478 under "
                "pre-serialization float32 rounding in `thermostate_complete_summary.json`, a 4e-5 tie-breaking difference)."
            ),
            "high_dkl_q75_threshold_nats": round(q75_kl, 7),
            "table_s4_verification_check": {
                "comparator": "w/o MPNN Task Adaptation on FireProt All (K=70)",
                "reproduced_delta_r_ci95": [lo_chk, hi_chk] if lo_chk is not None else None,
                "expected_table_s4_ci95": [0.0021, 0.0588],
                "exact_match": bool(lo_chk == 0.0021 and hi_chk == 0.0588),
            },
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "subsets": subsets_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[Part 2 / R3-M3-S2] Saved verified 5-subset FireProt-HF cluster bootstrap report -> {out_json} ({time.time()-t0:.2f}s)", flush=True)
    return payload


# ==================== PART 1: R3-M2-S2 COMPATIBLE SINGLE-SITE TRANSITIVITY ====================


def pick_best_gpu(min_free_mib: int = 12000) -> int:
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
            return avail[0][1]
    except Exception:
        pass
    return 0


def audit_janusddg_protocol_and_overlap(base_dir: Path, df_fp_hf: pd.DataFrame, df_mega_test: pd.DataFrame) -> Dict[str, Any]:
    """
    Inspect JanusDDG's official transitivity scripts/CSVs and ProTherm/S2450 scaffold overlap
    against FireProt-HF, S669, and Mega-Scale Held-Out Test.
    """
    janus_dir = base_dir / "data" / "baselines_2025_2026" / "JanusDDG"
    st_p = janus_dir / "data" / "Transitivity" / "Stransitive_to_process.csv"
    r_tot_p = janus_dir / "results" / "Result_Stransitive_to_process.csv"
    r_s1_p = janus_dir / "results" / "Result_Stransitive_first_random_step.csv"
    r_s2_p = janus_dir / "results" / "Result_Stransitive_second_random_step.csv"

    janus_self_consistency_r = None
    n_stransitive_rows = None
    n_stransitive_seqs = None
    if st_p.exists():
        df_st = pd.read_csv(st_p)
        n_stransitive_rows = int(len(df_st))
        n_stransitive_seqs = int(df_st["Sequence"].nunique())
    if r_tot_p.exists() and r_s1_p.exists() and r_s2_p.exists():
        d0 = pd.read_csv(r_tot_p)["DDG_JanusDDG"].values
        d12 = pd.read_csv(r_s1_p)["DDG_JanusDDG"].values + pd.read_csv(r_s2_p)["DDG_JanusDDG"].values
        janus_self_consistency_r = round(float(pearsonr(d12, d0)[0]), 6)

    s2648_p = base_dir / "data" / "abyssal" / "datasets" / "S2648.tsv"
    s2648_pdbs: set = set()
    s2648_uniprots: set = set()
    if s2648_p.exists():
        df_s2648 = pd.read_csv(s2648_p, sep="\t")
        s2648_pdbs = set(df_s2648["pdb"].dropna().astype(str).str.upper().str[:4])
        s2648_uniprots = set(df_s2648["uniprot"].dropna().astype(str).str.upper())

    fp_prots = df_fp_hf.drop_duplicates("prot_id")
    fp_pdbs = set(fp_prots["pdb_id"].astype(str).str.upper().str[:4])
    fp_uniprots = set(fp_prots["uniprot_id"].dropna().astype(str).str.upper())
    ov_pdbs = sorted(fp_pdbs & s2648_pdbs)
    ov_uniprots = sorted(fp_uniprots & s2648_uniprots)
    ov_prot_ids = sorted(
        fp_prots.loc[
            fp_prots["pdb_id"].astype(str).str.upper().str[:4].isin(s2648_pdbs)
            | fp_prots["uniprot_id"].astype(str).str.upper().isin(s2648_uniprots),
            "prot_id",
        ].tolist()
    )

    mega_pdbs_4 = set(
        p[:4].upper()
        for p in df_mega_test["prot_id"].astype(str).unique()
        if len(p) == 4 and p[0].isdigit()
    )
    mega_ov_pdbs = sorted(mega_pdbs_4 & s2648_pdbs)

    return {
        "janusddg_paper_transitivity_protocol": {
            "source_files_inspected": [
                "data/baselines_2025_2026/JanusDDG/data/Transitivity/transitivity gen.ipynb",
                "data/baselines_2025_2026/JanusDDG/notebooks/Exemple_Transitivity.ipynb",
                "data/baselines_2025_2026/JanusDDG/transitivity_results/transitivity_images.ipynb",
                "data/baselines_2025_2026/JanusDDG/JanusDDG_Docker/JanusDDG_fine_tuning.ipynb",
            ],
            "n_stransitive_rows": n_stransitive_rows,
            "n_stransitive_unique_sequences": n_stransitive_seqs,
            "reproduced_janusddg_random_intermediate_self_consistency_pcc": janus_self_consistency_r,
            "how_janusddg_defines_transitivity": (
                "In JanusDDG (Barducci et al., Commun. Biol. 2026 / arXiv:2504.03278), `transitivity gen.ipynb` "
                "samples a synthetic random intermediate amino acid R in A_20 (`RANDOM`, with NO experimental ddG "
                "measurement for WT->R or R->M), queries step 1 (`WT -> R` on WT sequence) and step 2 (`R -> M` on "
                "sequence mutated to R at the focal position via `change_Seq(Sequence, POS, RANDOM)`), and measures "
                "only internal model self-consistency `Pearson(pred(WT->R) + pred(R->M), pred(WT->M)) = 0.97668` "
                "(plus N-step random walks on S669). Moreover, `JanusDDG_fine_tuned.pth` was explicitly fine-tuned "
                "with a 3-state cycle-consistency ('hydra_slim') penalty on ProTherm S2450."
            ),
            "our_experimental_transitivity_upgrade": (
                "Here we construct true experimentally grounded mutant-to-mutant pairs `(A -> B)` (`A != WT`, "
                "`B != WT`, `A != B`) at every benchmark locus having >= 2 distinct experimental point mutations "
                "`(WT -> A, WT -> B)` on the same wild-type scaffold, and directly query each model for `A -> B` "
                "(setting the focal residue to `A` on the WT structure/sequence) against experimental "
                "`ddG_exp(A -> B) = ddG_exp(WT -> B) - ddG_exp(WT -> A)` alongside empirical `eps_pair` and `eps_trans`."
            ),
        },
        "protherm_s2450_s2648_overlap_audit": {
            "fireprot_hf_total_proteins": int(len(fp_prots)),
            "fireprot_hf_overlapping_s2648_pdb_count": len(ov_pdbs),
            "fireprot_hf_overlapping_s2648_uniprot_count": len(ov_uniprots),
            "fireprot_hf_overlapping_s2648_prot_ids_count": len(ov_prot_ids),
            "fireprot_hf_overlapping_s2648_pdbs": ov_pdbs,
            "fireprot_hf_s2648_disjoint_prot_ids_count": int(len(fp_prots) - len(ov_prot_ids)),
            "fireprot_hf_overlapping_prot_ids_set": ov_prot_ids,
            "megascale_test_overlapping_s2648_4char_pdbs": mega_ov_pdbs,
            "transparency_note": (
                f"JanusDDG's ProTherm/S2450 training set overlaps {len(ov_pdbs)}/70 wild-type PDB IDs "
                f"({len(ov_uniprots)}/70 UniProt IDs; {len(ov_prot_ids)}/70 chains total) in FireProt-HF. "
                "We therefore flag JanusDDG with an explicit training-overlap footnote on full FireProt-HF and "
                "additionally evaluate the strict ProTherm/S2648-disjoint FireProt-HF subset alongside clean blind S669 "
                "and held-out Mega-Scale Test."
            ),
        },
    }


def _read_proc_table(proc_dir: Path, stem: str) -> pd.DataFrame:
    csv_p = proc_dir / f"{stem}.csv"
    if csv_p.exists():
        return pd.read_csv(csv_p)
    pq_p = proc_dir / f"{stem}.parquet"
    if pq_p.exists():
        return pd.read_parquet(pq_p)
    raise FileNotFoundError(f"Neither {csv_p} nor {pq_p} found.")


def build_transitivity_pair_sets(base_dir: Path, overlapping_fp_prots: set) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Construct unique multi-mutant site tables (per benchmark) and all ordered `A -> B`
    (`A != WT, B != WT, A != B`) transitivity evaluation DataFrames.
    """
    # --- 1. Blind S669 ---
    df_s669 = _read_proc_table(base_dir / "data" / "processed", "s669")
    df_s669_ab = pd.read_csv(base_dir / "data" / "abyssal" / "datasets" / "S669.tsv", sep="\t")
    df_s669 = df_s669.merge(
        df_s669_ab[["pH", "T", "reference"]],
        left_on="row_idx",
        right_index=True,
        how="left",
    )
    df_s669["site_key"] = (
        df_s669["pdb_path"].astype(str) + "|" + df_s669["chain"].astype(str) + "|" + df_s669["pos_idx"].astype(int).astype(str)
    )
    s669_site_counts = df_s669.groupby("site_key")["mt_aa"].nunique()
    s669_multi_keys = set(s669_site_counts[s669_site_counts >= 2].index)
    df_s669_multi = df_s669[df_s669["site_key"].isin(s669_multi_keys)].reset_index(drop=True)
    uniq_sites_s669 = (
        df_s669_multi[["site_key", "prot_id", "pdb_path", "chain", "pos_idx", "wt_aa", "seq"]]
        .drop_duplicates("site_key")
        .sort_values("site_key")
        .reset_index(drop=True)
    )
    s669_key_to_uidx = {k: i for i, k in enumerate(uniq_sites_s669["site_key"])}

    s669_pairs_all = []
    s669_discordant_notes = []
    for sk, grp in df_s669_multi.groupby("site_key", sort=True):
        u_i = s669_key_to_uidx[sk]
        rows = list(grp.itertuples(index=False))
        assert len(rows) == len({r.mt_aa for r in rows}), f"Unexpected duplicate mt_aa at S669 site {sk}"
        for ra in rows:
            for rb in rows:
                if ra.mt_aa == rb.mt_aa:
                    continue
                ph_ok = pd.notna(ra.pH) and pd.notna(rb.pH) and abs(float(ra.pH) - float(rb.pH)) < 1e-6
                t_both_finite = pd.notna(ra.T) and pd.notna(rb.T)
                t_ok_strict = t_both_finite and abs(float(ra.T) - float(rb.T)) < 1e-6
                t_both_nan = pd.isna(ra.T) and pd.isna(rb.T)
                ref_ok = str(ra.reference).strip() == str(rb.reference).strip()
                strict_t_ph = bool(ph_ok and t_ok_strict)
                same_ph_doi_nonconflicting_t = bool(ph_ok and ref_ok and (t_ok_strict or t_both_nan))
                if not strict_t_ph and ra.mt_aa < rb.mt_aa:
                    s669_discordant_notes.append(
                        {
                            "prot_id": ra.prot_id,
                            "pos_idx": int(ra.pos_idx),
                            "wt_aa": ra.wt_aa,
                            "pair_unordered": f"{ra.mt_aa}<->{rb.mt_aa}",
                            "pH_A": None if pd.isna(ra.pH) else float(ra.pH),
                            "T_A": None if pd.isna(ra.T) else float(ra.T),
                            "ref_A": str(ra.reference),
                            "pH_B": None if pd.isna(rb.pH) else float(rb.pH),
                            "T_B": None if pd.isna(rb.T) else float(rb.T),
                            "ref_B": str(rb.reference),
                            "same_pH_and_DOI_both_T_missing": bool(same_ph_doi_nonconflicting_t),
                        }
                    )
                s669_pairs_all.append(
                    {
                        "site_uidx": u_i,
                        "site_key": sk,
                        "prot_id": ra.prot_id,
                        "pos_idx": int(ra.pos_idx),
                        "wt_idx": AA_TO_IDX[ra.wt_aa],
                        "a_idx": AA_TO_IDX[ra.mt_aa],
                        "b_idx": AA_TO_IDX[rb.mt_aa],
                        "wt_aa": ra.wt_aa,
                        "aa_A": ra.mt_aa,
                        "aa_B": rb.mt_aa,
                        "ddg_wt_to_A": float(ra.ddG),
                        "ddg_wt_to_B": float(rb.ddG),
                        "ddg_exp_A_to_B": float(rb.ddG) - float(ra.ddG),
                        "strict_identical_T_pH": strict_t_ph,
                        "strict_identical_T_pH_DOI": bool(strict_t_ph and ref_ok),
                        "same_pH_DOI_nonconflicting_T": same_ph_doi_nonconflicting_t,
                    }
                )
    df_s669_pairs_all = pd.DataFrame(s669_pairs_all)
    assert (df_s669_pairs_all["strict_identical_T_pH"] == df_s669_pairs_all["strict_identical_T_pH_DOI"]).all()

    # --- 2. Held-Out FireProt-HF ---
    df_fp = pd.read_csv(base_dir / "results" / "fireprot_hf_metadata_and_baselines.csv")
    df_fp["site_key"] = (
        df_fp["pdb_path"].astype(str) + "|" + df_fp["chain"].astype(str) + "|" + df_fp["pos_idx"].astype(int).astype(str)
    )
    fp_site_counts = df_fp.groupby("site_key")["mt_aa"].nunique()
    fp_multi_keys = set(fp_site_counts[fp_site_counts >= 2].index)
    df_fp_multi = df_fp[df_fp["site_key"].isin(fp_multi_keys)].reset_index(drop=True)
    uniq_sites_fp = (
        df_fp_multi[["site_key", "prot_id", "pdb_id", "uniprot_id", "pdb_path", "chain", "pos_idx", "wt_aa", "seq"]]
        .drop_duplicates("site_key")
        .sort_values("site_key")
        .reset_index(drop=True)
    )
    fp_key_to_uidx = {k: i for i, k in enumerate(uniq_sites_fp["site_key"])}

    fp_pairs_all = []
    for sk, grp in df_fp_multi.groupby("site_key", sort=True):
        u_i = fp_key_to_uidx[sk]
        rows = list(grp.itertuples(index=False))
        for ra in rows:
            for rb in rows:
                if ra.mt_aa == rb.mt_aa:
                    continue
                fp_pairs_all.append(
                    {
                        "site_uidx": u_i,
                        "site_key": sk,
                        "prot_id": ra.prot_id,
                        "pos_idx": int(ra.pos_idx),
                        "wt_idx": AA_TO_IDX[ra.wt_aa],
                        "a_idx": AA_TO_IDX[ra.mt_aa],
                        "b_idx": AA_TO_IDX[rb.mt_aa],
                        "wt_aa": ra.wt_aa,
                        "aa_A": ra.mt_aa,
                        "aa_B": rb.mt_aa,
                        "ddg_wt_to_A": float(ra.ddG),
                        "ddg_wt_to_B": float(rb.ddG),
                        "ddg_exp_A_to_B": float(rb.ddG) - float(ra.ddG),
                        "in_protherm_s2648": bool(ra.prot_id in overlapping_fp_prots),
                    }
                )
    df_fp_pairs_all = pd.DataFrame(fp_pairs_all)

    # Map raw `fireprot_HF.csv` measurements to build strict identical-condition FireProt-HF subsets
    from Bio.Align import PairwiseAligner
    from geometry_utils import parse_protein_geometry

    fp_raw = pd.read_csv(base_dir / "data" / "ThermoMPNN" / "data_all" / "testing" / "fireprot_HF.csv")
    fp_raw = fp_raw.dropna(subset=["ddG", "pdb_id_corrected", "chain", "wild_type", "mutation"]).copy()
    fp_raw["pdb_clean"] = fp_raw["pdb_id_corrected"].astype(str).str.strip().str.upper().str[:4]
    fp_raw["chain_clean"] = fp_raw["chain"].astype(str).str.strip()
    fp_raw["prot_id"] = fp_raw["pdb_clean"] + "_" + fp_raw["chain_clean"]
    fp_raw = fp_raw[fp_raw["prot_id"].isin(set(df_fp["prot_id"]))].reset_index(drop=True)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    pg_cache = {
        r0.prot_id: (str(r0.pdb_path), str(r0.chain), parse_protein_geometry(str(r0.pdb_path), str(r0.chain)))
        for r0 in df_fp.drop_duplicates("prot_id").itertuples(index=False)
    }

    raw_fp_records = []
    for _, r in fp_raw.iterrows():
        pid = r["prot_id"]
        pdb_p, ch_s, pg = pg_cache[pid]
        seq_pdb, res_ids = pg["seq"], pg["res_ids"]
        wt = str(r["wild_type"]).strip().upper()
        mt = str(r["mutation"]).strip().upper()
        if wt not in AA_TO_IDX or mt not in AA_TO_IDX or wt == mt:
            continue
        pos_idx: Optional[int] = None
        fp_pseq = str(r.get("pdb_sequence", ""))
        if pd.notna(r.get("pdb_position")) and len(fp_pseq) > 10:
            ppos = int(r["pdb_position"])
            if 0 <= ppos < len(fp_pseq) and fp_pseq[ppos] == wt:
                aln = aligner.align(fp_pseq.replace("X", "-"), seq_pdb)[0]
                for (a0, a1), (b0, b1) in zip(*aln.aligned):
                    if a0 <= ppos < a1:
                        cand = b0 + (ppos - a0)
                        if 0 <= cand < len(seq_pdb) and seq_pdb[cand] == wt:
                            pos_idx = int(cand)
                        break
        if pos_idx is None and pd.notna(r.get("position")):
            for cand_str in [str(int(r["position"])), str(int(r.get("pdb_position", -99)) + 1)]:
                if cand_str in res_ids:
                    c_i = res_ids.index(cand_str)
                    if seq_pdb[c_i] == wt:
                        pos_idx = int(c_i)
                        break
        if pos_idx is None:
            continue
        skey_r = f"{pdb_p}|{ch_s}|{pos_idx}"
        if skey_r not in fp_key_to_uidx:
            continue
        raw_fp_records.append(
            {
                "site_key": skey_r,
                "site_uidx": fp_key_to_uidx[skey_r],
                "prot_id": pid,
                "pos_idx": pos_idx,
                "wt_aa": wt,
                "mt_aa": mt,
                "ddG": float(r["ddG"]),
                "pH": float(r["pH"]) if pd.notna(r.get("pH")) else np.nan,
                "method": str(r["method"]).strip() if pd.notna(r.get("method")) else None,
                "technique": str(r["technique"]).strip() if pd.notna(r.get("technique")) else None,
                "publication_doi": str(r["publication_doi"]).strip() if pd.notna(r.get("publication_doi")) else None,
            }
        )
    df_fp_raw_mapped = pd.DataFrame(raw_fp_records)

    def _build_cond_matched_fp_pairs(cond_cols: List[str]) -> pd.DataFrame:
        sub = df_fp_raw_mapped.dropna(subset=cond_cols).copy()
        grp_cols = ["site_key", "site_uidx", "prot_id", "pos_idx", "wt_aa", *cond_cols, "mt_aa"]
        sub_dedup = sub.groupby(grp_cols, as_index=False)["ddG"].mean()
        cond_pairs = []
        for _, g in sub_dedup.groupby(["site_key", "site_uidx", "prot_id", "pos_idx", "wt_aa", *cond_cols], sort=True):
            if len(g) < 2:
                continue
            rows_g = list(g.itertuples(index=False))
            for ra in rows_g:
                for rb in rows_g:
                    if ra.mt_aa == rb.mt_aa:
                        continue
                    cond_pairs.append(
                        {
                            "site_uidx": int(ra.site_uidx),
                            "site_key": ra.site_key,
                            "prot_id": ra.prot_id,
                            "pos_idx": int(ra.pos_idx),
                            "wt_idx": AA_TO_IDX[ra.wt_aa],
                            "a_idx": AA_TO_IDX[ra.mt_aa],
                            "b_idx": AA_TO_IDX[rb.mt_aa],
                            "wt_aa": ra.wt_aa,
                            "aa_A": ra.mt_aa,
                            "aa_B": rb.mt_aa,
                            "ddg_wt_to_A": float(ra.ddG),
                            "ddg_wt_to_B": float(rb.ddG),
                            "ddg_exp_A_to_B": float(rb.ddG) - float(ra.ddG),
                            "in_protherm_s2648": bool(ra.prot_id in overlapping_fp_prots),
                        }
                    )
        df_cp = pd.DataFrame(cond_pairs)
        # If the exact same `(site_key, aa_A, aa_B)` was measured independently in >1 matched study, average target cleanly
        df_cp = (
            df_cp.groupby(
                ["site_uidx", "site_key", "prot_id", "pos_idx", "wt_idx", "a_idx", "b_idx", "wt_aa", "aa_A", "aa_B", "in_protherm_s2648"],
                as_index=False,
            )[["ddg_wt_to_A", "ddg_wt_to_B", "ddg_exp_A_to_B"]]
            .mean()
            .sort_values(["site_uidx", "a_idx", "b_idx"])
            .reset_index(drop=True)
        )
        return df_cp

    df_fp_strict_assay = _build_cond_matched_fp_pairs(["publication_doi", "pH", "method", "technique"])
    df_fp_same_ph_doi = _build_cond_matched_fp_pairs(["publication_doi", "pH"])

    # --- 3. Held-Out Mega-Scale Test (`28` scaffolds) ---
    df_mega = pd.read_parquet(base_dir / "data" / "processed" / "mega_test.parquet")
    df_mega["site_key"] = (
        df_mega["pdb_path"].astype(str) + "|" + df_mega["chain"].astype(str) + "|" + df_mega["pos_idx"].astype(int).astype(str)
    )
    mega_site_counts = df_mega.groupby("site_key")["mt_aa"].nunique()
    mega_multi_keys = set(mega_site_counts[mega_site_counts >= 2].index)
    df_mega_multi = df_mega[df_mega["site_key"].isin(mega_multi_keys)].reset_index(drop=True)
    uniq_sites_mega = (
        df_mega_multi[["site_key", "prot_id", "pdb_path", "chain", "pos_idx", "wt_aa", "seq"]]
        .drop_duplicates("site_key")
        .sort_values("site_key")
        .reset_index(drop=True)
    )
    mega_key_to_uidx = {k: i for i, k in enumerate(uniq_sites_mega["site_key"])}

    # Vectorized pair construction across 1,561 Mega-Scale Test sites -> 487,212 ordered pairs
    mega_chunks = []
    for sk, grp in df_mega_multi.groupby("site_key", sort=True):
        u_i = mega_key_to_uidx[sk]
        m = len(grp)
        assert m == grp["mt_aa"].nunique()
        mt_aas = grp["mt_aa"].values
        mt_idxs = np.array([AA_TO_IDX[a] for a in mt_aas], dtype=np.int64)
        ddgs = grp["ddG"].values.astype(np.float64)
        ia_grid, ib_grid = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        off = ia_grid != ib_grid
        ia_f, ib_f = ia_grid[off], ib_grid[off]
        n_p = len(ia_f)
        wt_aa = str(grp["wt_aa"].iloc[0])
        prot_id = str(grp["prot_id"].iloc[0])
        pos_i = int(grp["pos_idx"].iloc[0])
        mega_chunks.append(
            pd.DataFrame(
                {
                    "site_uidx": np.full(n_p, u_i, dtype=np.int64),
                    "prot_id": [prot_id] * n_p,
                    "pos_idx": np.full(n_p, pos_i, dtype=np.int64),
                    "wt_idx": np.full(n_p, AA_TO_IDX[wt_aa], dtype=np.int64),
                    "a_idx": mt_idxs[ia_f],
                    "b_idx": mt_idxs[ib_f],
                    "ddg_wt_to_A": ddgs[ia_f],
                    "ddg_wt_to_B": ddgs[ib_f],
                    "ddg_exp_A_to_B": ddgs[ib_f] - ddgs[ia_f],
                }
            )
        )
    df_mega_pairs = pd.concat(mega_chunks, ignore_index=True)

    uniq_sites = {
        "s669": uniq_sites_s669,
        "fireprot_hf": uniq_sites_fp,
        "megascale_test": uniq_sites_mega,
    }
    pair_sets = {
        "s669_all_same_site": df_s669_pairs_all,
        "s669_strict_identical_T_pH": df_s669_pairs_all[df_s669_pairs_all["strict_identical_T_pH"]].reset_index(drop=True),
        "s669_identical_pH_DOI_nonconflicting_T": df_s669_pairs_all[df_s669_pairs_all["same_pH_DOI_nonconflicting_T"]].reset_index(drop=True),
        "fireprot_hf_all_same_site": df_fp_pairs_all,
        "fireprot_hf_strict_identical_assay": df_fp_strict_assay,
        "fireprot_hf_identical_pH_DOI": df_fp_same_ph_doi,
        "fireprot_hf_protherm_s2648_disjoint": df_fp_pairs_all[~df_fp_pairs_all["in_protherm_s2648"]].reset_index(drop=True),
        "megascale_test_all_same_site": df_mega_pairs,
    }
    dataset_audit = {
        "s669_total_variants": int(len(df_s669)),
        "s669_total_sites": int(df_s669["site_key"].nunique()),
        "s669_multi_mutant_sites": int(len(uniq_sites_s669)),
        "s669_multi_mutant_variants": int(len(df_s669_multi)),
        "s669_discordant_or_missing_T_unordered_pairs": s669_discordant_notes,
        "fireprot_hf_total_variants": int(len(df_fp)),
        "fireprot_hf_total_sites": int(df_fp["site_key"].nunique()),
        "fireprot_hf_multi_mutant_sites": int(len(uniq_sites_fp)),
        "fireprot_hf_multi_mutant_variants": int(len(df_fp_multi)),
        "fireprot_hf_condition_note": (
            "In FireProtDB (`fireprot_HF.csv`), `tm` records mutant melting temperature T_m (varying across mutants "
            "with dTm) rather than isothermal assay temperature T; assay condition identity is therefore defined by "
            "exact matching of non-null `(publication_doi, pH, method, technique)` (and sensitivity subset `(publication_doi, pH)`)."
        ),
        "megascale_test_total_variants": int(len(df_mega)),
        "megascale_test_total_sites": int(df_mega["site_key"].nunique()),
        "megascale_test_multi_mutant_sites": int(len(uniq_sites_mega)),
        "megascale_test_ordered_pairs": int(len(df_mega_pairs)),
    }
    return uniq_sites, pair_sets, dataset_audit


# ==================== MODEL MATRIX EXTRACTORS (`20 x 20` DIRECT `a -> b` QUERIES) ====================


def extract_thermostate_family_matrices(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    ckpt_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Extract exact 20x20 transition matrices `M[u, a, b] = pred_direct(a -> b)` across all
    multi-mutant sites for:
      1. `thermostate_hodge_5fold` (FP64 Helmholtz-Hodge projected 5-fold ensemble, plus FP32 audit)
      2. `thermostate_unprojected_antisym_5fold` (Unprojected skew-symmetric pairwise `M_{a,b}`)
      3. `direct_scalar_20_5fold` (`checkpoints/omega_subset_sensitivity/direct_scalar_20_m20_fold{0..4}.pt`)
    """
    import torch
    from ablation_models import ThermoStateAblation
    from run_omega_subset_sensitivity import DirectScalar20ThermoStateNet, GPUSiteStore
    from thermostate_model import helmholtz_hodge_potentials

    with torch.no_grad():
        return _extract_thermostate_family_matrices_impl(
            base_dir,
            uniq_sites,
            device,
            torch,
            ThermoStateAblation,
            DirectScalar20ThermoStateNet,
            GPUSiteStore,
            helmholtz_hodge_potentials,
            ckpt_dir=ckpt_dir,
        )


def _extract_thermostate_family_matrices_impl(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    torch: Any,
    ThermoStateAblation: Any,
    DirectScalar20ThermoStateNet: Any,
    GPUSiteStore: Any,
    helmholtz_hodge_potentials: Any,
    ckpt_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:

    feat_dir = base_dir / "features"
    ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (base_dir / "checkpoints")
    omega_ckpt_dir = ckpt_dir / "omega_subset_sensitivity"
    if not omega_ckpt_dir.exists():
        omega_ckpt_dir = base_dir / "checkpoints" / "omega_subset_sensitivity"

    all_keys = json.loads((feat_dir / "site_keys.json").read_text())
    store_all = GPUSiteStore(feat_dir, all_keys, device, prefix="all_sites")
    fp_keys_p = feat_dir / "fireprot_nonhomol_keys.json"
    has_fp_cache = fp_keys_p.exists() and (
        ((feat_dir / "fireprot_multiscale.npz").exists() and (feat_dir / "fireprot_dec2_star.npz").exists())
        or (feat_dir / "fireprot_planA.npz").exists()
        or (feat_dir / "fireprot_features.npz").exists()
    )
    if has_fp_cache:
        fp_keys = json.loads(fp_keys_p.read_text())
        store_fp = GPUSiteStore(feat_dir, fp_keys, device, prefix="fireprot")
    else:
        store_fp = store_all

    # Verify `thermostate_fold{i}.pt` (or `full_fold{i}.pt`) and `pairwise_antisym_fold{i}.pt` share identical weights
    weight_diff_max = 0.0
    ts_models_64 = []
    ts_models_32 = []
    ds_models_64 = []
    for fold_i in range(5):
        cp_ts = ckpt_dir / f"thermostate_fold{fold_i}.pt"
        if not cp_ts.exists():
            alt_ts = ckpt_dir / f"full_fold{fold_i}.pt"
            if alt_ts.exists():
                cp_ts = alt_ts
        raw_ts = torch.load(cp_ts, map_location="cpu", weights_only=True)
        sd_ts = {k.replace("core.", "", 1): v for k, v in raw_ts.items()} if any(k.startswith("core.") for k in raw_ts) else raw_ts
        cp_pa = ckpt_dir / f"pairwise_antisym_fold{fold_i}.pt"
        if cp_pa.exists():
            raw_pa = torch.load(cp_pa, map_location="cpu", weights_only=True)
            sd_pa = {k.replace("core.", "", 1): v for k, v in raw_pa.items()} if any(k.startswith("core.") for k in raw_pa) else raw_pa
            for k in sd_ts:
                weight_diff_max = max(weight_diff_max, float((sd_ts[k].float() - sd_pa[k].float()).abs().max().item()))

        m64 = ThermoStateAblation(variant="full", mpnn_ckpt_path=None).to(device)
        m64.load_state_dict(sd_ts, strict=True)
        m64.mpnn_adapter.is_active_ft = True
        m64.double().eval()
        ts_models_64.append(m64)

        m32 = ThermoStateAblation(variant="full", mpnn_ckpt_path=None).to(device)
        m32.load_state_dict(sd_ts, strict=True)
        m32.mpnn_adapter.is_active_ft = True
        m32.float().eval()
        ts_models_32.append(m32)

        sd_ds = torch.load(
            omega_ckpt_dir / f"direct_scalar_20_m20_fold{fold_i}.pt",
            map_location="cpu",
            weights_only=True,
        )
        md64 = DirectScalar20ThermoStateNet(mpnn_ckpt_path=None).to(device)
        md64.load_state_dict(sd_ds, strict=True)
        md64.mpnn_adapter.is_active_ft = True
        md64.double().eval()
        ds_models_64.append(md64)

    assert weight_diff_max == 0.0, f"Expected identical weights for pairwise_antisym vs thermostate, got {weight_diff_max}"

    out: Dict[str, Dict[str, np.ndarray]] = {
        "thermostate_hodge_5fold": {},
        "thermostate_hodge_5fold_fp32": {},
        "thermostate_unprojected_antisym_5fold": {},
        "direct_scalar_20_5fold": {},
    }

    for bkey, df_u in uniq_sites.items():
        store = store_fp if bkey == "fireprot_hf" else store_all
        s_ids = torch.tensor(
            [
                store.resolve_site_key(k) if hasattr(store, "resolve_site_key") else store.site_key_to_idx[k]
                for k in df_u["site_key"]
            ],
            dtype=torch.long,
            device=device,
        )
        U = len(s_ids)
        bs = 256

        raw64_folds, raw32_folds, ds64_folds = [], [], []
        for fold_i in range(5):
            c64, c32, cd64 = [], [], []
            for st in range(0, U, bs):
                b_raw = store.gather(s_ids[st : st + bs])
                b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in b_raw.items()}
                b32 = {k: (v.float() if v.is_floating_point() else v) for k, v in b_raw.items()}
                c64.append(ts_models_64[fold_i].forward_raw_matrix(b64)[0])
                c32.append(ts_models_32[fold_i].forward_raw_matrix(b32)[0])
                cd64.append(ds_models_64[fold_i].forward_raw_matrix(b64)[0])
            raw64_folds.append(torch.cat(c64, dim=0))
            raw32_folds.append(torch.cat(c32, dim=0))
            ds64_folds.append(torch.cat(cd64, dim=0))

        raw_M_64 = torch.stack(raw64_folds, dim=0).mean(dim=0)
        _, PM_64 = helmholtz_hodge_potentials(raw_M_64)

        raw_M_32 = torch.stack(raw32_folds, dim=0).mean(dim=0)
        _, PM_32 = helmholtz_hodge_potentials(raw_M_32)

        ds_M_64 = torch.stack(ds64_folds, dim=0).mean(dim=0)

        out["thermostate_hodge_5fold"][bkey] = PM_64.detach().cpu().numpy().astype(np.float64)
        out["thermostate_hodge_5fold_fp32"][bkey] = PM_32.detach().cpu().numpy().astype(np.float64)
        out["thermostate_unprojected_antisym_5fold"][bkey] = raw_M_64.detach().cpu().numpy().astype(np.float64)
        out["direct_scalar_20_5fold"][bkey] = ds_M_64.detach().cpu().numpy().astype(np.float64)

    del ts_models_64, ts_models_32, ds_models_64, store_all, store_fp
    torch.cuda.empty_cache()
    return out, {"pairwise_antisym_vs_thermostate_max_weight_diff": weight_diff_max}


def extract_thermompnn_direct_matrices(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    import torch

    with torch.no_grad():
        return _extract_thermompnn_direct_matrices_impl(
            base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity
        )


def _extract_thermompnn_direct_matrices_impl(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Extract exact 20x20 direct-query transition matrices `M[u, a, b]` (`WT_struct + seq_with_a -> b`)
    for official ThermoMPNN (`thermoMPNN_default.pt`) across all multi-mutant sites.
    """
    import torch
    from Bio.Align import PairwiseAligner
    from protein_mpnn_utils import alt_parse_PDB, parse_PDB, tied_featurize
    from transfer_model import ALPHABET, TransferModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    class AttrDict(dict):
        def __getattr__(self, k):
            return self[k]

    tm_dir = base_dir / "data" / "ThermoMPNN"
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
    aa20_t = torch.tensor(aa20_to_mpnn, device=device, dtype=torch.long)
    feat_cache: Dict[Tuple[str, str], Any] = {}
    out_mats: Dict[str, np.ndarray] = {}

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    for bkey, df_u in uniq_sites.items():
        mats = np.zeros((len(df_u), 20, 20), dtype=np.float64)
        for u_idx, r in enumerate(df_u.itertuples(index=False)):
            ck = (str(r.pdb_path), str(r.chain))
            if ck not in feat_cache:
                pdb_d = alt_parse_PDB(str(r.pdb_path), [str(r.chain)])
                if not pdb_d or len(pdb_d[0]["seq"]) == 0:
                    pdb_d = parse_PDB(str(r.pdb_path))
                pdb_seq = pdb_d[0]["seq"]
                aln = aligner.align(str(r.seq), pdb_seq.replace("-", "X"))[0]
                idx_map = {
                    ka: kb
                    for (a0, a1), (b0, b1) in zip(*aln.aligned)
                    for ka, kb in zip(range(a0, a1), range(b0, b1))
                }
                (
                    X, S, mask, _, chain_M, chain_encoding_all,
                    _, _, _, _, _, _, residue_idx, _, _, _, _, _, _, _,
                ) = tied_featurize([pdb_d[0]], device, None, None, None, None, None, None, ca_only=False)
                feat_cache[ck] = (pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all)

            pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all = feat_cache[ck]
            pos_orig = int(r.pos_idx)
            pos = idx_map.get(pos_orig, -1)
            if pos < 0 or pos >= len(pdb_seq) or pdb_seq[pos] != r.wt_aa:
                clean_p = base_dir / "pdb" / "clean_all_1toL" / f"{Path(str(r.pdb_path)).stem}_{r.chain}.pdb"
                ck_clean = (str(clean_p), "A")
                if clean_p.exists():
                    if ck_clean not in feat_cache:
                        pdb_dc = alt_parse_PDB(str(clean_p), ["A"])
                        seq_c = pdb_dc[0]["seq"]
                        (
                            Xc, Sc, mc, _, cMc, cec,
                            _, _, _, _, _, _, ric, _, _, _, _, _, _, _,
                        ) = tied_featurize([pdb_dc[0]], device, None, None, None, None, None, None, ca_only=False)
                        feat_cache[ck_clean] = (seq_c, {i: i for i in range(len(seq_c))}, Xc, Sc, mc, cMc, ric, cec)
                    pdb_seq, idx_map, X, S, mask, chain_M, residue_idx, chain_encoding_all = feat_cache[ck_clean]
                    pos = pos_orig
            assert 0 <= pos < len(pdb_seq) and pdb_seq[pos] == r.wt_aa, f"ThermoMPNN mapping failed at {r.site_key}"

            L = X.size(1)
            Xb = X.expand(20, -1, -1, -1)
            Sb = S.repeat(20, 1)
            Sb[:, pos] = aa20_t
            mb = mask.expand(20, -1)
            cmb = chain_M.expand(20, -1)
            rib = residue_idx.expand(20, -1)
            ceb = chain_encoding_all.expand(20, -1)
            dec_ord = torch.arange(L, device=device).unsqueeze(0).expand(20, -1)

            all_hid, mpnn_emb, _ = tm_model.prot_mpnn(
                Xb, Sb, mb, cmb, rib, ceb, None, use_input_decoding_order=True, decoding_order=dec_ord
            )
            mpnn_hid = torch.cat(all_hid[: tm_model.num_final_layers], -1)
            lin_in = tm_model.light_attention(
                torch.cat([mpnn_hid[:, pos, :], mpnn_emb[:, pos, :]], -1).unsqueeze(-1), mb
            )
            ddg_o = tm_model.ddg_out(tm_model.both_out(lin_in).unsqueeze(-1)).squeeze(-1)[:, aa20_to_mpnn]
            M20 = (ddg_o - torch.diag(ddg_o).unsqueeze(1)).detach().cpu().numpy().astype(np.float64)
            np.fill_diagonal(M20, 0.0)
            mats[u_idx] = M20
        out_mats[bkey] = mats

    # Cross-check WT->MT and MT->WT against locked S669 CSV
    s669_meta = pd.read_csv(base_dir / "results" / "s669_dual3d_metadata_and_baselines.csv")
    s669_proc = _read_proc_table(base_dir / "data" / "processed", "s669")
    s669_proc["site_key"] = (
        s669_proc["pdb_path"].astype(str) + "|" + s669_proc["chain"].astype(str) + "|" + s669_proc["pos_idx"].astype(int).astype(str)
    )
    sk_map = {k: i for i, k in enumerate(uniq_sites["s669"]["site_key"])}
    dir_diffs, inv_diffs, dir_mat_v, dir_csv_v = [], [], [], []
    for row_i, r in s669_proc.iterrows():
        if r["site_key"] in sk_map:
            ui = sk_map[r["site_key"]]
            wi, mi = AA_TO_IDX[r["wt_aa"]], AA_TO_IDX[r["mt_aa"]]
            pm_d = float(out_mats["s669"][ui, wi, mi])
            pc_d = float(s669_meta.loc[row_i, "thermompnn_dir"])
            pm_i = float(out_mats["s669"][ui, mi, wi])
            pc_i = float(s669_meta.loc[row_i, "thermompnn_inv_seqswap"])
            dir_diffs.append(abs(pm_d - pc_d))
            inv_diffs.append(abs(pm_i - pc_i))
            dir_mat_v.append(pm_d)
            dir_csv_v.append(pc_d)
    max_dir_diff = float(max(dir_diffs))
    max_inv_diff = float(max(inv_diffs))
    mae_dir_diff = float(np.mean(dir_diffs))
    pcc_dir_match = float(pearsonr(dir_mat_v, dir_csv_v)[0])
    # Deterministic left-to-right decoding_order=0..L-1 (matching Table S7b) agrees with unseeded TransferModel.forward within ~4.5e-3 max / <5e-4 MAE (r > 0.99999)
    if not (max_dir_diff < 0.01 and max_inv_diff < 0.01 and pcc_dir_match > 0.99995):
        msg_tm = f"[Part 1][WARN] ThermoMPNN locked-CSV check delta: max_dir={max_dir_diff}, max_inv={max_inv_diff}, r={pcc_dir_match}"
        if strict_manuscript_parity:
            raise AssertionError(msg_tm)
        print(msg_tm, flush=True)

    del tm_model, feat_cache
    torch.cuda.empty_cache()
    return out_mats, {
        "s669_wt_to_mt_mae_diff_vs_locked_csv": mae_dir_diff,
        "s669_wt_to_mt_max_abs_diff_vs_locked_csv": max_dir_diff,
        "s669_mt_to_wt_seqswap_max_abs_diff_vs_locked_csv": max_inv_diff,
        "s669_wt_to_mt_pcc_vs_locked_csv": pcc_dir_match,
        "note": "Uses deterministic left-to-right decoding_order=0..L-1 matching Supplementary Table S7b (eliminating unseeded torch.randn decoding-order jitter).",
    }


def extract_spurs_direct_matrices(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    import torch

    with torch.no_grad():
        return _extract_spurs_direct_matrices_impl(
            base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity
        )


def _extract_spurs_direct_matrices_impl(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Extract exact 20x20 direct-query transition matrices `M[u, a, b]` (`WT_struct + seq_with_a -> b`)
    for SPURS (`cyclization9/SPURS`), including a startup unit test proving B=20 batched in-memory
    equivalence (`< 1e-4` kcal/mol) against 20 disk-serialized `override_res` PDBs.
    """
    import torch
    import torch.nn.functional as F

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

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

    spurs_root = str(base_dir / "data" / "baselines_2025_2026" / "SPURS")
    if spurs_root not in sys.path:
        sys.path.insert(0, spurs_root)

    from Bio.Data.IUPACData import protein_letters_1to3
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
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

    def write_clean_1toL_pdb(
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

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    _orig_load = torch.load
    dev_s = str(device)
    try:
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        try:
            model, cfg = get_SPURS_from_hub(device=dev_s)
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            model, cfg = get_SPURS_from_hub(device=dev_s)
    finally:
        torch.load = _orig_load
    model.eval()

    # Empirically verify sign convention on TP53 (N=42) & derive exact token mapping `s_map`, `tok_map`
    clean_cache_dir = base_dir / "pdb" / "clean_all_1toL"
    clean_cache_dir.mkdir(parents=True, exist_ok=True)
    df_tp53 = _read_proc_table(base_dir / "data" / "processed", "tp53")
    tp_pdb = str(df_tp53["pdb_path"].iloc[0])
    tp_ch = str(df_tp53["chain"].iloc[0])
    tp_clean = clean_cache_dir / f"{Path(tp_pdb).stem}_{tp_ch}.pdb"
    if not tp_clean.exists():
        write_clean_1toL_pdb(tp_pdb, tp_ch, tp_clean)
    tp_obj = parse_pdb(str(tp_clean), tp_clean.stem, "A", cfg, device=dev_s)
    tp_mat = model(tp_obj, return_logist=True).squeeze().detach().cpu().numpy()
    tp_raw = np.array(
        [float(tp_mat[int(r.pos_idx), AA_TO_IDX[r.mt_aa]] - tp_mat[int(r.pos_idx), AA_TO_IDX[r.wt_aa]]) for r in df_tp53.itertuples(index=False)]
    )
    sgn = 1.0 if pearsonr(df_tp53["ddG"].values, tp_raw)[0] > 0 else -1.0

    # Derive exact `s_map` & `tok_map` and run unit test against 20 disk-written PDBs on first S669 site
    r_test = uniq_sites["s669"].iloc[0]
    pos_test = int(r_test["pos_idx"])
    with tempfile.TemporaryDirectory(prefix="spurs_verify_") as tmpd:
        tmp = Path(tmpd)
        wt_p = tmp / "wt.pdb"
        write_clean_1toL_pdb(str(r_test["pdb_path"]), str(r_test["chain"]), wt_p)
        base_test = parse_pdb(str(wt_p), "wt", "A", cfg, device=dev_s)
        M_disk = np.zeros((20, 20), dtype=np.float64)
        s_map, tok_map = [], []
        for ia, aa in enumerate(AA_ALPHABET):
            cp = tmp / f"c_{ia}.pdb"
            write_clean_1toL_pdb(str(r_test["pdb_path"]), str(r_test["chain"]), cp, override_res=(pos_test, aa))
            p_obj = parse_pdb(str(cp), f"c_{ia}", "A", cfg, device=dev_s)
            s_map.append(int(p_obj["S"][0, pos_test].item()))
            tok_map.append(int(p_obj["tokens"][0, pos_test + 1].item()))
            m_row = model(p_obj, return_logist=True).squeeze().detach().cpu().numpy()[pos_test]
            M_disk[ia, :] = sgn * (m_row - m_row[ia])

    s_map_t = torch.tensor(s_map, device=device, dtype=base_test["S"].dtype)
    tok_map_t = torch.tensor(tok_map, device=device, dtype=base_test["tokens"].dtype)

    def _spurs_site_20x20(p_obj: Dict[str, Any], pos: int) -> np.ndarray:
        L_seq = p_obj["S"].size(1)
        chunk_sz = 10 if L_seq > 550 else 20
        focal_reps = []
        for st in range(0, 20, chunk_sz):
            en = min(st + chunk_sz, 20)
            B = en - st
            sub_b = {
                "X": p_obj["X"].expand(B, -1, -1, -1),
                "S": p_obj["S"].repeat(B, 1),
                "mask": p_obj["mask"].expand(B, -1),
                "chain_M": p_obj["chain_M"].expand(B, -1),
                "chain_M_chain_M_pos": p_obj["chain_M_chain_M_pos"].expand(B, -1),
                "residue_idx": p_obj["residue_idx"].expand(B, -1),
                "chain_encoding_all": p_obj["chain_encoding_all"].expand(B, -1),
                "randn_1": p_obj["randn_1"].expand(B, -1),
                "tokens": p_obj["tokens"].repeat(B, 1),
            }
            sub_b["S"][:, pos] = s_map_t[st:en]
            sub_b["tokens"][:, pos + 1] = tok_map_t[st:en]

            feats = model.forward_encoder(sub_b)[:, :, : model.input_dim]
            enc_out = {"feats": F.pad(feats, (0, 0, 1, 1))}
            dec_out = model.decoder(tokens=sub_b["tokens"], encoder_out=enc_out)
            rep = dec_out["representations"][-1]
            if model.cfg.mlp.flat_dim > 0:
                rep = F.gelu(model.dp(model.flat_layers(rep)))
            rep = torch.cat([rep, enc_out["feats"]], dim=-1)
            focal_reps.append(rep[:, pos + 1, :])
        focal_all = torch.cat(focal_reps, dim=0)  # [20, D]
        pre_out = model.mlp({"muted_id_representation": focal_all}).squeeze()[:, :20]
        M20 = (sgn * (pre_out - torch.diag(pre_out).unsqueeze(1))).detach().cpu().numpy().astype(np.float64)
        np.fill_diagonal(M20, 0.0)
        return M20

    M_batched_test = _spurs_site_20x20(base_test, pos_test)
    unit_test_diff = float(np.max(np.abs(M_disk - M_batched_test)))
    assert unit_test_diff < 1e-4, f"SPURS batched unit test failed: {unit_test_diff}"

    pdb_obj_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    out_mats: Dict[str, np.ndarray] = {}
    for bkey, df_u in uniq_sites.items():
        mats = np.zeros((len(df_u), 20, 20), dtype=np.float64)
        for u_idx, r in enumerate(df_u.itertuples(index=False)):
            ck = (str(r.pdb_path), str(r.chain))
            if ck not in pdb_obj_cache:
                stem = f"{Path(str(r.pdb_path)).stem}_{r.chain}"
                clean_p = clean_cache_dir / f"{stem}.pdb"
                if not (clean_p.exists() and clean_p.stat().st_size > 500):
                    write_clean_1toL_pdb(str(r.pdb_path), str(r.chain), clean_p)
                pdb_obj_cache[ck] = parse_pdb(str(clean_p), clean_p.stem, "A", cfg, device=dev_s)
            mats[u_idx] = _spurs_site_20x20(pdb_obj_cache[ck], int(r.pos_idx))
        out_mats[bkey] = mats

    # Cross-check WT->MT and MT->WT seqswap against locked S669 CSV
    s669_26 = pd.read_csv(base_dir / "results" / "preds_2025_2026_s669.csv")
    s669_proc = _read_proc_table(base_dir / "data" / "processed", "s669")
    s669_proc["site_key"] = (
        s669_proc["pdb_path"].astype(str) + "|" + s669_proc["chain"].astype(str) + "|" + s669_proc["pos_idx"].astype(int).astype(str)
    )
    sk_map = {k: i for i, k in enumerate(uniq_sites["s669"]["site_key"])}
    d_diffs, i_diffs = [], []
    for row_i, r in s669_proc.iterrows():
        if r["site_key"] in sk_map:
            ui = sk_map[r["site_key"]]
            wi, mi = AA_TO_IDX[r["wt_aa"]], AA_TO_IDX[r["mt_aa"]]
            d_diffs.append(abs(out_mats["s669"][ui, wi, mi] - float(s669_26.loc[row_i, "spurs_dir"])))
            i_diffs.append(abs(out_mats["s669"][ui, mi, wi] - float(s669_26.loc[row_i, "spurs_inv_seqswap"])))
    max_d_diff = float(max(d_diffs))
    max_i_diff = float(max(i_diffs))
    if not (max_d_diff < 1e-3 and max_i_diff < 1e-3):
        msg_sp = f"[Part 1][WARN] SPURS locked-CSV check delta: max_dir={max_d_diff}, max_inv={max_i_diff}"
        if strict_manuscript_parity:
            raise AssertionError(msg_sp)
        print(msg_sp, flush=True)

    del model, pdb_obj_cache
    torch.cuda.empty_cache()
    return out_mats, {
        "batched_vs_20pdb_disk_unit_test_max_abs_diff": unit_test_diff,
        "s669_wt_to_mt_max_abs_diff_vs_locked_csv": max_d_diff,
        "s669_mt_to_wt_seqswap_max_abs_diff_vs_locked_csv": max_i_diff,
    }


def extract_janusddg_direct_matrices(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    pair_sets: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    import torch

    with torch.no_grad():
        return _extract_janusddg_direct_matrices_impl(
            base_dir, uniq_sites, pair_sets, device, strict_manuscript_parity=strict_manuscript_parity
        )


def _extract_janusddg_direct_matrices_impl(
    base_dir: Path,
    uniq_sites: Dict[str, pd.DataFrame],
    pair_sets: Dict[str, pd.DataFrame],
    device: Any,
    strict_manuscript_parity: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Extract direct-query transition matrices `M[u, a, b] = pred_JanusDDG(seq_with_a -> seq_with_b)`
    across all observed states `Omega_u` at every multi-mutant site `u` (and full 20x20 on S669).
    """
    import __main__
    import esm
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    janus_src = str(base_dir / "data" / "baselines_2025_2026" / "JanusDDG" / "src")
    if janus_src not in sys.path:
        sys.path.insert(0, janus_src)
    from model import (
        Cross_Attention_DDG,
        SinusoidalPositionalEncoding,
        TransformerRegression,
        apply_masked_pooling,
    )

    for cls_obj in (Cross_Attention_DDG, SinusoidalPositionalEncoding, TransformerRegression, apply_masked_pooling):
        setattr(__main__, cls_obj.__name__, cls_obj)

    _orig_load = torch.load
    esm_ckpt = Path(os.environ.get("ESM2_650M_CKPT", Path(torch.hub.get_dir()) / "checkpoints" / "esm2_t33_650M_UR50D.pt"))
    try:
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        if esm_ckpt.exists():
            esm_m, alpha = esm.pretrained.load_model_and_alphabet_local(str(esm_ckpt))
        else:
            esm_m, alpha = esm.pretrained.esm2_t33_650M_UR50D()
        esm_m = esm_m.to(device).eval()
        bc = alpha.get_batch_converter()
        janus_m = _orig_load(
            base_dir / "data" / "baselines_2025_2026" / "JanusDDG" / "models" / "JanusDDG_fine_tuned.pth",
            map_location=device,
            weights_only=False,
        ).eval()
    finally:
        torch.load = _orig_load

    # Map each benchmark's site_uidx to the set of active amino-acid state indices needed
    bench_to_base_pairs = {
        "s669": pair_sets["s669_all_same_site"],
        "fireprot_hf": pair_sets["fireprot_hf_all_same_site"],
        "megascale_test": pair_sets["megascale_test_all_same_site"],
    }

    out_mats: Dict[str, np.ndarray] = {}
    for bkey, df_u in uniq_sites.items():
        df_p = bench_to_base_pairs[bkey]
        U = len(df_u)
        mats = np.full((U, 20, 20), np.nan, dtype=np.float64)

        # Build active states per site (full 20 states on S669; observed Omega_u = {WT} U {MTs} on FireProt-HF & Mega-Scale)
        site_states: List[List[int]] = [[] for _ in range(U)]
        if bkey == "s669":
            site_states = [list(range(20)) for _ in range(U)]
        else:
            for u_i, grp in df_p.groupby("site_uidx"):
                st_set = {int(grp["wt_idx"].iloc[0])} | set(int(x) for x in grp["a_idx"].unique()) | set(int(x) for x in grp["b_idx"].unique())
                site_states[int(u_i)] = sorted(st_set)

        # Process protein-by-protein so ESM-2 embeddings are cached in RAM only for one protein at a time!
        for _, p_grp in df_u.groupby("prot_id", sort=False):
            u_indices = p_grp.index.tolist()
            wt_seq = str(p_grp["seq"].iloc[0])
            L_s = len(wt_seq)

            needed_seqs = set()
            for u_i in u_indices:
                pos = int(df_u.loc[u_i, "pos_idx"])
                for aa_i in site_states[u_i]:
                    aa = AA_ALPHABET[aa_i]
                    needed_seqs.add(wt_seq[:pos] + aa + wt_seq[pos + 1 :])

            seq_list = sorted(needed_seqs)
            local_emb: Dict[str, torch.Tensor] = {}
            bs_esm = 128 if L_s <= 90 else (32 if L_s <= 380 else 8)
            for st in range(0, len(seq_list), bs_esm):
                sub_s = seq_list[st : st + bs_esm]
                _, _, toks = bc([(f"s_{k}", sq) for k, sq in enumerate(sub_s)])
                toks = toks.to(device)
                reps = esm_m(toks, repr_layers=[33])["representations"][33]
                for k, sq in enumerate(sub_s):
                    local_emb[sq] = reps[k, 1 : 1 + L_s].detach().to(torch.float16)

            # Batch JanusDDG cross-attention queries across all ordered pairs `(s_a, s_b)` at each site of this protein
            pair_meta: List[Tuple[int, int, int, str, str]] = []
            for u_i in u_indices:
                pos = int(df_u.loc[u_i, "pos_idx"])
                st_u = site_states[u_i]
                for ia in st_u:
                    mats[u_i, ia, ia] = 0.0
                    sq_a = wt_seq[:pos] + AA_ALPHABET[ia] + wt_seq[pos + 1 :]
                    for ib in st_u:
                        if ia != ib:
                            sq_b = wt_seq[:pos] + AA_ALPHABET[ib] + wt_seq[pos + 1 :]
                            pair_meta.append((u_i, ia, ib, sq_a, sq_b))

            bs_j = 256 if L_s <= 120 else (64 if L_s <= 400 else 16)
            for st in range(0, len(pair_meta), bs_j):
                sub_pm = pair_meta[st : st + bs_j]
                xa = torch.stack([local_emb[x[3]].float() for x in sub_pm], dim=0).to(device)
                xb = torch.stack([local_emb[x[4]].float() for x in sub_pm], dim=0).to(device)
                lens = torch.full((len(sub_pm),), float(L_s), dtype=torch.float32, device=device)
                preds_j = -janus_m(xa, xb, lens).reshape(-1).detach().cpu().numpy().astype(np.float64)
                for k_i, (u_i, ia, ib, _, _) in enumerate(sub_pm):
                    mats[u_i, ia, ib] = float(preds_j[k_i])

            del local_emb
        out_mats[bkey] = mats

    # Cross-check WT->MT and MT->WT against locked S669 CSV
    s669_26 = pd.read_csv(base_dir / "results" / "preds_2025_2026_s669.csv")
    s669_proc = _read_proc_table(base_dir / "data" / "processed", "s669")
    s669_proc["site_key"] = (
        s669_proc["pdb_path"].astype(str) + "|" + s669_proc["chain"].astype(str) + "|" + s669_proc["pos_idx"].astype(int).astype(str)
    )
    sk_map = {k: i for i, k in enumerate(uniq_sites["s669"]["site_key"])}
    jd_diffs, ji_diffs = [], []
    for row_i, r in s669_proc.iterrows():
        if r["site_key"] in sk_map:
            ui = sk_map[r["site_key"]]
            wi, mi = AA_TO_IDX[r["wt_aa"]], AA_TO_IDX[r["mt_aa"]]
            jd_diffs.append(abs(out_mats["s669"][ui, wi, mi] - float(s669_26.loc[row_i, "janusddg_dir"])))
            ji_diffs.append(abs(out_mats["s669"][ui, mi, wi] - float(s669_26.loc[row_i, "janusddg_inv"])))
    max_jd = float(max(jd_diffs))
    max_ji = float(max(ji_diffs))
    if not (max_jd < 1e-3 and max_ji < 1e-3):
        msg_ja = f"[Part 1][WARN] JanusDDG locked-CSV check delta: max_dir={max_jd}, max_inv={max_ji}"
        if strict_manuscript_parity:
            raise AssertionError(msg_ja)
        print(msg_ja, flush=True)

    del esm_m, janus_m
    torch.cuda.empty_cache()
    return out_mats, {
        "s669_wt_to_mt_max_abs_diff_vs_locked_csv": max_jd,
        "s669_mt_to_wt_max_abs_diff_vs_locked_csv": max_ji,
    }


# ==================== TRANSITIVITY METRICS & PROTEIN-CLUSTER BOOTSTRAP ====================


def evaluate_transitivity_pair_set(
    df_pairs: pd.DataFrame,
    mats_by_method: Dict[str, np.ndarray],
    fp32_thermostate_mat: np.ndarray,
    method_meta: List[Tuple[str, str, bool]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Evaluate all 6 methods on an ordered `A -> B` transitivity pair DataFrame with
    2,000-replicate wild-type protein-cluster bootstrap 95% confidence intervals (`seed=2027`).
    Uses direct index expansion for `N <= 20,000` and exact cluster-multiplicity sufficient
    statistics + `ExactWeightedRankQuantileEngine` (verified `< 1e-11` against brute force on
    10 random draws!) for `N > 20,000` (Mega-Scale Test, `N = 487,212`).
    """
    u_idx = df_pairs["site_uidx"].values.astype(np.int64)
    wt_idx = df_pairs["wt_idx"].values.astype(np.int64)
    a_idx = df_pairs["a_idx"].values.astype(np.int64)
    b_idx = df_pairs["b_idx"].values.astype(np.int64)
    y_exp = df_pairs["ddg_exp_A_to_B"].values.astype(np.float64)
    prot_ids = df_pairs["prot_id"].values

    N = len(df_pairs)
    n_sites = int(len(np.unique(u_idx)))
    uniq_c, c_inv = np.unique(prot_ids, return_inverse=True)
    K = len(uniq_c)
    c_idx = [np.where(c_inv == ci)[0] for ci in range(K)]
    c_sizes = [len(ix) for ix in c_idx]
    top_ci = int(np.argmax(c_sizes))

    # Canonical unordered-pair mask (`a_idx < b_idx`) eliminates 2x A->B / B->A directional duplication
    unord_mask = a_idx < b_idx
    assert int(unord_mask.sum()) * 2 == N, f"Expected symmetric ordered pair table, got {unord_mask.sum()} vs {N}"
    c_inv_unord = c_inv[unord_mask]
    y_unord = y_exp[unord_mask]
    y_rev_unord = -y_unord
    n_unord_per_c = np.bincount(c_inv_unord, minlength=K).astype(np.float64)
    sy_u_c = np.bincount(c_inv_unord, weights=y_unord, minlength=K)
    sy2_u_c = np.bincount(c_inv_unord, weights=y_unord * y_unord, minlength=K)

    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, K, size=K) for _ in range(n_boot)]
    W_mat = np.vstack([np.bincount(p, minlength=K) for p in picks]).astype(np.int64)  # [B, K]
    W_f = W_mat.astype(np.float64)
    use_fast_exact = N > 20000

    if use_fast_exact:
        n_per_c = np.bincount(c_inv, minlength=K).astype(np.float64)
        sy_c = np.bincount(c_inv, weights=y_exp, minlength=K)
        sy2_c = np.bincount(c_inv, weights=y_exp * y_exp, minlength=K)
        eng_y = ExactWeightedRankQuantileEngine(y_exp, c_inv, K)
    else:
        boot_idx_list = [np.concatenate([c_idx[j] for j in p]) for p in picks]

    # Extract per-pair vectors for every method
    vecs: Dict[str, Dict[str, np.ndarray]] = {}
    for mkey, _, _ in method_meta:
        M = mats_by_method[mkey]
        p_ab = M[u_idx, a_idx, b_idx].astype(np.float64)
        p_ba = M[u_idx, b_idx, a_idx].astype(np.float64)
        p_wa = M[u_idx, wt_idx, a_idx].astype(np.float64)
        p_wb = M[u_idx, wt_idx, b_idx].astype(np.float64)
        p_bw = M[u_idx, b_idx, wt_idx].astype(np.float64)
        assert np.all(np.isfinite(p_ab)) and np.all(np.isfinite(p_wa)) and np.all(np.isfinite(p_wb)), f"NaN in {mkey}"
        p_imp = p_wb - p_wa
        eps_pair = np.abs(p_ab + p_ba)
        eps_trans = np.abs(p_wa + p_ab - p_wb)
        eps_cyc3 = np.abs(p_wa + p_ab + p_bw)
        vecs[mkey] = {
            "p_ab": p_ab,
            "p_ba": p_ba,
            "p_wa": p_wa,
            "p_wb": p_wb,
            "p_imp": p_imp,
            "eps_pair": eps_pair,
            "eps_trans": eps_trans,
            "eps_cyc3": eps_cyc3,
        }

    # Also compute FP32 numerical cycle residual on ThermoState
    ts32_ab = fp32_thermostate_mat[u_idx, a_idx, b_idx]
    ts32_ba = fp32_thermostate_mat[u_idx, b_idx, a_idx]
    ts32_wa = fp32_thermostate_mat[u_idx, wt_idx, a_idx]
    ts32_wb = fp32_thermostate_mat[u_idx, wt_idx, b_idx]
    ts32_eps_pair = np.abs(ts32_ab + ts32_ba)
    ts32_eps_trans = np.abs(ts32_wa + ts32_ab - ts32_wb)

    boot_draws_by_method: Dict[str, Dict[str, np.ndarray]] = {}
    methods_out: Dict[str, Any] = {}

    for mkey, mlabel, has_protherm_overlap in method_meta:
        v = vecs[mkey]
        p_ab = v["p_ab"]
        p_imp = v["p_imp"]
        eps_pair = v["eps_pair"]
        eps_trans = v["eps_trans"]
        eps_cyc3 = v["eps_cyc3"]

        r_pt = float(pearsonr(y_exp, p_ab)[0])
        rho_pt = float(spearmanr(y_exp, p_ab)[0])
        rmse_pt = float(np.sqrt(np.mean((y_exp - p_ab) ** 2)))
        mae_pt = float(np.mean(np.abs(y_exp - p_ab)))

        ep_mean_pt = float(np.mean(eps_pair))
        ep_p95_pt = float(np.percentile(eps_pair, 95.0))
        ep_max_pt = float(np.max(eps_pair))

        et_mean_pt = float(np.mean(eps_trans))
        et_p95_pt = float(np.percentile(eps_trans, 95.0))
        et_max_pt = float(np.max(eps_trans))

        ec_mean_pt = float(np.mean(eps_cyc3))
        ec_p95_pt = float(np.percentile(eps_cyc3, 95.0))
        ec_max_pt = float(np.max(eps_cyc3))

        if use_fast_exact:
            sp_c = np.bincount(c_inv, weights=p_ab, minlength=K)
            sp2_c = np.bincount(c_inv, weights=p_ab * p_ab, minlength=K)
            syp_c = np.bincount(c_inv, weights=y_exp * p_ab, minlength=K)
            sse_c = np.bincount(c_inv, weights=(y_exp - p_ab) ** 2, minlength=K)
            sae_c = np.bincount(c_inv, weights=np.abs(y_exp - p_ab), minlength=K)
            sep_c = np.bincount(c_inv, weights=eps_pair, minlength=K)
            set_c = np.bincount(c_inv, weights=eps_trans, minlength=K)

            N_b = W_f @ n_per_c
            sy_b = W_f @ sy_c
            sy2_b = W_f @ sy2_c
            sp_b = W_f @ sp_c
            sp2_b = W_f @ sp2_c
            syp_b = W_f @ syp_c

            cov_b = syp_b - (sy_b * sp_b) / N_b
            vy_b = np.maximum(sy2_b - (sy_b * sy_b) / N_b, 1e-16)
            vp_b = np.maximum(sp2_b - (sp_b * sp_b) / N_b, 1e-16)
            r_arr = np.where(vp_b > 1e-15, cov_b / np.sqrt(vy_b * vp_b), 0.0)
            rmse_arr = np.sqrt((W_f @ sse_c) / N_b)
            mae_arr = (W_f @ sae_c) / N_b
            ep_mean_arr = (W_f @ sep_c) / N_b
            et_mean_arr = (W_f @ set_c) / N_b

            eng_p = ExactWeightedRankQuantileEngine(p_ab, c_inv, K)
            eng_et = ExactWeightedRankQuantileEngine(eps_trans, c_inv, K)
            eng_ep = ExactWeightedRankQuantileEngine(eps_pair, c_inv, K)

            rho_arr = np.empty(n_boot, dtype=np.float64)
            et_p95_arr = np.empty(n_boot, dtype=np.float64)
            ep_p95_arr = np.empty(n_boot, dtype=np.float64)
            for b_i in range(n_boot):
                wb = W_mat[b_i]
                elem_w = wb[c_inv]
                rho_arr[b_i] = exact_weighted_spearman(eng_y, eng_p, elem_w, wb)
                et_p95_arr[b_i] = 0.0 if et_max_pt == 0.0 else eng_et.percentile_linear_for_weights(wb, 95.0)
                ep_p95_arr[b_i] = 0.0 if ep_max_pt == 0.0 else eng_ep.percentile_linear_for_weights(wb, 95.0)

            # Verify fast exact engine against brute-force index concatenation on first 5 draws
            for chk_i in range(min(5, n_boot)):
                idx_chk = np.concatenate([c_idx[j] for j in picks[chk_i]])
                r_bf = float(np.corrcoef(y_exp[idx_chk], p_ab[idx_chk])[0, 1])
                rho_bf = float(spearmanr(y_exp[idx_chk], p_ab[idx_chk])[0])
                rm_bf = float(np.sqrt(np.mean((y_exp[idx_chk] - p_ab[idx_chk]) ** 2)))
                et95_bf = float(np.percentile(eps_trans[idx_chk], 95.0))
                assert abs(r_arr[chk_i] - r_bf) < 1e-11, f"Fast r mismatch: {r_arr[chk_i]} vs {r_bf}"
                assert abs(rho_arr[chk_i] - rho_bf) < 1e-11, f"Fast rho mismatch: {rho_arr[chk_i]} vs {rho_bf}"
                assert abs(rmse_arr[chk_i] - rm_bf) < 1e-11, f"Fast rmse mismatch: {rmse_arr[chk_i]} vs {rm_bf}"
                assert abs(et_p95_arr[chk_i] - et95_bf) < 1e-11, f"Fast p95 mismatch: {et_p95_arr[chk_i]} vs {et95_bf}"
        else:
            r_l, rho_l, rm_l, mae_l, epm_l, ep95_l, etm_l, et95_l = [], [], [], [], [], [], [], []
            for idx in boot_idx_list:
                yb, pb = y_exp[idx], p_ab[idx]
                r_l.append(float(np.corrcoef(yb, pb)[0, 1]) if np.std(pb) > 1e-12 else 0.0)
                rho_l.append(float(spearmanr(yb, pb)[0]) if np.std(pb) > 1e-12 else 0.0)
                rm_l.append(float(np.sqrt(np.mean((yb - pb) ** 2))))
                mae_l.append(float(np.mean(np.abs(yb - pb))))
                epm_l.append(float(np.mean(eps_pair[idx])))
                ep95_l.append(float(np.percentile(eps_pair[idx], 95.0)))
                etm_l.append(float(np.mean(eps_trans[idx])))
                et95_l.append(float(np.percentile(eps_trans[idx], 95.0)))
            r_arr = np.asarray(r_l, dtype=np.float64)
            rho_arr = np.asarray(rho_l, dtype=np.float64)
            rmse_arr = np.asarray(rm_l, dtype=np.float64)
            mae_arr = np.asarray(mae_l, dtype=np.float64)
            ep_mean_arr = np.asarray(epm_l, dtype=np.float64)
            ep_p95_arr = np.asarray(ep95_l, dtype=np.float64)
            et_mean_arr = np.asarray(etm_l, dtype=np.float64)
            et_p95_arr = np.asarray(et95_l, dtype=np.float64)

        boot_draws_by_method[mkey] = {
            "r": r_arr,
            "rho": rho_arr,
            "rmse": rmse_arr,
            "mae": mae_arr,
            "ep_mean": ep_mean_arr,
            "et_mean": et_mean_arr,
        }

        # Single-orientation (`A < B` & `A > B`) direction-averaged accuracy on N_unordered physical pairs
        p_fwd_u = p_ab[unord_mask]
        p_rev_u = v["p_ba"][unord_mask]
        r_fwd_pt = float(pearsonr(y_unord, p_fwd_u)[0])
        r_rev_pt = float(pearsonr(y_rev_unord, p_rev_u)[0])
        r_orient_mean_pt = 0.5 * (r_fwd_pt + r_rev_pt)
        rho_orient_mean_pt = 0.5 * (float(spearmanr(y_unord, p_fwd_u)[0]) + float(spearmanr(y_rev_unord, p_rev_u)[0]))

        Nu_b = W_f @ n_unord_per_c
        syu_b = W_f @ sy_u_c
        sy2u_b = W_f @ sy2_u_c
        vyu_b = np.maximum(sy2u_b - (syu_b * syu_b) / Nu_b, 1e-16)

        spf_c = np.bincount(c_inv_unord, weights=p_fwd_u, minlength=K)
        sp2f_c = np.bincount(c_inv_unord, weights=p_fwd_u * p_fwd_u, minlength=K)
        sypf_c = np.bincount(c_inv_unord, weights=y_unord * p_fwd_u, minlength=K)
        spf_b, sp2f_b, sypf_b = W_f @ spf_c, W_f @ sp2f_c, W_f @ sypf_c
        vpf_b = np.maximum(sp2f_b - (spf_b * spf_b) / Nu_b, 1e-16)
        rf_arr = np.where(vpf_b > 1e-15, (sypf_b - (syu_b * spf_b) / Nu_b) / np.sqrt(vyu_b * vpf_b), 0.0)

        spr_c = np.bincount(c_inv_unord, weights=p_rev_u, minlength=K)
        sp2r_c = np.bincount(c_inv_unord, weights=p_rev_u * p_rev_u, minlength=K)
        sypr_c = np.bincount(c_inv_unord, weights=y_rev_unord * p_rev_u, minlength=K)
        spr_b, sp2r_b, sypr_b = W_f @ spr_c, W_f @ sp2r_c, W_f @ sypr_c
        vpr_b = np.maximum(sp2r_b - (spr_b * spr_b) / Nu_b, 1e-16)
        rr_arr = np.where(vpr_b > 1e-15, (sypr_b - ((-syu_b) * spr_b) / Nu_b) / np.sqrt(vyu_b * vpr_b), 0.0)

        r_orient_arr = 0.5 * (rf_arr + rr_arr)
        boot_draws_by_method[mkey]["r_orient_mean"] = r_orient_arr

        m_entry: Dict[str, Any] = {
            "method_label": mlabel,
            "protherm_s2450_training_overlap_warning": bool(has_protherm_overlap),
            "direct_A_to_B_accuracy": {
                "pcc": round(r_pt, 5),
                "pcc_ci95": [round(float(np.percentile(r_arr, 2.5)), 5), round(float(np.percentile(r_arr, 97.5)), 5)],
                "spearman": round(rho_pt, 5),
                "spearman_ci95": [round(float(np.percentile(rho_arr, 2.5)), 5), round(float(np.percentile(rho_arr, 97.5)), 5)],
                "rmse": round(rmse_pt, 5),
                "rmse_ci95": [round(float(np.percentile(rmse_arr, 2.5)), 5), round(float(np.percentile(rmse_arr, 97.5)), 5)],
                "mae": round(mae_pt, 5),
                "mae_ci95": [round(float(np.percentile(mae_arr, 2.5)), 5), round(float(np.percentile(mae_arr, 97.5)), 5)],
            },
            "single_orientation_unordered_accuracy": {
                "note": "Evaluates canonical orientation A < B and reverse A > B separately on N_unordered physical pairs (avoiding zero-centered pooling of opposite directions).",
                "r_A_lt_B": round(r_fwd_pt, 5),
                "r_A_gt_B": round(r_rev_pt, 5),
                "r_mean_orient": round(r_orient_mean_pt, 5),
                "r_mean_orient_ci95": [round(float(np.percentile(r_orient_arr, 2.5)), 5), round(float(np.percentile(r_orient_arr, 97.5)), 5)],
                "spearman_mean_orient": round(rho_orient_mean_pt, 5),
            },
            "pairwise_antisymmetry_error_kcal_mol": {
                "formula": "|pred_direct(A -> B) + pred_direct(B -> A)|",
                "mean": float(ep_mean_pt),
                "mean_ci95": [float(np.percentile(ep_mean_arr, 2.5)), float(np.percentile(ep_mean_arr, 97.5))],
                "p95": float(ep_p95_pt),
                "p95_ci95": [float(np.percentile(ep_p95_arr, 2.5)), float(np.percentile(ep_p95_arr, 97.5))],
                "max": float(ep_max_pt),
            },
            "empirical_3state_transitivity_violation_kcal_mol": {
                "formula": "|pred(WT -> A) + pred_direct(A -> B) - pred(WT -> B)|",
                "mean": float(et_mean_pt),
                "mean_ci95": [float(np.percentile(et_mean_arr, 2.5)), float(np.percentile(et_mean_arr, 97.5))],
                "p95": float(et_p95_pt),
                "p95_ci95": [float(np.percentile(et_p95_arr, 2.5)), float(np.percentile(et_p95_arr, 97.5))],
                "max": float(et_max_pt),
                "frac_gt_0p10_kcal": round(float(np.mean(eps_trans > 0.10)), 5),
                "frac_gt_0p25_kcal": round(float(np.mean(eps_trans > 0.25)), 5),
                "frac_gt_0p50_kcal": round(float(np.mean(eps_trans > 0.50)), 5),
                "frac_gt_1p00_kcal": round(float(np.mean(eps_trans > 1.00)), 5),
            },
            "closed_3cycle_loop_sum_kcal_mol": {
                "formula": "|pred(WT -> A) + pred_direct(A -> B) + pred_direct(B -> WT)|",
                "mean": float(ec_mean_pt),
                "p95": float(ec_p95_pt),
                "max": float(ec_max_pt),
            },
            "implied_wt_subtraction_reference": {
                "formula": "pred(WT -> B) - pred(WT -> A)",
                "pcc": round(float(pearsonr(y_exp, p_imp)[0]), 5),
                "spearman": round(float(spearmanr(y_exp, p_imp)[0]), 5),
                "rmse": round(float(np.sqrt(np.mean((y_exp - p_imp) ** 2))), 5),
                "mae": round(float(np.mean(np.abs(y_exp - p_imp))), 5),
                "direct_vs_implied_pcc": round(float(pearsonr(p_ab, p_imp)[0]), 6),
                "direct_vs_implied_mae_kcal_mol": float(np.mean(np.abs(p_ab - p_imp))),
            },
        }
        if mkey == "thermostate_hodge_5fold":
            m_entry["ieee_fp32_numerical_precision_audit"] = {
                "eps_pair_mean_fp32": float(np.mean(ts32_eps_pair)),
                "eps_pair_max_fp32": float(np.max(ts32_eps_pair)),
                "eps_trans_mean_fp32": float(np.mean(ts32_eps_trans)),
                "eps_trans_p95_fp32": float(np.percentile(ts32_eps_trans, 95.0)),
                "eps_trans_max_fp32": float(np.max(ts32_eps_trans)),
            }
        methods_out[mkey] = m_entry

    # Paired protein-cluster bootstrap differences: ThermoState (Hodge 5-Fold) minus Comparator
    ts_key = "thermostate_hodge_5fold"
    ts_b = boot_draws_by_method[ts_key]
    ts_v = vecs[ts_key]
    ts_m = methods_out[ts_key]
    paired_out: Dict[str, Any] = {}

    # Direction-collapsed per-unordered-pair (`A < B`, N_unordered) mean absolute error & transitivity violation
    ts_unord_err = 0.5 * (
        np.abs(y_unord - ts_v["p_ab"][unord_mask]) + np.abs(y_rev_unord - ts_v["p_ba"][unord_mask])
    )
    ts_unord_et = 0.5 * (
        ts_v["eps_trans"][unord_mask]
        + np.abs(ts_v["p_wb"][unord_mask] + ts_v["p_ba"][unord_mask] - ts_v["p_wa"][unord_mask])
    )

    comp_keys_order: List[str] = []
    p_err_gt_list, p_err_2s_list = [], []

    for mkey, mlabel, has_protherm_overlap in method_meta:
        if mkey == ts_key:
            continue
        comp_keys_order.append(mkey)
        cb = boot_draws_by_method[mkey]
        cv = vecs[mkey]
        cm = methods_out[mkey]

        dr_b = ts_b["r"] - cb["r"]
        dro_b = ts_b["r_orient_mean"] - cb["r_orient_mean"]
        drho_b = ts_b["rho"] - cb["rho"]
        drm_b = ts_b["rmse"] - cb["rmse"]
        dmae_b = ts_b["mae"] - cb["mae"]
        dep_b = ts_b["ep_mean"] - cb["ep_mean"]
        det_b = ts_b["et_mean"] - cb["et_mean"]

        dr_ci = [round(float(np.percentile(dr_b, 2.5)), 5), round(float(np.percentile(dr_b, 97.5)), 5)]
        dro_ci = [round(float(np.percentile(dro_b, 2.5)), 5), round(float(np.percentile(dro_b, 97.5)), 5)]
        drho_ci = [round(float(np.percentile(drho_b, 2.5)), 5), round(float(np.percentile(drho_b, 97.5)), 5)]
        drm_ci = [round(float(np.percentile(drm_b, 2.5)), 5), round(float(np.percentile(drm_b, 97.5)), 5)]
        dmae_ci = [round(float(np.percentile(dmae_b, 2.5)), 5), round(float(np.percentile(dmae_b, 97.5)), 5)]
        dep_ci = [float(np.percentile(dep_b, 2.5)), float(np.percentile(dep_b, 97.5))]
        det_ci = [float(np.percentile(det_b, 2.5)), float(np.percentile(det_b, 97.5))]

        comp_unord_err = 0.5 * (
            np.abs(y_unord - cv["p_ab"][unord_mask]) + np.abs(y_rev_unord - cv["p_ba"][unord_mask])
        )
        comp_unord_et = 0.5 * (
            cv["eps_trans"][unord_mask]
            + np.abs(cv["p_wb"][unord_mask] + cv["p_ba"][unord_mask] - cv["p_wa"][unord_mask])
        )
        wx_err_unord = safe_wilcoxon_on_diff(comp_unord_err - ts_unord_err)
        wx_et_unord = safe_wilcoxon_on_diff(comp_unord_et - ts_unord_et)
        p_err_gt_list.append(float(wx_err_unord["p_greater"]))
        p_err_2s_list.append(float(wx_err_unord["p_two_sided"]))

        paired_out[mkey] = {
            "comparator_label": mlabel,
            "protherm_s2450_training_overlap_warning": bool(has_protherm_overlap),
            "delta_r": round(ts_m["direct_A_to_B_accuracy"]["pcc"] - cm["direct_A_to_B_accuracy"]["pcc"], 5),
            "delta_r_ci95": dr_ci,
            "delta_r_ci95_excludes_zero": bool(dr_ci[0] > 0.0 or dr_ci[1] < 0.0),
            "delta_r_mean_orient": round(
                ts_m["single_orientation_unordered_accuracy"]["r_mean_orient"]
                - cm["single_orientation_unordered_accuracy"]["r_mean_orient"],
                5,
            ),
            "delta_r_mean_orient_ci95": dro_ci,
            "delta_r_mean_orient_ci95_excludes_zero": bool(dro_ci[0] > 0.0 or dro_ci[1] < 0.0),
            "delta_spearman": round(ts_m["direct_A_to_B_accuracy"]["spearman"] - cm["direct_A_to_B_accuracy"]["spearman"], 5),
            "delta_spearman_ci95": drho_ci,
            "delta_spearman_ci95_excludes_zero": bool(drho_ci[0] > 0.0 or drho_ci[1] < 0.0),
            "delta_rmse": round(ts_m["direct_A_to_B_accuracy"]["rmse"] - cm["direct_A_to_B_accuracy"]["rmse"], 5),
            "delta_rmse_ci95": drm_ci,
            "delta_rmse_ci95_excludes_zero": bool(drm_ci[0] > 0.0 or drm_ci[1] < 0.0),
            "delta_mae": round(ts_m["direct_A_to_B_accuracy"]["mae"] - cm["direct_A_to_B_accuracy"]["mae"], 5),
            "delta_mae_ci95": dmae_ci,
            "delta_mae_ci95_excludes_zero": bool(dmae_ci[0] > 0.0 or dmae_ci[1] < 0.0),
            "delta_eps_pair_mean": float(ts_m["pairwise_antisymmetry_error_kcal_mol"]["mean"] - cm["pairwise_antisymmetry_error_kcal_mol"]["mean"]),
            "delta_eps_pair_mean_ci95": dep_ci,
            "delta_eps_trans_mean": float(ts_m["empirical_3state_transitivity_violation_kcal_mol"]["mean"] - cm["empirical_3state_transitivity_violation_kcal_mol"]["mean"]),
            "delta_eps_trans_mean_ci95": det_ci,
            "paired_abs_error_wilcoxon_unordered": wx_err_unord,
            "paired_eps_trans_reduction_wilcoxon_unordered": wx_et_unord,
        }

    q_err_gt = benjamini_hochberg_fdr(p_err_gt_list)
    q_err_2s = benjamini_hochberg_fdr(p_err_2s_list)
    for j, mkey in enumerate(comp_keys_order):
        paired_out[mkey]["paired_abs_error_wilcoxon_unordered"]["q_bh_5comparators_greater"] = round(q_err_gt[j], 6)
        paired_out[mkey]["paired_abs_error_wilcoxon_unordered"]["q_bh_5comparators_two_sided"] = round(q_err_2s[j], 6)

    return {
        "n_ordered_pairs": int(N),
        "n_unordered_pairs": int(N // 2),
        "n_multi_mutant_sites": int(n_sites),
        "n_protein_clusters": int(K),
        "top_cluster_id": str(uniq_c[top_ci]),
        "top_cluster_ordered_pairs": int(c_sizes[top_ci]),
        "top_cluster_pair_fraction": round(float(c_sizes[top_ci] / max(N, 1)), 5),
        "methods": methods_out,
        "paired_thermostate_minus_comparator": paired_out,
    }


def run_part1_transitivity_benchmark(
    base_dir: Path,
    out_json: Path,
    gpu_id: int,
    n_boot: int = 2000,
    seed: int = 2027,
    extract_shard: str = "",
    shard_dir: Optional[Path] = None,
    ckpt_dir: Optional[Path] = None,
    strict_manuscript_parity: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run complete Part 1 (`R3-M2-S2`) transitivity benchmark on GPU and write verified JSON."""
    import torch

    t0 = time.time()
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"[Part 1 / R3-M2-S2] Using device={device} (shard={extract_shard or 'full'})", flush=True)

    df_fp_hf = pd.read_csv(base_dir / "results" / "fireprot_hf_metadata_and_baselines.csv")
    df_mega_test = pd.read_parquet(base_dir / "data" / "processed" / "mega_test.parquet")

    janus_audit = audit_janusddg_protocol_and_overlap(base_dir, df_fp_hf, df_mega_test)
    ov_fp_prots = set(janus_audit["protherm_s2450_s2648_overlap_audit"]["fireprot_hf_overlapping_prot_ids_set"])
    uniq_sites, pair_sets, dataset_audit = build_transitivity_pair_sets(base_dir, ov_fp_prots)

    if extract_shard:
        assert shard_dir is not None, "--shard_dir is required when --extract_shard is set"
        shard_dir.mkdir(parents=True, exist_ok=True)
        if extract_shard == "thermostate_tm":
            t_ts = time.time()
            ts_family_mats, ts_diag = extract_thermostate_family_matrices(base_dir, uniq_sites, device, ckpt_dir=ckpt_dir)
            print(f"[Shard thermostate_tm] ThermoState done in {time.time()-t_ts:.2f}s", flush=True)
            t_tm = time.time()
            tm_mats, tm_diag = extract_thermompnn_direct_matrices(base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity)
            print(f"[Shard thermostate_tm] ThermoMPNN done in {time.time()-t_tm:.2f}s", flush=True)
            save_d = {f"{mk}__{bk}": ts_family_mats[mk][bk] for mk in ts_family_mats for bk in ("s669", "fireprot_hf", "megascale_test")}
            for bk in ("s669", "fireprot_hf", "megascale_test"):
                save_d[f"thermompnn__{bk}"] = tm_mats[bk]
            np.savez(shard_dir / "shard_thermostate_tm.npz", **save_d)
            (shard_dir / "diag_thermostate_tm.json").write_text(json.dumps({"ts": ts_diag, "tm": tm_diag}))
            return None
        if extract_shard == "spurs":
            t_sp = time.time()
            sp_mats, sp_diag = extract_spurs_direct_matrices(base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity)
            print(f"[Shard spurs] SPURS done in {time.time()-t_sp:.2f}s", flush=True)
            np.savez(shard_dir / "shard_spurs.npz", **{f"spurs__{bk}": sp_mats[bk] for bk in ("s669", "fireprot_hf", "megascale_test")})
            (shard_dir / "diag_spurs.json").write_text(json.dumps(sp_diag))
            return None
        if extract_shard == "janusddg":
            t_ja = time.time()
            ja_mats, ja_diag = extract_janusddg_direct_matrices(base_dir, uniq_sites, pair_sets, device, strict_manuscript_parity=strict_manuscript_parity)
            print(f"[Shard janusddg] JanusDDG done in {time.time()-t_ja:.2f}s", flush=True)
            np.savez(shard_dir / "shard_janusddg.npz", **{f"janusddg__{bk}": ja_mats[bk] for bk in ("s669", "fireprot_hf", "megascale_test")})
            (shard_dir / "diag_janusddg.json").write_text(json.dumps(ja_diag))
            return None
        raise ValueError(f"Unknown extract_shard: {extract_shard}")

    print(
        f"[Part 1] Constructed multi-mutant loci: "
        f"S669={len(uniq_sites['s669'])} sites ({len(pair_sets['s669_all_same_site'])} all / {len(pair_sets['s669_strict_identical_T_pH'])} strict T,pH pairs), "
        f"FireProt-HF={len(uniq_sites['fireprot_hf'])} sites ({len(pair_sets['fireprot_hf_all_same_site'])} all / {len(pair_sets['fireprot_hf_strict_identical_assay'])} strict assay pairs), "
        f"Mega-Scale Test={len(uniq_sites['megascale_test'])} sites ({len(pair_sets['megascale_test_all_same_site'])} pairs)",
        flush=True,
    )

    if shard_dir is not None and (shard_dir / "shard_thermostate_tm.npz").exists():
        print(f"[Part 1] Loading pre-extracted 3-GPU shards from {shard_dir}", flush=True)
        z_ts_tm = np.load(shard_dir / "shard_thermostate_tm.npz")
        z_sp = np.load(shard_dir / "shard_spurs.npz")
        z_ja = np.load(shard_dir / "shard_janusddg.npz")
        ts_family_mats = {
            mk: {bk: z_ts_tm[f"{mk}__{bk}"] for bk in ("s669", "fireprot_hf", "megascale_test")}
            for mk in ("thermostate_hodge_5fold", "thermostate_hodge_5fold_fp32", "thermostate_unprojected_antisym_5fold", "direct_scalar_20_5fold")
        }
        tm_mats = {bk: z_ts_tm[f"thermompnn__{bk}"] for bk in ("s669", "fireprot_hf", "megascale_test")}
        sp_mats = {bk: z_sp[f"spurs__{bk}"] for bk in ("s669", "fireprot_hf", "megascale_test")}
        ja_mats = {bk: z_ja[f"janusddg__{bk}"] for bk in ("s669", "fireprot_hf", "megascale_test")}
        d_tt = json.loads((shard_dir / "diag_thermostate_tm.json").read_text())
        ts_diag, tm_diag = d_tt["ts"], d_tt["tm"]
        sp_diag = json.loads((shard_dir / "diag_spurs.json").read_text())
        ja_diag = json.loads((shard_dir / "diag_janusddg.json").read_text())
    else:
        t_ts = time.time()
        ts_family_mats, ts_diag = extract_thermostate_family_matrices(base_dir, uniq_sites, device, ckpt_dir=ckpt_dir)
        print(f"[Part 1] Extracted ThermoState (Hodge FP64/FP32, Unprojected Antisym, Direct Scalar 20) in {time.time()-t_ts:.2f}s", flush=True)

        t_tm = time.time()
        tm_mats, tm_diag = extract_thermompnn_direct_matrices(base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity)
        print(f"[Part 1] Extracted ThermoMPNN direct A->B matrices in {time.time()-t_tm:.2f}s", flush=True)

        t_sp = time.time()
        sp_mats, sp_diag = extract_spurs_direct_matrices(base_dir, uniq_sites, device, strict_manuscript_parity=strict_manuscript_parity)
        print(f"[Part 1] Extracted SPURS direct A->B matrices in {time.time()-t_sp:.2f}s", flush=True)

        t_ja = time.time()
        ja_mats, ja_diag = extract_janusddg_direct_matrices(base_dir, uniq_sites, pair_sets, device, strict_manuscript_parity=strict_manuscript_parity)
        print(f"[Part 1] Extracted JanusDDG direct A->B matrices in {time.time()-t_ja:.2f}s", flush=True)

    all_mats_by_bench: Dict[str, Dict[str, np.ndarray]] = {}
    for bkey in ("s669", "fireprot_hf", "megascale_test"):
        all_mats_by_bench[bkey] = {
            "thermostate_hodge_5fold": ts_family_mats["thermostate_hodge_5fold"][bkey],
            "thermostate_unprojected_antisym_5fold": ts_family_mats["thermostate_unprojected_antisym_5fold"][bkey],
            "direct_scalar_20_5fold": ts_family_mats["direct_scalar_20_5fold"][bkey],
            "janusddg": ja_mats[bkey],
            "spurs": sp_mats[bkey],
            "thermompnn": tm_mats[bkey],
        }

    eval_specs = [
        (
            "s669_all_same_site",
            "s669",
            "Blind S669 Multi-Mutant Loci (All Same-Site Ordered Pairs A -> B)",
            False,
        ),
        (
            "s669_strict_identical_T_pH",
            "s669",
            "Blind S669 Multi-Mutant Loci (Strict Identical Finite [T, pH] & Same-DOI Pairs A -> B)",
            False,
        ),
        (
            "s669_identical_pH_DOI_nonconflicting_T",
            "s669",
            "Blind S669 Multi-Mutant Loci (Identical [pH, DOI] & Non-Conflicting T Pairs A -> B)",
            False,
        ),
        (
            "fireprot_hf_all_same_site",
            "fireprot_hf",
            "Held-Out FireProt-HF Multi-Mutant Loci (All Consensus Same-Site Pairs A -> B)",
            True,
        ),
        (
            "fireprot_hf_strict_identical_assay",
            "fireprot_hf",
            "Held-Out FireProt-HF Multi-Mutant Loci (Strict Identical [DOI, pH, Method, Technique] Assay Pairs A -> B)",
            True,
        ),
        (
            "fireprot_hf_identical_pH_DOI",
            "fireprot_hf",
            "Held-Out FireProt-HF Multi-Mutant Loci (Identical [DOI, pH] Pairs A -> B)",
            True,
        ),
        (
            "fireprot_hf_protherm_s2648_disjoint",
            "fireprot_hf",
            "Held-Out FireProt-HF Multi-Mutant Loci (Strict ProTherm/S2648-Disjoint Scaffolds Only; Zero JanusDDG Scaffold Overlap)",
            False,
        ),
        (
            "megascale_test_all_same_site",
            "megascale_test",
            "Held-Out Mega-Scale Test Scaffolds (28 Scaffolds, 1,561 Multi-Mutant Sites, Uniform Proteolysis Assay)",
            False,
        ),
    ]

    results_by_set: Dict[str, Any] = {}
    for set_key, bkey, set_desc, flag_janus_overlap in eval_specs:
        t_ev = time.time()
        method_meta = [
            ("thermostate_hodge_5fold", "ThermoState (5-Fold, Hodge Projected)", False),
            ("thermostate_unprojected_antisym_5fold", "Unprojected Pairwise Antisymmetric ThermoState (5-Fold)", False),
            ("direct_scalar_20_5fold", "Direct 20-State Scalar Potential (5-Fold)", False),
            (
                "janusddg",
                "JanusDDG (ProTherm/S2450 Overlap*)" if flag_janus_overlap else "JanusDDG",
                flag_janus_overlap,
            ),
            ("spurs", "SPURS", False),
            ("thermompnn", "ThermoMPNN", False),
        ]
        res_set = evaluate_transitivity_pair_set(
            df_pairs=pair_sets[set_key],
            mats_by_method=all_mats_by_bench[bkey],
            fp32_thermostate_mat=ts_family_mats["thermostate_hodge_5fold_fp32"][bkey],
            method_meta=method_meta,
            n_boot=n_boot,
            seed=seed,
        )
        res_set["benchmark_family"] = bkey
        res_set["description"] = set_desc
        results_by_set[set_key] = res_set
        print(
            f"[Part 1] Evaluated {set_key} (N={res_set['n_ordered_pairs']}, sites={res_set['n_multi_mutant_sites']}, K={res_set['n_protein_clusters']}) in {time.time()-t_ev:.2f}s",
            flush=True,
        )

    payload = {
        "benchmark": "R3-M2-S2: Compatible Single-Site Mutant-to-Mutant Transitivity Benchmark (A -> B, A != WT, B != WT, A != B)",
        "protocol": {
            "sign_convention": "Folding free-energy ddG_fold = dG_fold(B) - dG_fold(A) in kcal/mol (+ = destabilizing, - = stabilizing)",
            "experimental_target": "ddG_exp(A -> B) = ddG_exp(WT -> B) - ddG_exp(WT -> A) across distinct experimental point mutations A != B at the same site on the same wild-type scaffold",
            "direct_query_protocol": (
                "Each predictor is queried directly for mutation A -> B on the wild-type backbone with sequence focal "
                "residue set to A (`seq_with_A -> seq_with_B` for JanusDDG; `WT_struct + seq_with_A -> B` for SPURS and "
                "ThermoMPNN; direct pairwise entry `M_{A,B}` for Unprojected Pairwise Antisymmetric ThermoState; and "
                "focal-masked conservative state difference `G_B - G_A` for Hodge-Projected ThermoState and Direct "
                "20-State Scalar Potential), rather than trivially subtracting `pred(WT -> B) - pred(WT -> A)`."
            ),
            "bootstrap_protocol": (
                f"Primary statistical inference uses {n_boot}-replicate wild-type protein-cluster bootstrap (`prot_id`, "
                f"seed={seed}, 2.5th/97.5th percentiles). Paired Wilcoxon signed-rank tests and BH-FDR q-values are "
                "computed after collapsing opposite directions {A, B} onto N_unordered physical pairs (eliminating 2x "
                "A->B / B->A directional pseudoreplication) as descriptive sensitivity checks."
            ),
            "megascale_split_note": (
                "ThermoState, Unprojected Pairwise Antisymmetric ThermoState, and Direct 20-State Scalar Potential "
                "strictly held out all 28 Mega-Scale test scaffolds (and excluded 27 S669/test-homologous scaffolds "
                "from their 243-scaffold development split); external Mega-Scale baselines (SPURS, ThermoMPNN) use "
                "their official released checkpoints trained on their published Mega-Scale splits."
            ),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "janusddg_protocol_and_overlap_audit": janus_audit,
        "dataset_construction_audit": dataset_audit,
        "extraction_verification_checks": {
            "thermostate_family": ts_diag,
            "thermompnn": tm_diag,
            "spurs": sp_diag,
            "janusddg": ja_diag,
        },
        "evaluation_sets": results_by_set,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[Part 1 / R3-M2-S2] Saved verified transitivity benchmark report -> {out_json} ({time.time()-t0:.2f}s)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R3-M2-S2 Transitivity Benchmark and R3-M3-S2 FireProt-HF Bootstrap CIs.")
    parser.add_argument("--mode", choices=["all", "part1", "part2"], default="all")
    parser.add_argument("--gpu", type=int, default=-1, help="GPU index (-1 selects least-loaded GPU automatically).")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--extract_shard", type=str, default="", help="Optional parallel shard: thermostate_tm | spurs | janusddg")
    parser.add_argument("--shard_dir", type=str, default="", help="Optional temporary directory for parallel multi-GPU shards.")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=str(BASE_DIR / "checkpoints"),
        help="Directory containing 5-fold ThermoState checkpoints (thermostate_fold0..4.pt or full_fold0..4.pt).",
    )
    parser.add_argument(
        "--out_transitivity",
        type=str,
        default=str(BASE_DIR / "results" / "r3_transitivity_benchmark.json"),
    )
    parser.add_argument(
        "--out_fireprot",
        type=str,
        default=str(BASE_DIR / "results" / "r3_fireprot_subsets_bootstrap.json"),
    )
    parser.add_argument(
        "--strict_manuscript_parity",
        action="store_true",
        help="Raise AssertionError if metrics/CIs differ from locked manuscript values.",
    )
    args = parser.parse_args()

    if args.mode in ("all", "part2") and not args.extract_shard:
        run_part2_fireprot_subsets_bootstrap(
            res_dir=BASE_DIR / "results",
            out_json=Path(args.out_fireprot),
            n_boot=args.n_boot,
            seed=args.seed,
            strict_manuscript_parity=args.strict_manuscript_parity,
        )

    if args.mode in ("all", "part1"):
        gpu_id = args.gpu if args.gpu >= 0 else pick_best_gpu(min_free_mib=12000)
        run_part1_transitivity_benchmark(
            base_dir=BASE_DIR,
            out_json=Path(args.out_transitivity),
            gpu_id=gpu_id,
            n_boot=args.n_boot,
            seed=args.seed,
            extract_shard=args.extract_shard,
            shard_dir=Path(args.shard_dir) if args.shard_dir else None,
            ckpt_dir=Path(args.ckpt_dir),
            strict_manuscript_parity=args.strict_manuscript_parity,
        )


if __name__ == "__main__":
    main()
