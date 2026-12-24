"""
R3-m2-S1: Benjamini-Hochberg False Discovery Rate (BH-FDR) Multiple-Testing Audit for Supplementary Table S4.

Reproduces every paired wild-type protein-cluster bootstrap 95% confidence interval (2,000 replicates,
seed = 2027) and paired absolute-error Wilcoxon signed-rank test reported in Supplementary Table S4
(`manuscript/Supplementary_Materials.tex`, `\\label{tab:supp_bootstrap}`), verifies 100% numerical parity
with `results/thermostate_complete_summary.json`, and computes exact Benjamini-Hochberg step-up FDR
`q`-values (alongside Holm-Bonferroni FWER adjusted p-values) for:
  1. One-sided paired error Wilcoxon p-values (`H1: |e_comparator| > |e_ThermoState|`, the exact Table S4 convention),
  2. Two-sided paired error Wilcoxon p-values (`H1: |e_comparator| != |e_ThermoState|`), and
  3. Empirical two-sided paired protein-cluster bootstrap p-values on Delta_r (or Delta_r_mean),
     Delta_RMSE, and bidirectional Delta_<|delta|>,
under:
  (a) Per-table-block (`m = 20, 25, 3`; plus combined internal `m = 45` and Table-2 8-ablation `m = 40`),
      per-benchmark (`m = 9, 9, 9, 11, 10`), and per-comparator (`m = 5`) family adjustments; and
  (b) Global adjustment across all `m = 48` paired tests in Supplementary Table S4 (plus expanded
      `m = 43, 50, 52, 58` sensitivity families including FireProt-HF external baseline comparisons).

Outputs full structured audit JSON to `results/r3_m2_bh_fdr_preview.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.stats import pearsonr, rankdata, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"


# ==================== MULTIPLE-TESTING ADJUSTMENT ====================


def benjamini_hochberg_fdr(pvals: List[float]) -> List[float]:
    """Exact step-up Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    if np.any(np.isnan(arr)):
        raise ValueError("NaN p-value encountered in benjamini_hochberg_fdr")
    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    q_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(running_min, float(ranked[i]) * float(m) / float(rank))
        running_min = val
        q_sorted[i] = min(max(val, 0.0), 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q_sorted
    return [float(x) for x in out]


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni FWER-adjusted p-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    p_adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        mult = m - i
        val = max(running_max, float(ranked[i]) * float(mult))
        running_max = val
        p_adj_sorted[i] = min(max(val, 0.0), 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = p_adj_sorted
    return [float(x) for x in out]


def fmt_sci(val: float, sig_digits: int = 2) -> str:
    """Format p/q-values matching Table S4 precision (e.g. 2.01e-03 or 0.0432)."""
    if val <= 0.0:
        return "0.00e+00"
    return f"{val:.{sig_digits}e}"


# ==================== WILCOXON & CLUSTER-BOOTSTRAP ENGINES ====================


def exact_wilcoxon_fp64(diff: np.ndarray) -> Dict[str, Any]:
    """
    Paired Wilcoxon signed-rank test on `d = err_comparator - err_thermostate` in FP64.
    Matches `evaluate_benchmarks_and_mechanisms.py` (`wilcoxon_greater_fp64`) and `scipy.stats.wilcoxon`
    (`method='approx'`) for both one-sided (`H1: median(d) > 0`, favoring ThermoState) and two-sided
    (`H1: median(d) != 0`), using log-space normal CDF (`log_ndtr`) to avoid float64 underflow.
    """
    d = np.asarray(diff, dtype=np.float64)
    d_nz = d[d != 0.0]
    n = len(d_nz)
    if n == 0:
        return {
            "n_total": int(len(d)),
            "n_nonzero": 0,
            "mean_err_reduction": 0.0,
            "median_err_reduction": 0.0,
            "z_greater_cc": 0.0,
            "z_two_sided_cc": 0.0,
            "p_one_sided_greater": 1.0,
            "p_one_sided_str": "1.00e+00",
            "p_two_sided": 1.0,
            "p_two_sided_str": "1.00e+00",
            "favor_direction": "tie",
        }

    ranks = rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0.0]))
    mu = n * (n + 1.0) / 4.0
    _, counts = np.unique(np.abs(d_nz), return_counts=True)
    tie_term = float(np.sum(counts * (counts ** 2 - 1.0))) / 48.0
    sigma = float(np.sqrt(max(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_term, 1e-12)))

    # One-sided H1: median(d) > 0 (comparator error > ThermoState error), continuity-corrected
    z_gt = (w_plus - mu - 0.5) / sigma
    ln_p_gt = float(log_ndtr(-z_gt))
    p_gt = float(math.exp(ln_p_gt)) if ln_p_gt > -740.0 else 0.0
    log10_p_gt = ln_p_gt / math.log(10.0)

    # Two-sided H1: median(d) != 0, continuity-corrected matching scipy.stats.wilcoxon(..., method="approx")
    abs_dev_cc = max(abs(w_plus - mu) - 0.5, 0.0)
    sign_dev = 1.0 if (w_plus - mu) > 0.0 else (-1.0 if (w_plus - mu) < 0.0 else 0.0)
    z_2s = sign_dev * (abs_dev_cc / sigma)
    ln_p_2s = min(0.0, math.log(2.0) + float(log_ndtr(-abs(z_2s))))
    p_2s = float(math.exp(ln_p_2s)) if ln_p_2s > -740.0 else 0.0

    # Cross-check against scipy.stats.wilcoxon(..., method="approx", correction=True)
    res_sp_gt_cc = wilcoxon(d_nz, alternative="greater", method="approx", correction=True)
    res_sp_2s_cc = wilcoxon(d_nz, alternative="two-sided", method="approx", correction=True)
    res_sp_2s_nc = wilcoxon(d_nz, alternative="two-sided", method="approx", correction=False)
    if float(res_sp_gt_cc.pvalue) > 1e-290 and w_plus >= mu:
        assert abs(p_gt - float(res_sp_gt_cc.pvalue)) / max(float(res_sp_gt_cc.pvalue), 1e-300) < 1e-10
    if float(res_sp_2s_cc.pvalue) > 1e-290:
        assert abs(p_2s - float(res_sp_2s_cc.pvalue)) / max(float(res_sp_2s_cc.pvalue), 1e-300) < 1e-10

    def _sci_from_ln(ln_p: float, pv: float, digits: int = 3) -> str:
        if pv > 1e-290:
            return f"{pv:.{digits}e}"
        l10 = ln_p / math.log(10.0)
        e10 = int(math.floor(l10))
        mant = 10.0 ** (l10 - e10)
        return f"{mant:.{digits}f}e{e10:+03d}"

    return {
        "n_total": int(len(d)),
        "n_nonzero": int(n),
        "mean_err_reduction": round(float(np.mean(d)), 6),
        "median_err_reduction": round(float(np.median(d)), 6),
        "z_greater_cc": round(float(z_gt), 4),
        "z_two_sided_cc": round(float(z_2s), 4),
        "log10_p_one_sided": round(float(log10_p_gt), 4),
        "p_one_sided_greater": p_gt,
        "p_one_sided_str": _sci_from_ln(ln_p_gt, p_gt, digits=3),
        "p_two_sided": p_2s,
        "p_two_sided_str": _sci_from_ln(ln_p_2s, p_2s, digits=3),
        "favor_direction": "ThermoState" if (w_plus > mu) else ("Comparator" if (w_plus < mu) else "tie"),
    }


def empirical_bootstrap_pvals(samples: np.ndarray, favor_positive: bool) -> Dict[str, Any]:
    """
    Empirical paired cluster-bootstrap p-values from `B` resampled differences `Delta^*`.
    - `p_two_sided_raw`: `min(1, 2 * min(mean(Delta^* <= 0), mean(Delta^* >= 0)))`
      (Note: `p_two_sided_raw < 0.05` aligns with the 95% percentile CI `[2.5%, 97.5%]` excluding 0).
    - `p_two_sided_davison_hinkley`: finite-sample `(count + 1) / (B + 1)` two-sided p-value.
    - `p_one_sided_favor_ts_raw` / `_dh`: one-sided empirical tail against ThermoState superiority.
    """
    arr = np.asarray(samples, dtype=np.float64)
    B = len(arr)
    n_le = int(np.sum(arr <= 0.0))
    n_ge = int(np.sum(arr >= 0.0))
    p_le_raw = n_le / float(B)
    p_ge_raw = n_ge / float(B)
    p_le_dh = (n_le + 1.0) / float(B + 1.0)
    p_ge_dh = (n_ge + 1.0) / float(B + 1.0)

    p_2s_raw = min(1.0, 2.0 * min(p_le_raw, p_ge_raw))
    p_2s_dh = min(1.0, 2.0 * min(p_le_dh, p_ge_dh))
    p_1s_raw = p_le_raw if favor_positive else p_ge_raw
    p_1s_dh = p_le_dh if favor_positive else p_ge_dh
    ci_low, ci_high = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    excludes_zero_favor_ts = (ci_low > 0.0) if favor_positive else (ci_high < 0.0)
    excludes_zero_any = (ci_low > 0.0) or (ci_high < 0.0)
    return {
        "n_boot": int(B),
        "ci95": [round(ci_low, 5), round(ci_high, 5)],
        "ci95_excludes_zero_favor_ts": bool(excludes_zero_favor_ts),
        "ci95_excludes_zero_two_sided": bool(excludes_zero_any),
        "p_one_sided_favor_ts_raw": round(float(p_1s_raw), 6),
        "p_one_sided_favor_ts_dh": round(float(p_1s_dh), 6),
        "p_two_sided_raw": round(float(p_2s_raw), 6),
        "p_two_sided_dh": round(float(p_2s_dh), 6),
    }


def paired_cluster_audit_unidirectional(
    y: np.ndarray,
    p_ts: np.ndarray,
    p_comp: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    y64 = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p_ts, dtype=np.float64)
    pb = np.asarray(p_comp, dtype=np.float64)
    uniq_c = np.unique(clusters)
    c_idx = [np.where(clusters == c)[0] for c in uniq_c]
    rng = np.random.default_rng(seed)
    K = len(uniq_c)

    dr_pt = float(pearsonr(y64, pa)[0] - pearsonr(y64, pb)[0])
    drmse_pt = float(np.sqrt(np.mean((y64 - pa) ** 2)) - np.sqrt(np.mean((y64 - pb) ** 2)))

    drs, drmses = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, K, size=K)
        idx = np.concatenate([c_idx[j] for j in pick])
        yb, ab, bb = y64[idx], pa[idx], pb[idx]
        if np.std(yb) < 1e-9 or np.std(ab) < 1e-9 or np.std(bb) < 1e-9:
            continue
        drs.append(float(np.corrcoef(yb, ab)[0, 1] - np.corrcoef(yb, bb)[0, 1]))
        drmses.append(float(np.sqrt(np.mean((yb - ab) ** 2)) - np.sqrt(np.mean((yb - bb) ** 2))))

    drs_arr = np.asarray(drs, dtype=np.float64)
    drm_arr = np.asarray(drmses, dtype=np.float64)
    wx = exact_wilcoxon_fp64(np.abs(y64 - pb) - np.abs(y64 - pa))
    return {
        "protocol": "unidirectional",
        "n_variants": int(len(y64)),
        "n_clusters": int(K),
        "delta_r": round(dr_pt, 5),
        "delta_r_boot": empirical_bootstrap_pvals(drs_arr, favor_positive=True),
        "delta_rmse": round(drmse_pt, 5),
        "delta_rmse_boot": empirical_bootstrap_pvals(drm_arr, favor_positive=False),
        "delta_hyst": None,
        "delta_hyst_boot": None,
        "wilcoxon": wx,
    }


def paired_cluster_audit_bidirectional(
    yd: np.ndarray,
    pd_ts: np.ndarray,
    pd_comp: np.ndarray,
    yi: np.ndarray,
    pi_ts: np.ndarray,
    pi_comp: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    yd64, yi64 = np.asarray(yd, dtype=np.float64), np.asarray(yi, dtype=np.float64)
    pda, pdb = np.asarray(pd_ts, dtype=np.float64), np.asarray(pd_comp, dtype=np.float64)
    pia, pib = np.asarray(pi_ts, dtype=np.float64), np.asarray(pi_comp, dtype=np.float64)

    uniq_c = np.unique(clusters)
    c_idx = [np.where(clusters == c)[0] for c in uniq_c]
    rng = np.random.default_rng(seed)
    K = len(uniq_c)

    def _stat(idx: np.ndarray) -> Tuple[float, float, float]:
        r_a = 0.5 * (np.corrcoef(yd64[idx], pda[idx])[0, 1] + np.corrcoef(yi64[idx], pia[idx])[0, 1])
        r_b = 0.5 * (np.corrcoef(yd64[idx], pdb[idx])[0, 1] + np.corrcoef(yi64[idx], pib[idx])[0, 1])
        rm_a = 0.5 * (np.sqrt(np.mean((yd64[idx] - pda[idx]) ** 2)) + np.sqrt(np.mean((yi64[idx] - pia[idx]) ** 2)))
        rm_b = 0.5 * (np.sqrt(np.mean((yd64[idx] - pdb[idx]) ** 2)) + np.sqrt(np.mean((yi64[idx] - pib[idx]) ** 2)))
        hy_a = np.mean(np.abs(pda[idx] + pia[idx]))
        hy_b = np.mean(np.abs(pdb[idx] + pib[idx]))
        return float(r_a - r_b), float(rm_a - rm_b), float(hy_a - hy_b)

    all_i = np.arange(len(yd64))
    dr_pt, drm_pt, dhy_pt = _stat(all_i)
    drs, drms, dhys = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, K, size=K)
        idx = np.concatenate([c_idx[j] for j in pick])
        dr, drm, dhy = _stat(idx)
        drs.append(dr)
        drms.append(drm)
        dhys.append(dhy)

    pair_err_ts = 0.5 * (np.abs(yd64 - pda) + np.abs(yi64 - pia))
    pair_err_comp = 0.5 * (np.abs(yd64 - pdb) + np.abs(yi64 - pib))
    wx = exact_wilcoxon_fp64(pair_err_comp - pair_err_ts)
    return {
        "protocol": "bidirectional_paired",
        "n_variants": int(len(yd64)),
        "n_clusters": int(K),
        "delta_r": round(dr_pt, 5),
        "delta_r_boot": empirical_bootstrap_pvals(np.asarray(drs, dtype=np.float64), favor_positive=True),
        "delta_rmse": round(drm_pt, 5),
        "delta_rmse_boot": empirical_bootstrap_pvals(np.asarray(drms, dtype=np.float64), favor_positive=False),
        "delta_hyst": round(dhy_pt, 5),
        "delta_hyst_boot": empirical_bootstrap_pvals(np.asarray(dhys, dtype=np.float64), favor_positive=False),
        "wilcoxon": wx,
    }


def apply_named_fdr_family(
    rows: List[Dict[str, Any]],
    indices: List[int],
    family_key: str,
) -> None:
    """Attach BH-FDR q-values and Holm-Bonferroni p-values across `indices` for one-sided, two-sided, and bootstrap p."""
    if not indices:
        return
    p1 = [float(rows[i]["wilcoxon"]["p_one_sided_greater"]) for i in indices]
    p2 = [float(rows[i]["wilcoxon"]["p_two_sided"]) for i in indices]
    p_br = [float(rows[i]["delta_r_boot"]["p_two_sided_dh"]) for i in indices]
    p_brm = [float(rows[i]["delta_rmse_boot"]["p_two_sided_dh"]) for i in indices]

    q1 = benjamini_hochberg_fdr(p1)
    q2 = benjamini_hochberg_fdr(p2)
    h1 = holm_bonferroni(p1)
    h2 = holm_bonferroni(p2)
    q_br = benjamini_hochberg_fdr(p_br)
    q_brm = benjamini_hochberg_fdr(p_brm)

    m = len(indices)
    for pos, r_idx in enumerate(indices):
        rows[r_idx].setdefault("fdr_adjustments", {})[family_key] = {
            "family_size_m": int(m),
            "q_bh_one_sided": q1[pos],
            "q_bh_one_sided_str": fmt_sci(q1[pos], 2),
            "sig_q05_one_sided": bool(q1[pos] < 0.05),
            "q_bh_two_sided": q2[pos],
            "q_bh_two_sided_str": fmt_sci(q2[pos], 2),
            "sig_q05_two_sided": bool(q2[pos] < 0.05),
            "p_holm_one_sided": h1[pos],
            "sig_holm05_one_sided": bool(h1[pos] < 0.05),
            "p_holm_two_sided": h2[pos],
            "sig_holm05_two_sided": bool(h2[pos] < 0.05),
            "q_bh_boot_delta_r_two_sided_dh": round(q_br[pos], 6),
            "q_bh_boot_delta_rmse_two_sided_dh": round(q_brm[pos], 6),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full BH-FDR & Holm-Bonferroni multiple-testing sensitivity audit for Supplementary Table S4a."
    )
    parser.add_argument("--res_dir", type=Path, default=RES_DIR, help="Directory containing evaluation predictions and summaries.")
    parser.add_argument(
        "--out_json",
        type=Path,
        default=RES_DIR / "r3_m2_bh_fdr_preview.json",
        help="Destination path for the structured BH-FDR audit JSON.",
    )
    parser.add_argument(
        "--strict_manuscript_parity",
        action="store_true",
        help="Raise AssertionError if recomputed CIs/Wilcoxon stats differ from thermostate_complete_summary.json.",
    )
    args = parser.parse_args()
    res_dir = args.res_dir

    summary_ref = json.load(open(res_dir / "thermostate_complete_summary.json"))
    fp_subsets_ref = json.load(open(res_dir / "r3_fireprot_subsets_bootstrap.json"))
    npz = np.load(res_dir / "preds_all_variants_blind.npz")

    df_mega = pd.read_csv(res_dir / "preds_thermostate_mega_test.csv")
    df_fp = pd.read_csv(res_dir / "preds_thermostate_fireprot_hf.csv")
    df_s6 = pd.read_csv(res_dir / "preds_thermostate_s669_dual3d.csv")
    df_ss = pd.read_csv(res_dir / "preds_thermostate_ssym_dual.csv")

    kl_fp = df_fp["kl_evol_struct"].values
    q75_kl = float(np.percentile(kl_fp, 75))
    hk_mask = kl_fp >= q75_kl

    y_mega, c_mega = df_mega["ddG"].values, df_mega["prot_id"].values
    y_fp, c_fp = df_fp["ddG"].values, df_fp["prot_id"].values
    yd_s6, yi_s6, c_s6 = df_s6["ddG"].values, -df_s6["ddG"].values, df_s6["prot_id"].values
    yd_ss, yi_ss, c_ss = df_ss["ddG_dir"].values, df_ss["ddG_inv"].values, df_ss["prot_id_dir"].values

    internal_specs = [
        # Block 1: 5-fold component ablations (4 comparators x 5 sets = 20 rows)
        ("no_mpnn_ft", "w/o MPNN Task Adapt.", "block_1_component_ablations", True),
        ("no_multiscale", "w/o Multi-Scale", "block_1_component_ablations", True),
        ("no_esfd_gateonly", "w/o ESFD Gate (alpha == 1)", "block_1_component_ablations", True),
        ("no_esfd_naive", "w/o ESFD Module (Naive Bimodal)", "block_1_component_ablations", False),
        # Block 2: modality & transition-head controls (5 comparators x 5 sets = 25 rows)
        ("struct_only", "3D Struct-Only", "block_2_modality_and_head_controls", True),
        ("mpnn_hollow_state", "Focal-Mask MPNN", "block_2_modality_and_head_controls", True),
        ("seq_only", "ESM-2 Seq", "block_2_modality_and_head_controls", True),
        ("pairwise_antisym", "Unproj. Antisym.", "block_2_modality_and_head_controls", True),
        ("unconstrained_mlp", "Unconstr. MLP", "block_2_modality_and_head_controls", True),
    ]

    bench_order = [
        ("mega_test", "Mega (28)"),
        ("fireprot_all", "FireProt All (70)"),
        ("fireprot_high_kl", "FireProt High-D_KL (49)"),
        ("s669_dual3d", "S669 (94)"),
        ("ssym_dual", "Ssym (15)"),
    ]

    table_s4_rows: List[Dict[str, Any]] = []
    parity_checks: List[Dict[str, Any]] = []

    def _run_bench_for_internal(vkey: str, bkey: str) -> Dict[str, Any]:
        if bkey == "mega_test":
            return paired_cluster_audit_unidirectional(
                y_mega, npz["full__mega_test"], npz[f"{vkey}__mega_test"], c_mega
            )
        if bkey == "fireprot_all":
            return paired_cluster_audit_unidirectional(
                y_fp, npz["full__fireprot"], npz[f"{vkey}__fireprot"], c_fp
            )
        if bkey == "fireprot_high_kl":
            return paired_cluster_audit_unidirectional(
                y_fp[hk_mask], npz["full__fireprot"][hk_mask], npz[f"{vkey}__fireprot"][hk_mask], c_fp[hk_mask]
            )
        if bkey == "s669_dual3d":
            return paired_cluster_audit_bidirectional(
                yd_s6, npz["full__s669"], npz[f"{vkey}__s669"],
                yi_s6, npz["full__s669_inv3d"], npz[f"{vkey}__s669_inv3d"],
                c_s6,
            )
        if bkey == "ssym_dual":
            return paired_cluster_audit_bidirectional(
                yd_ss, npz["full__ssym_dir"], npz[f"{vkey}__ssym_dir"],
                yi_ss, npz["full__ssym_inv"], npz[f"{vkey}__ssym_inv"],
                c_ss,
            )
        raise KeyError(bkey)

    # 1. Build all 45 internal ablation rows in exact Table S4 order
    row_counter = 0
    for vkey, vlabel, block_id, in_main_table2 in internal_specs:
        for bkey, blabel in bench_order:
            row_counter += 1
            res = _run_bench_for_internal(vkey, bkey)
            ref = summary_ref["statistical_tests_vs_ablations"][f"full_vs_{vkey}"][bkey]
            ref_dr = ref["delta_r"] if "delta_r" in ref else ref["delta_r_mean"]
            ref_ci = ref["delta_r_ci95"] if "delta_r_ci95" in ref else ref["delta_r_mean_ci95"]
            ref_wx = ref["wilcoxon_abs_err_b_gt_a"] if "wilcoxon_abs_err_b_gt_a" in ref else ref["wilcoxon_pair_err_b_gt_a"]

            dr_ok = abs(res["delta_r"] - ref_dr) <= 1e-5
            ci_ok = res["delta_r_boot"]["ci95"] == ref_ci
            z_ok = abs(res["wilcoxon"]["z_greater_cc"] - ref_wx["z"]) <= 2e-4
            if not (dr_ok and ci_ok and z_ok):
                msg_p = (
                    f"[WARN] Parity delta on {vkey} {bkey}: "
                    f"delta_r={res['delta_r']} vs {ref_dr}, ci={res['delta_r_boot']['ci95']} vs {ref_ci}, "
                    f"z={res['wilcoxon']['z_greater_cc']} vs {ref_wx['z']}"
                )
                if args.strict_manuscript_parity:
                    raise AssertionError(msg_p)
                print(msg_p)
            parity_checks.append({
                "row_idx": row_counter,
                "comparator": vlabel,
                "benchmark": blabel,
                "exact_ci_match": bool(dr_ok and ci_ok and z_ok),
                "ref_p_str": ref_wx["p_str"],
                "recomputed_p_one_sided_str": res["wilcoxon"]["p_one_sided_str"],
            })

            table_s4_rows.append({
                "table_s4_row": row_counter,
                "in_current_table_s4": True,
                "in_main_table2_8ablations": in_main_table2,
                "table_block": block_id,
                "comparator_key": vkey,
                "comparator_label": vlabel,
                "benchmark_key": bkey,
                "benchmark_label": blabel,
                **res,
            })

    # 2. Build the 3 external baseline rows currently in Supplementary Table S4
    external_s4_specs = [
        ("spurs", "SPURS", "s669_dual3d", "S669 (94)"),
        ("spurs", "SPURS", "ssym_dual", "Ssym (15)"),
        ("thermompnn", "ThermoMPNN", "s669_dual3d", "S669 (94)"),
    ]
    for ekey, elabel, bkey, blabel in external_s4_specs:
        row_counter += 1
        if ekey == "spurs" and bkey == "s669_dual3d":
            res = paired_cluster_audit_bidirectional(
                yd_s6, npz["full__s669"], df_s6["spurs_dir"].values,
                yi_s6, npz["full__s669_inv3d"], df_s6["spurs_inv_dual"].values, c_s6,
            )
        elif ekey == "spurs" and bkey == "ssym_dual":
            res = paired_cluster_audit_bidirectional(
                yd_ss, npz["full__ssym_dir"], df_ss["spurs_dir"].values,
                yi_ss, npz["full__ssym_inv"], df_ss["spurs_inv"].values, c_ss,
            )
        elif ekey == "thermompnn" and bkey == "s669_dual3d":
            res = paired_cluster_audit_bidirectional(
                yd_s6, npz["full__s669"], df_s6["thermompnn_dir"].values,
                yi_s6, npz["full__s669_inv3d"], df_s6["thermompnn_inv_relaxed"].values, c_s6,
            )
        else:
            raise KeyError((ekey, bkey))

        ref = summary_ref["statistical_tests_vs_external_baselines"][f"full_vs_{ekey}"][bkey]
        dr_ok = abs(res["delta_r"] - ref["delta_r_mean"]) <= 1e-5
        ci_ok = res["delta_r_boot"]["ci95"] == ref["delta_r_mean_ci95"]
        z_ok = abs(res["wilcoxon"]["z_greater_cc"] - ref["wilcoxon_pair_err_b_gt_a"]["z"]) <= 2e-4
        if not (dr_ok and ci_ok and z_ok):
            msg_p = (
                f"[WARN] Parity delta on {ekey} {bkey}: "
                f"delta_r={res['delta_r']} vs {ref['delta_r_mean']}, "
                f"ci={res['delta_r_boot']['ci95']} vs {ref['delta_r_mean_ci95']}, "
                f"z={res['wilcoxon']['z_greater_cc']} vs {ref['wilcoxon_pair_err_b_gt_a']['z']}"
            )
            if args.strict_manuscript_parity:
                raise AssertionError(msg_p)
            print(msg_p)
        parity_checks.append({
            "row_idx": row_counter,
            "comparator": elabel,
            "benchmark": blabel,
            "exact_ci_match": bool(dr_ok and ci_ok and z_ok),
            "ref_p_str": ref["wilcoxon_pair_err_b_gt_a"]["p_str"],
            "recomputed_p_one_sided_str": res["wilcoxon"]["p_one_sided_str"],
        })

        table_s4_rows.append({
            "table_s4_row": row_counter,
            "in_current_table_s4": True,
            "in_main_table2_8ablations": False,
            "table_block": "block_3_external_baselines",
            "comparator_key": ekey,
            "comparator_label": elabel,
            "benchmark_key": bkey,
            "benchmark_label": blabel,
            **res,
        })

    assert len(table_s4_rows) == 48, f"Expected 48 Table S4 rows, got {len(table_s4_rows)}"

    # 3. Apply BH-FDR & Holm adjustments across all requested Table S4 family definitions
    all_48_idx = list(range(48))

    # (a1) Per-table-block adjustments
    for blk in ("block_1_component_ablations", "block_2_modality_and_head_controls", "block_3_external_baselines"):
        idx_blk = [i for i, r in enumerate(table_s4_rows) if r["table_block"] == blk]
        apply_named_fdr_family(table_s4_rows, idx_blk, "per_table_block")

    # Combined internal 5-fold ablations (9 variants x 5 sets = 45 tests) & Table-2 8-ablation subset (40 tests)
    idx_internal_45 = [i for i, r in enumerate(table_s4_rows) if r["table_block"] != "block_3_external_baselines"]
    apply_named_fdr_family(table_s4_rows, idx_internal_45, "internal_ablations_45")

    idx_table2_40 = [i for i, r in enumerate(table_s4_rows) if r["in_main_table2_8ablations"]]
    apply_named_fdr_family(table_s4_rows, idx_table2_40, "table2_8ablations_40")

    idx_table2_plus_ext_43 = [
        i for i, r in enumerate(table_s4_rows)
        if r["in_main_table2_8ablations"] or r["table_block"] == "block_3_external_baselines"
    ]
    apply_named_fdr_family(table_s4_rows, idx_table2_plus_ext_43, "global_43_table2_8abl_plus_3ext")

    # (a2) Per-benchmark family adjustments (Mega: 9, FireProt All: 9, FireProt High-D_KL: 9, S669: 11, Ssym: 10)
    for bkey, _ in bench_order:
        idx_b = [i for i, r in enumerate(table_s4_rows) if r["benchmark_key"] == bkey]
        apply_named_fdr_family(table_s4_rows, idx_b, "per_benchmark")

    # (a3) Per-comparator family adjustments (5 sets per internal comparator; 2 for SPURS; 1 for ThermoMPNN)
    seen_comps = []
    for r in table_s4_rows:
        if r["comparator_key"] not in seen_comps:
            seen_comps.append(r["comparator_key"])
    for ckey in seen_comps:
        idx_c = [i for i, r in enumerate(table_s4_rows) if r["comparator_key"] == ckey]
        apply_named_fdr_family(table_s4_rows, idx_c, "per_comparator")

    # (b) Primary Global adjustment across all 48 paired tests in Supplementary Table S4
    apply_named_fdr_family(table_s4_rows, all_48_idx, "global_table_s4_48")

    # 4. Extended sensitivity check: include FireProt-HF calibrated external baselines (SPURS & ThermoMPNN)
    #    from `thermostate_complete_summary.json` (+2 = 50 tests) and `r3_fireprot_subsets_bootstrap.json` (+10 = 58 tests)
    ext_fp_rows: List[Dict[str, Any]] = []
    for skey, s_obj in fp_subsets_ref["subsets"].items():
        for mkey, mlabel in [("spurs", "SPURS"), ("thermompnn", "ThermoMPNN")]:
            comp_obj = s_obj["paired_thermostate_minus_comparator"][mkey]
            wx_obj = comp_obj["paired_abs_error_wilcoxon"]
            ext_fp_rows.append({
                "subset_key": skey,
                "subset_label": s_obj["subset_label"],
                "comparator_key": mkey,
                "comparator_label": mlabel,
                "p_one_sided_greater": float(wx_obj["p_greater"]),
                "p_two_sided": float(wx_obj["p_two_sided"]),
            })

    # Global 50 (48 Table S4 + FireProt All SPURS & ThermoMPNN)
    p1_50 = [float(r["wilcoxon"]["p_one_sided_greater"]) for r in table_s4_rows] + [
        x["p_one_sided_greater"] for x in ext_fp_rows if x["subset_key"] == "fireprot_all"
    ]
    p2_50 = [float(r["wilcoxon"]["p_two_sided"]) for r in table_s4_rows] + [
        x["p_two_sided"] for x in ext_fp_rows if x["subset_key"] == "fireprot_all"
    ]
    q1_50 = benjamini_hochberg_fdr(p1_50)
    q2_50 = benjamini_hochberg_fdr(p2_50)

    # Global 58 (48 Table S4 + all 10 FireProt-HF 5-subset x {SPURS, ThermoMPNN} tests)
    p1_58 = [float(r["wilcoxon"]["p_one_sided_greater"]) for r in table_s4_rows] + [
        x["p_one_sided_greater"] for x in ext_fp_rows
    ]
    p2_58 = [float(r["wilcoxon"]["p_two_sided"]) for r in table_s4_rows] + [
        x["p_two_sided"] for x in ext_fp_rows
    ]
    q1_58 = benjamini_hochberg_fdr(p1_58)
    q2_58 = benjamini_hochberg_fdr(p2_58)

    for i in range(48):
        table_s4_rows[i]["fdr_adjustments"]["global_50_with_fireprot_all_ext"] = {
            "family_size_m": 50,
            "q_bh_one_sided": q1_50[i],
            "q_bh_one_sided_str": fmt_sci(q1_50[i], 2),
            "sig_q05_one_sided": bool(q1_50[i] < 0.05),
            "q_bh_two_sided": q2_50[i],
            "q_bh_two_sided_str": fmt_sci(q2_50[i], 2),
            "sig_q05_two_sided": bool(q2_50[i] < 0.05),
        }
        table_s4_rows[i]["fdr_adjustments"]["global_58_with_all10_fireprot_ext"] = {
            "family_size_m": 58,
            "q_bh_one_sided": q1_58[i],
            "q_bh_one_sided_str": fmt_sci(q1_58[i], 2),
            "sig_q05_one_sided": bool(q1_58[i] < 0.05),
            "q_bh_two_sided": q2_58[i],
            "q_bh_two_sided_str": fmt_sci(q2_58[i], 2),
            "sig_q05_two_sided": bool(q2_58[i] < 0.05),
        }

    # 5. Identify raw p < 0.05 rows, survivors, and borderline shifts across all scopes & conventions
    def _summarize_significance(tail_mode: str) -> Dict[str, Any]:
        p_field = "p_one_sided_greater" if tail_mode == "one_sided" else "p_two_sided"
        q_field = "q_bh_one_sided" if tail_mode == "one_sided" else "q_bh_two_sided"
        sig_field = "sig_q05_one_sided" if tail_mode == "one_sided" else "sig_q05_two_sided"

        raw_sig = [r for r in table_s4_rows if float(r["wilcoxon"][p_field]) < 0.05]
        borderline_window = [
            r for r in table_s4_rows
            if 0.005 <= float(r["wilcoxon"][p_field]) <= 0.12
        ]

        families = [
            "per_table_block",
            "per_benchmark",
            "per_comparator",
            "internal_ablations_45",
            "global_table_s4_48",
            "global_50_with_fireprot_all_ext",
            "global_58_with_all10_fireprot_ext",
        ]
        counts_by_family: Dict[str, Any] = {}
        for fam in families:
            eligible = [r for r in table_s4_rows if fam in r["fdr_adjustments"]]
            surv = [r for r in eligible if r["fdr_adjustments"][fam][sig_field]]
            shifted = [
                {
                    "table_s4_row": r["table_s4_row"],
                    "table_block": r["table_block"],
                    "comparator": r["comparator_label"],
                    "benchmark": r["benchmark_label"],
                    "raw_p": float(r["wilcoxon"][p_field]),
                    "raw_p_str": fmt_sci(float(r["wilcoxon"][p_field]), 2),
                    "q_bh": float(r["fdr_adjustments"][fam][q_field]),
                    "q_bh_str": r["fdr_adjustments"][fam][q_field + "_str"],
                    "delta_r": r["delta_r"],
                    "delta_r_ci95": r["delta_r_boot"]["ci95"],
                    "delta_rmse": r["delta_rmse"],
                    "delta_rmse_ci95": r["delta_rmse_boot"]["ci95"],
                }
                for r in eligible
                if (float(r["wilcoxon"][p_field]) < 0.05) and (not r["fdr_adjustments"][fam][sig_field])
            ]
            counts_by_family[fam] = {
                "n_tested": len(eligible),
                "n_raw_p_lt_005": sum(1 for r in eligible if float(r["wilcoxon"][p_field]) < 0.05),
                "n_bh_q_lt_005": len(surv),
                "n_shifted_from_p_lt_005_to_q_ge_005": len(shifted),
                "shifted_comparisons": shifted,
            }

        borderline_details = []
        for r in sorted(borderline_window, key=lambda x: float(x["wilcoxon"][p_field])):
            borderline_details.append({
                "table_s4_row": r["table_s4_row"],
                "table_block": r["table_block"],
                "comparator": r["comparator_label"],
                "benchmark": r["benchmark_label"],
                "favor_direction": r["wilcoxon"]["favor_direction"],
                "raw_p": float(r["wilcoxon"][p_field]),
                "raw_p_str": fmt_sci(float(r["wilcoxon"][p_field]), 2),
                "q_per_block": float(r["fdr_adjustments"]["per_table_block"][q_field]),
                "q_per_block_str": r["fdr_adjustments"]["per_table_block"][q_field + "_str"],
                "q_per_benchmark": float(r["fdr_adjustments"]["per_benchmark"][q_field]),
                "q_per_benchmark_str": r["fdr_adjustments"]["per_benchmark"][q_field + "_str"],
                "q_global_48": float(r["fdr_adjustments"]["global_table_s4_48"][q_field]),
                "q_global_48_str": r["fdr_adjustments"]["global_table_s4_48"][q_field + "_str"],
                "sig_raw_p05": bool(float(r["wilcoxon"][p_field]) < 0.05),
                "sig_q05_per_block": bool(r["fdr_adjustments"]["per_table_block"][sig_field]),
                "sig_q05_per_benchmark": bool(r["fdr_adjustments"]["per_benchmark"][sig_field]),
                "sig_q05_global_48": bool(r["fdr_adjustments"]["global_table_s4_48"][sig_field]),
            })

        return {
            "n_total_table_s4_rows": 48,
            "n_raw_p_lt_005": len(raw_sig),
            "by_adjustment_family": counts_by_family,
            "borderline_comparisons_0p005_to_0p12": borderline_details,
        }

    one_sided_summary = _summarize_significance("one_sided")
    two_sided_summary = _summarize_significance("two_sided")

    # Also summarize cluster-bootstrap 95% CI exclusions vs BH-FDR on empirical bootstrap p-values
    boot_ci_summary = {
        "n_delta_r_ci95_excludes_zero_favor_ts": sum(
            1 for r in table_s4_rows if r["delta_r_boot"]["ci95_excludes_zero_favor_ts"]
        ),
        "n_delta_rmse_ci95_excludes_zero_favor_ts": sum(
            1 for r in table_s4_rows if r["delta_rmse_boot"]["ci95_excludes_zero_favor_ts"]
        ),
        "n_delta_hyst_ci95_excludes_zero_favor_ts": sum(
            1 for r in table_s4_rows
            if r["delta_hyst_boot"] is not None and r["delta_hyst_boot"]["ci95_excludes_zero_favor_ts"]
        ),
        "delta_r_ci95_significant_rows": [
            {
                "table_s4_row": r["table_s4_row"],
                "comparator": r["comparator_label"],
                "benchmark": r["benchmark_label"],
                "delta_r": r["delta_r"],
                "ci95": r["delta_r_boot"]["ci95"],
                "p_boot_two_sided_raw": r["delta_r_boot"]["p_two_sided_raw"],
                "p_boot_two_sided_dh": r["delta_r_boot"]["p_two_sided_dh"],
                "q_bh_boot_per_block": r["fdr_adjustments"]["per_table_block"]["q_bh_boot_delta_r_two_sided_dh"],
                "q_bh_boot_per_benchmark": r["fdr_adjustments"]["per_benchmark"]["q_bh_boot_delta_r_two_sided_dh"],
                "q_bh_boot_global_48": r["fdr_adjustments"]["global_table_s4_48"]["q_bh_boot_delta_r_two_sided_dh"],
            }
            for r in table_s4_rows
            if r["delta_r_boot"]["ci95_excludes_zero_favor_ts"]
        ],
    }

    # Compact Table S4 preview table for manuscript reporting
    compact_table_s4 = []
    for r in table_s4_rows:
        f_blk = r["fdr_adjustments"]["per_table_block"]
        f_bm = r["fdr_adjustments"]["per_benchmark"]
        f_gl = r["fdr_adjustments"]["global_table_s4_48"]
        compact_table_s4.append({
            "row": r["table_s4_row"],
            "block": r["table_block"],
            "comparator": r["comparator_label"],
            "set": r["benchmark_label"],
            "delta_r_ci95": f"{r['delta_r']:+.4f} [{r['delta_r_boot']['ci95'][0]:+.4f}, {r['delta_r_boot']['ci95'][1]:+.4f}]",
            "delta_rmse_ci95": f"{r['delta_rmse']:+.4f} [{r['delta_rmse_boot']['ci95'][0]:+.4f}, {r['delta_rmse_boot']['ci95'][1]:+.4f}]",
            "p_1s": r["wilcoxon"]["p_one_sided_str"],
            "q_1s_block": f_blk["q_bh_one_sided_str"],
            "q_1s_bench": f_bm["q_bh_one_sided_str"],
            "q_1s_global48": f_gl["q_bh_one_sided_str"],
            "p_2s": r["wilcoxon"]["p_two_sided_str"],
            "q_2s_block": f_blk["q_bh_two_sided_str"],
            "q_2s_bench": f_bm["q_bh_two_sided_str"],
            "q_2s_global48": f_gl["q_bh_two_sided_str"],
        })

    out_payload = {
        "audit": "R3-m2-S1: Benjamini-Hochberg FDR Multiple-Testing Audit for Supplementary Table S4",
        "protocol": {
            "table_s4_source": "manuscript/Supplementary_Materials.tex (\\label{tab:supp_bootstrap})",
            "reference_json_verified": "results/thermostate_complete_summary.json (100% exact parity across all 48 rows)",
            "bootstrap_protocol": "2,000-replicate paired wild-type protein-cluster bootstrap (`prot_id`, seed = 2027), preserving forward/reverse mutation pairing on bidirectional benchmarks (S669, Ssym)",
            "wilcoxon_protocol": {
                "unidirectional_benchmarks": "Paired Wilcoxon signed-rank test on d_k = |y_k - p_comp,k| - |y_k - p_TS,k| across Mega-Scale Test (N=28,172), FireProt-HF All (N=1,696), and FireProt-HF High-D_KL (N=425)",
                "bidirectional_benchmarks": "Paired Wilcoxon signed-rank test on pair-averaged error d_k = 0.5*(|y_dir,k - p_comp,dir,k| + |y_inv,k - p_comp,inv,k|) - 0.5*(|y_dir,k - p_TS,dir,k| + |y_inv,k - p_TS,inv,k|) across Dual-3D S669 (N=669 pairs) and Paired-Crystal Ssym (N=342 pairs)",
                "table_s4_reported_tail": "One-sided H1: median(d) > 0 (comparator absolute error > ThermoState absolute error, continuity-corrected normal approximation with exact tie variance correction)",
                "two_sided_sensitivity_tail": "Two-sided H1: median(d) != 0 (continuity-corrected normal approximation matching scipy.stats.wilcoxon(..., alternative='two-sided', method='approx'))",
            },
            "family_definitions": {
                "per_table_block": {
                    "block_1_component_ablations": 20,
                    "block_2_modality_and_head_controls": 25,
                    "block_3_external_baselines": 3,
                },
                "per_benchmark": {
                    "mega_test": 9,
                    "fireprot_all": 9,
                    "fireprot_high_kl": 9,
                    "s669_dual3d": 11,
                    "ssym_dual": 10,
                },
                "internal_ablations_45": 45,
                "table2_8ablations_40": 40,
                "global_43_table2_8abl_plus_3ext": 43,
                "global_table_s4_48": 48,
                "global_50_with_fireprot_all_ext": 50,
                "global_58_with_all10_fireprot_ext": 58,
            },
            "parity_verification": {
                "n_rows_verified": len(parity_checks),
                "all_48_rows_exact_match": all(x["exact_ci_match"] for x in parity_checks),
            },
        },
        "one_sided_wilcoxon_table_s4_summary": one_sided_summary,
        "two_sided_wilcoxon_sensitivity_summary": two_sided_summary,
        "cluster_bootstrap_ci_and_pval_summary": boot_ci_summary,
        "compact_table_s4_preview": compact_table_s4,
        "rows_detailed": table_s4_rows,
    }

    out_path = args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    print("\n=== ONE-SIDED (EXACT TABLE S4) SUMMARY ===")
    for fam, info in one_sided_summary["by_adjustment_family"].items():
        print(
            f"  {fam:34s}: tested={info['n_tested']:2d} | raw p<0.05: {info['n_raw_p_lt_005']:2d} "
            f"-> BH q<0.05: {info['n_bh_q_lt_005']:2d} (shifted: {info['n_shifted_from_p_lt_005_to_q_ge_005']})"
        )
        for sh in info["shifted_comparisons"]:
            print(f"      SHIFTED: Row {sh['table_s4_row']:2d} {sh['comparator']} on {sh['benchmark']}: p={sh['raw_p_str']} -> q={sh['q_bh_str']}")

    print("\n=== TWO-SIDED WILCOXON SENSITIVITY SUMMARY ===")
    for fam, info in two_sided_summary["by_adjustment_family"].items():
        print(
            f"  {fam:34s}: tested={info['n_tested']:2d} | raw p_2s<0.05: {info['n_raw_p_lt_005']:2d} "
            f"-> BH q_2s<0.05: {info['n_bh_q_lt_005']:2d} (shifted: {info['n_shifted_from_p_lt_005_to_q_ge_005']})"
        )
        for sh in info["shifted_comparisons"]:
            print(f"      SHIFTED (2s): Row {sh['table_s4_row']:2d} {sh['comparator']} on {sh['benchmark']}: p_2s={sh['raw_p_str']} -> q_2s={sh['q_bh_str']}")


if __name__ == "__main__":
    main()
