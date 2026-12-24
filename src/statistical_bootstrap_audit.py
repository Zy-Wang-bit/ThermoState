"""
Paired protein-cluster bootstrap confidence intervals (2,000 resamples, seed = 2027),
paired Wilcoxon signed-rank tests with separate Benjamini-Hochberg FDR adjustments
for Supplementary Table S4a (48 tests) and Supplementary Table S4b (10 calibrated
FireProt-HF tests), and evolutionary-structural divergence Mann-Whitney tests.

Runs strictly in read-only evaluation mode by default (prints verified summary tables
to stdout without modifying `results/`). Pass `--json` to emit full JSON to stdout or
`--out PATH` to save the full JSON report to an explicit path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"


# ==================== VALIDATION & MULTIPLE-TESTING UTILITIES ====================


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required evaluation artifact not found: {path}")
    return path


def require_columns(df: pd.DataFrame, columns: Sequence[str], source: Path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required column(s) {missing} in {source}. "
            f"Available columns: {list(df.columns)}"
        )


def require_npz_keys(npz: Any, keys: Sequence[str], source: Path) -> None:
    avail = set(npz.files)
    missing = [k for k in keys if k not in avail]
    if missing:
        raise KeyError(
            f"Missing required array key(s) {missing} in {source}. "
            f"Available keys: {sorted(avail)}"
        )


def benjamini_hochberg_fdr(pvals: Sequence[float]) -> List[float]:
    """Exact step-up Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    if np.any(np.isnan(arr)):
        raise ValueError("NaN p-value encountered in benjamini_hochberg_fdr.")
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


def format_p_sci(val: float, digits: int = 2) -> str:
    if val <= 0.0:
        return "0.00e+00"
    return f"{val:.{digits}e}"


def _format_from_log_p(ln_p: float, pval: float, digits: int = 2) -> str:
    if pval > 1e-290:
        return f"{pval:.{digits}e}"
    log10_p = ln_p / math.log(10.0)
    exp10 = int(math.floor(log10_p))
    mant = 10.0 ** (log10_p - exp10)
    return f"{mant:.{digits}f}e{exp10:+03d}"


# ==================== WILCOXON & CLUSTER-BOOTSTRAP ENGINES ====================


def safe_paired_wilcoxon_from_diff(
    diff: np.ndarray,
    continuity_correction: bool = True,
) -> Dict[str, Any]:
    """
    Paired Wilcoxon signed-rank test on `diff = err_comparator - err_full` in FP64.
    Reports both one-sided (`H1: median(diff) > 0`, favoring ThermoState) and two-sided
    (`H1: median(diff) != 0`) normal-approximation p-values with exact tie correction.
    """
    d = np.asarray(diff, dtype=np.float64)
    d_nz = d[d != 0.0]
    n_nz = len(d_nz)
    if n_nz == 0:
        return {
            "n_total": int(len(d)),
            "n_nonzero": 0,
            "mean_abs_err_reduction": 0.0,
            "median_abs_err_reduction": 0.0,
            "z_one_sided": 0.0,
            "z_two_sided": 0.0,
            "p_greater": 1.0,
            "p_greater_str": "1.00e+00",
            "p_two_sided": 1.0,
            "p_two_sided_str": "1.00e+00",
            "p_str": "1.00e+00",
        }

    ranks = rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0.0]))
    mu = n_nz * (n_nz + 1.0) / 4.0
    _, counts = np.unique(np.abs(d_nz), return_counts=True)
    tie_term = float(np.sum(counts * (counts ** 2 - 1.0))) / 48.0
    sigma = float(np.sqrt(max(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0 - tie_term, 1e-12)))

    cc = 0.5 if continuity_correction else 0.0
    z_gt = (w_plus - mu - cc) / sigma
    ln_p_gt = float(log_ndtr(-z_gt))
    p_gt = float(math.exp(ln_p_gt)) if ln_p_gt > -740.0 else 0.0

    abs_dev = max(abs(w_plus - mu) - cc, 0.0)
    sign_dev = 1.0 if (w_plus - mu) > 0.0 else (-1.0 if (w_plus - mu) < 0.0 else 0.0)
    z_2s = sign_dev * (abs_dev / sigma)
    ln_p_2s = min(0.0, math.log(2.0) + float(log_ndtr(-abs(z_2s))))
    p_2s = float(math.exp(ln_p_2s)) if ln_p_2s > -740.0 else 0.0

    # Cross-check against scipy.stats.wilcoxon when well above float64 underflow
    res_gt = wilcoxon(d_nz, alternative="greater", method="approx", correction=continuity_correction)
    res_2s = wilcoxon(d_nz, alternative="two-sided", method="approx", correction=continuity_correction)
    if float(res_gt.pvalue) > 1e-290 and (not continuity_correction or w_plus >= mu):
        if abs(p_gt - float(res_gt.pvalue)) / max(float(res_gt.pvalue), 1e-300) > 1e-9:
            raise RuntimeError(f"One-sided Wilcoxon mismatch vs scipy: {p_gt} vs {res_gt.pvalue}")
    if float(res_2s.pvalue) > 1e-290:
        if abs(p_2s - float(res_2s.pvalue)) / max(float(res_2s.pvalue), 1e-300) > 1e-9:
            raise RuntimeError(f"Two-sided Wilcoxon mismatch vs scipy: {p_2s} vs {res_2s.pvalue}")

    p_gt_str = _format_from_log_p(ln_p_gt, p_gt, digits=2)
    p_2s_str = _format_from_log_p(ln_p_2s, p_2s, digits=2)
    return {
        "n_total": int(len(d)),
        "n_nonzero": int(n_nz),
        "mean_abs_err_reduction": round(float(np.mean(d)), 6),
        "median_abs_err_reduction": round(float(np.median(d)), 6),
        "z_one_sided": round(float(z_gt), 4),
        "z_two_sided": round(float(z_2s), 4),
        "p_greater": p_gt,
        "p_greater_str": p_gt_str,
        "p_two_sided": p_2s,
        "p_two_sided_str": p_2s_str,
        "p_str": p_gt_str,
    }


def safe_paired_wilcoxon(
    y_true: np.ndarray,
    p_full: np.ndarray,
    p_comp: np.ndarray,
    continuity_correction: bool = True,
) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test on `|y - p_comp| - |y - p_full|`."""
    y64 = np.asarray(y_true, dtype=np.float64)
    pf64 = np.asarray(p_full, dtype=np.float64)
    pc64 = np.asarray(p_comp, dtype=np.float64)
    return safe_paired_wilcoxon_from_diff(
        np.abs(y64 - pc64) - np.abs(y64 - pf64),
        continuity_correction=continuity_correction,
    )


def safe_bidirectional_pair_wilcoxon(
    y_dir: np.ndarray,
    y_inv: np.ndarray,
    pf_dir: np.ndarray,
    pf_inv: np.ndarray,
    pc_dir: np.ndarray,
    pc_inv: np.ndarray,
    continuity_correction: bool = True,
) -> Dict[str, Any]:
    """
    Paired Wilcoxon signed-rank test on pair-averaged bidirectional absolute errors:
        e_pair,k = 0.5 * (|y_dir,k - p_dir,k| + |y_inv,k - p_inv,k|)
    preserving mutation-pair independence (669 pairs on S669; 342 pairs on Ssym).
    """
    yd64 = np.asarray(y_dir, dtype=np.float64)
    yi64 = np.asarray(y_inv, dtype=np.float64)
    pfd64 = np.asarray(pf_dir, dtype=np.float64)
    pfi64 = np.asarray(pf_inv, dtype=np.float64)
    pcd64 = np.asarray(pc_dir, dtype=np.float64)
    pci64 = np.asarray(pc_inv, dtype=np.float64)

    pair_err_full = 0.5 * (np.abs(yd64 - pfd64) + np.abs(yi64 - pfi64))
    pair_err_comp = 0.5 * (np.abs(yd64 - pcd64) + np.abs(yi64 - pci64))
    return safe_paired_wilcoxon_from_diff(
        pair_err_comp - pair_err_full,
        continuity_correction=continuity_correction,
    )


def unidirectional_cluster_bootstrap_ci(
    y_true: np.ndarray,
    p_full: np.ndarray,
    p_comp: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """2,000-replicate paired wild-type protein-cluster bootstrap 95% CI on unidirectional benchmarks."""
    y64 = np.asarray(y_true, dtype=np.float64)
    pf64 = np.asarray(p_full, dtype=np.float64)
    pc64 = np.asarray(p_comp, dtype=np.float64)

    uniq_c = np.unique(cluster_ids)
    n_c = len(uniq_c)
    c_to_idx = [np.where(cluster_ids == c)[0] for c in uniq_c]
    rng = np.random.default_rng(seed)

    r_f0 = float(pearsonr(y64, pf64)[0])
    r_c0 = float(pearsonr(y64, pc64)[0])
    rm_f0 = float(np.sqrt(np.mean((y64 - pf64) ** 2)))
    rm_c0 = float(np.sqrt(np.mean((y64 - pc64) ** 2)))

    dr_list, drm_list = [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_to_idx[c] for c in sampled])
        yt, pf, pc = y64[idx], pf64[idx], pc64[idx]
        if np.std(yt) < 1e-9 or np.std(pf) < 1e-9 or np.std(pc) < 1e-9:
            continue
        dr_list.append(float(np.corrcoef(yt, pf)[0, 1] - np.corrcoef(yt, pc)[0, 1]))
        drm_list.append(float(np.sqrt(np.mean((yt - pf) ** 2)) - np.sqrt(np.mean((yt - pc) ** 2))))

    dr_arr = np.asarray(dr_list, dtype=np.float64)
    drm_arr = np.asarray(drm_list, dtype=np.float64)
    return {
        "n_variants": int(len(y64)),
        "n_clusters": int(n_c),
        "delta_r": round(r_f0 - r_c0, 5),
        "delta_r_ci95": [round(float(np.percentile(dr_arr, 2.5)), 5), round(float(np.percentile(dr_arr, 97.5)), 5)],
        "delta_rmse": round(rm_f0 - rm_c0, 5),
        "delta_rmse_ci95": [round(float(np.percentile(drm_arr, 2.5)), 5), round(float(np.percentile(drm_arr, 97.5)), 5)],
        "delta_hyst": None,
        "delta_hyst_ci95": None,
    }


def bidirectional_paired_cluster_bootstrap_ci(
    y_dir: np.ndarray,
    y_inv: np.ndarray,
    pf_dir: np.ndarray,
    pf_inv: np.ndarray,
    pc_dir: np.ndarray,
    pc_inv: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """2,000-replicate paired protein-cluster bootstrap 95% CI preserving forward/reverse pairing."""
    yd64 = np.asarray(y_dir, dtype=np.float64)
    yi64 = np.asarray(y_inv, dtype=np.float64)
    pfd64 = np.asarray(pf_dir, dtype=np.float64)
    pfi64 = np.asarray(pf_inv, dtype=np.float64)
    pcd64 = np.asarray(pc_dir, dtype=np.float64)
    pci64 = np.asarray(pc_inv, dtype=np.float64)

    uniq_c = np.unique(cluster_ids)
    n_c = len(uniq_c)
    c_to_idx = [np.where(cluster_ids == c)[0] for c in uniq_c]
    rng = np.random.default_rng(seed)

    def _stats(idx: np.ndarray) -> Tuple[float, float, float]:
        r_f = 0.5 * (np.corrcoef(yd64[idx], pfd64[idx])[0, 1] + np.corrcoef(yi64[idx], pfi64[idx])[0, 1])
        r_c = 0.5 * (np.corrcoef(yd64[idx], pcd64[idx])[0, 1] + np.corrcoef(yi64[idx], pci64[idx])[0, 1])
        rm_f = 0.5 * (np.sqrt(np.mean((yd64[idx] - pfd64[idx]) ** 2)) + np.sqrt(np.mean((yi64[idx] - pfi64[idx]) ** 2)))
        rm_c = 0.5 * (np.sqrt(np.mean((yd64[idx] - pcd64[idx]) ** 2)) + np.sqrt(np.mean((yi64[idx] - pci64[idx]) ** 2)))
        hy_f = np.mean(np.abs(pfd64[idx] + pfi64[idx]))
        hy_c = np.mean(np.abs(pcd64[idx] + pci64[idx]))
        return float(r_f - r_c), float(rm_f - rm_c), float(hy_f - hy_c)

    all_idx = np.arange(len(yd64))
    dr0, drm0, dhy0 = _stats(all_idx)

    dr_l, drm_l, dh_l = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_to_idx[c] for c in sampled])
        if (
            np.std(yd64[idx]) < 1e-9
            or np.std(pfd64[idx]) < 1e-9
            or np.std(pcd64[idx]) < 1e-9
            or np.std(pfi64[idx]) < 1e-9
            or np.std(pci64[idx]) < 1e-9
        ):
            continue
        dr, drm, dhy = _stats(idx)
        dr_l.append(dr)
        drm_l.append(drm)
        dh_l.append(dhy)

    dr_a = np.asarray(dr_l, dtype=np.float64)
    drm_a = np.asarray(drm_l, dtype=np.float64)
    dh_a = np.asarray(dh_l, dtype=np.float64)
    return {
        "n_pairs": int(len(yd64)),
        "n_clusters": int(n_c),
        "delta_r": round(dr0, 5),
        "delta_r_ci95": [round(float(np.percentile(dr_a, 2.5)), 5), round(float(np.percentile(dr_a, 97.5)), 5)],
        "delta_rmse": round(drm0, 5),
        "delta_rmse_ci95": [round(float(np.percentile(drm_a, 2.5)), 5), round(float(np.percentile(drm_a, 97.5)), 5)],
        "delta_hyst": round(dhy0, 5),
        "delta_hyst_ci95": [round(float(np.percentile(dh_a, 2.5)), 5), round(float(np.percentile(dh_a, 97.5)), 5)],
    }


# ==================== TABLE S4a (48 TESTS) & TABLE S4b (10 TESTS) AUDITS ====================


def run_table_s4a_audit(
    res_dir: Path,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Reproduce all 48 paired tests in Supplementary Table S4a:
      - Block 1 (20 tests): 4 component ablations x 5 sets
      - Block 2 (25 tests): 5 modality / head controls x 5 sets
      - Block 3 (3 tests):  SPURS on Dual-3D S669, SPURS on Ssym, ThermoMPNN on Dual-3D S669
    with 2,000-replicate wild-type protein-cluster bootstrap 95% CIs (seed = 2027),
    pair-averaged bidirectional Wilcoxon signed-rank tests (669 pairs on S669; 342 pairs
    on Ssym), and global 48-test + per-block (20/25/3) Benjamini-Hochberg FDR q-values.
    """
    mega_p = require_file(res_dir / "preds_thermostate_mega_test.csv")
    fp_p = require_file(res_dir / "preds_thermostate_fireprot_hf.csv")
    s6_p = require_file(res_dir / "preds_thermostate_s669_dual3d.csv")
    ss_p = require_file(res_dir / "preds_thermostate_ssym_dual.csv")
    npz_p = require_file(res_dir / "preds_all_variants_blind.npz")

    df_mega = pd.read_csv(mega_p)
    df_fp = pd.read_csv(fp_p)
    df_s6 = pd.read_csv(s6_p)
    df_ss = pd.read_csv(ss_p)
    npz = np.load(npz_p)

    require_columns(df_mega, ["prot_id", "ddG", "ddG_pred"], mega_p)
    require_columns(df_fp, ["prot_id", "ddG", "ddG_pred", "kl_evol_struct"], fp_p)
    require_columns(
        df_s6,
        ["prot_id", "ddG", "ddG_pred_dir", "ddG_pred_inv3d"],
        s6_p,
    )
    require_columns(
        df_ss,
        ["prot_id_dir", "ddG_dir", "ddG_inv", "ddG_pred_dir", "ddG_pred_inv"],
        ss_p,
    )

    internal_specs = [
        ("no_mpnn_ft", "w/o MPNN Task Adapt.", "block_1_component_ablations"),
        ("no_multiscale", "w/o Multi-Scale", "block_1_component_ablations"),
        ("no_esfd_gateonly", "w/o ESFD Gate (alpha == 1)", "block_1_component_ablations"),
        ("no_esfd_naive", "w/o ESFD Module (Naive Bimodal)", "block_1_component_ablations"),
        ("struct_only", "3D Struct-Only", "block_2_modality_and_head_controls"),
        ("mpnn_hollow_state", "Focal-Mask MPNN", "block_2_modality_and_head_controls"),
        ("seq_only", "ESM-2 Seq", "block_2_modality_and_head_controls"),
        ("pairwise_antisym", "Unproj. Antisym.", "block_2_modality_and_head_controls"),
        ("unconstrained_mlp", "Unconstr. MLP", "block_2_modality_and_head_controls"),
    ]
    req_npz_keys = [
        f"{v}__{s}"
        for v in ["full"] + [x[0] for x in internal_specs]
        for s in ("mega_test", "fireprot", "s669", "s669_inv3d", "ssym_dir", "ssym_inv")
    ]
    require_npz_keys(npz, req_npz_keys, npz_p)

    kl_fp = df_fp["kl_evol_struct"].values.astype(np.float64)
    q75_kl = float(np.percentile(kl_fp, 75.0))
    hk_mask = kl_fp >= q75_kl

    y_mega, c_mega = df_mega["ddG"].values, df_mega["prot_id"].values
    y_fp, c_fp = df_fp["ddG"].values, df_fp["prot_id"].values
    yd_s6, yi_s6, c_s6 = df_s6["ddG"].values, -df_s6["ddG"].values, df_s6["prot_id"].values
    yd_ss, yi_ss, c_ss = df_ss["ddG_dir"].values, df_ss["ddG_inv"].values, df_ss["prot_id_dir"].values

    bench_order = [
        ("mega_test", "Mega (28)"),
        ("fireprot_all", "FireProt All (70)"),
        ("fireprot_high_kl", "FireProt High-D_KL (49)"),
        ("s669_dual3d", "S669 (94)"),
        ("ssym_dual", "Ssym (15)"),
    ]

    rows: List[Dict[str, Any]] = []
    row_idx = 0

    for vkey, vlabel, block_id in internal_specs:
        for bkey, blabel in bench_order:
            row_idx += 1
            if bkey == "mega_test":
                ci = unidirectional_cluster_bootstrap_ci(
                    y_mega, npz["full__mega_test"], npz[f"{vkey}__mega_test"], c_mega, n_boot=n_boot, seed=seed
                )
                wx = safe_paired_wilcoxon(
                    y_mega, npz["full__mega_test"], npz[f"{vkey}__mega_test"], continuity_correction=True
                )
            elif bkey == "fireprot_all":
                ci = unidirectional_cluster_bootstrap_ci(
                    y_fp, npz["full__fireprot"], npz[f"{vkey}__fireprot"], c_fp, n_boot=n_boot, seed=seed
                )
                wx = safe_paired_wilcoxon(
                    y_fp, npz["full__fireprot"], npz[f"{vkey}__fireprot"], continuity_correction=True
                )
            elif bkey == "fireprot_high_kl":
                ci = unidirectional_cluster_bootstrap_ci(
                    y_fp[hk_mask],
                    npz["full__fireprot"][hk_mask],
                    npz[f"{vkey}__fireprot"][hk_mask],
                    c_fp[hk_mask],
                    n_boot=n_boot,
                    seed=seed,
                )
                wx = safe_paired_wilcoxon(
                    y_fp[hk_mask],
                    npz["full__fireprot"][hk_mask],
                    npz[f"{vkey}__fireprot"][hk_mask],
                    continuity_correction=True,
                )
            elif bkey == "s669_dual3d":
                ci = bidirectional_paired_cluster_bootstrap_ci(
                    yd_s6,
                    yi_s6,
                    npz["full__s669"],
                    npz["full__s669_inv3d"],
                    npz[f"{vkey}__s669"],
                    npz[f"{vkey}__s669_inv3d"],
                    c_s6,
                    n_boot=n_boot,
                    seed=seed,
                )
                wx = safe_bidirectional_pair_wilcoxon(
                    yd_s6,
                    yi_s6,
                    npz["full__s669"],
                    npz["full__s669_inv3d"],
                    npz[f"{vkey}__s669"],
                    npz[f"{vkey}__s669_inv3d"],
                    continuity_correction=True,
                )
            elif bkey == "ssym_dual":
                ci = bidirectional_paired_cluster_bootstrap_ci(
                    yd_ss,
                    yi_ss,
                    npz["full__ssym_dir"],
                    npz["full__ssym_inv"],
                    npz[f"{vkey}__ssym_dir"],
                    npz[f"{vkey}__ssym_inv"],
                    c_ss,
                    n_boot=n_boot,
                    seed=seed,
                )
                wx = safe_bidirectional_pair_wilcoxon(
                    yd_ss,
                    yi_ss,
                    npz["full__ssym_dir"],
                    npz["full__ssym_inv"],
                    npz[f"{vkey}__ssym_dir"],
                    npz[f"{vkey}__ssym_inv"],
                    continuity_correction=True,
                )
            else:
                raise KeyError(bkey)

            rows.append(
                {
                    "row": row_idx,
                    "block": block_id,
                    "comparator_key": vkey,
                    "comparator": vlabel,
                    "benchmark_key": bkey,
                    "benchmark": blabel,
                    **ci,
                    "wilcoxon": wx,
                }
            )

    # External Dual-3D S669 & paired-crystal Ssym rows read directly from the verified CSV columns
    external_specs = [
        (
            "spurs",
            "SPURS",
            "s669_dual3d",
            "S669 (94)",
            yd_s6,
            yi_s6,
            df_s6["ddG_pred_dir"].values,
            df_s6["ddG_pred_inv3d"].values,
            df_s6["spurs_dir"].values if "spurs_dir" in df_s6.columns else None,
            df_s6["spurs_inv_dual"].values if "spurs_inv_dual" in df_s6.columns else None,
            c_s6,
        ),
        (
            "spurs",
            "SPURS",
            "ssym_dual",
            "Ssym (15)",
            yd_ss,
            yi_ss,
            df_ss["ddG_pred_dir"].values,
            df_ss["ddG_pred_inv"].values,
            df_ss["spurs_dir"].values if "spurs_dir" in df_ss.columns else None,
            df_ss["spurs_inv"].values if "spurs_inv" in df_ss.columns else None,
            c_ss,
        ),
        (
            "thermompnn",
            "ThermoMPNN",
            "s669_dual3d",
            "S669 (94)",
            yd_s6,
            yi_s6,
            df_s6["ddG_pred_dir"].values,
            df_s6["ddG_pred_inv3d"].values,
            df_s6["thermompnn_dir"].values if "thermompnn_dir" in df_s6.columns else None,
            df_s6["thermompnn_inv_relaxed"].values if "thermompnn_inv_relaxed" in df_s6.columns else None,
            c_s6,
        ),
    ]
    skipped_external_s4a: List[str] = []
    for ekey, elabel, bkey, blabel, yd, yi, pfd, pfi, pcd, pci, cid in external_specs:
        if (
            pcd is None
            or pci is None
            or not np.all(np.isfinite(np.asarray(pcd, dtype=np.float64)))
            or not np.all(np.isfinite(np.asarray(pci, dtype=np.float64)))
        ):
            skipped_external_s4a.append(f"{elabel} on {blabel}")
            continue
        row_idx += 1
        ci = bidirectional_paired_cluster_bootstrap_ci(
            yd, yi, pfd, pfi, pcd, pci, cid, n_boot=n_boot, seed=seed
        )
        wx = safe_bidirectional_pair_wilcoxon(
            yd, yi, pfd, pfi, pcd, pci, continuity_correction=True
        )
        rows.append(
            {
                "row": row_idx,
                "block": "block_3_external_baselines",
                "comparator_key": ekey,
                "comparator": elabel,
                "benchmark_key": bkey,
                "benchmark": blabel,
                **ci,
                "wilcoxon": wx,
            }
        )

    if skipped_external_s4a:
        print(
            f"[WARN] Table S4a skipped {len(skipped_external_s4a)} external baseline row(s) with missing/NaN "
            f"predictions ({', '.join(skipped_external_s4a)}). Download and extract "
            "`thermostate_benchmark_results_v1.0.0.tar.gz` from Release v1.0.0 to reproduce all 48 tests.",
            file=sys.stderr,
        )

    n_total_s4a = len(rows)
    # Global Benjamini-Hochberg FDR adjustment (m = 48 when all external baselines are present)
    q1_48 = benjamini_hochberg_fdr([r["wilcoxon"]["p_greater"] for r in rows])
    q2_48 = benjamini_hochberg_fdr([r["wilcoxon"]["p_two_sided"] for r in rows])
    for i, r in enumerate(rows):
        r["bh_fdr_global_48"] = {
            "family_size_m": n_total_s4a,
            "q_one_sided": q1_48[i],
            "q_one_sided_str": format_p_sci(q1_48[i], 2),
            "sig_q05_one_sided": bool(q1_48[i] < 0.05),
            "q_two_sided": q2_48[i],
            "q_two_sided_str": format_p_sci(q2_48[i], 2),
            "sig_q05_two_sided": bool(q2_48[i] < 0.05),
        }

    # Per-block BH-FDR (20 / 25 / 3)
    for blk in ("block_1_component_ablations", "block_2_modality_and_head_controls", "block_3_external_baselines"):
        idx_blk = [i for i, r in enumerate(rows) if r["block"] == blk]
        if not idx_blk:
            continue
        q1_b = benjamini_hochberg_fdr([rows[i]["wilcoxon"]["p_greater"] for i in idx_blk])
        q2_b = benjamini_hochberg_fdr([rows[i]["wilcoxon"]["p_two_sided"] for i in idx_blk])
        for pos, i in enumerate(idx_blk):
            rows[i]["bh_fdr_per_block"] = {
                "family_size_m": len(idx_blk),
                "q_one_sided": q1_b[pos],
                "q_one_sided_str": format_p_sci(q1_b[pos], 2),
                "sig_q05_one_sided": bool(q1_b[pos] < 0.05),
                "q_two_sided": q2_b[pos],
                "q_two_sided_str": format_p_sci(q2_b[pos], 2),
                "sig_q05_two_sided": bool(q2_b[pos] < 0.05),
            }

    return {
        "n_tests": n_total_s4a,
        "skipped_external_comparators": skipped_external_s4a,
        "summary": {
            "one_sided_raw_p_lt_005": sum(1 for r in rows if r["wilcoxon"]["p_greater"] < 0.05),
            "one_sided_bh48_q_lt_005": sum(1 for r in rows if r["bh_fdr_global_48"]["sig_q05_one_sided"]),
            "one_sided_per_block_q_lt_005": sum(1 for r in rows if r["bh_fdr_per_block"]["sig_q05_one_sided"]),
            "two_sided_raw_p_lt_005": sum(1 for r in rows if r["wilcoxon"]["p_two_sided"] < 0.05),
            "two_sided_bh48_q_lt_005": sum(1 for r in rows if r["bh_fdr_global_48"]["sig_q05_two_sided"]),
        },
        "rows": rows,
    }


def run_table_s4b_audit(
    res_dir: Path,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Reproduce Supplementary Table S4b across all 5 FireProt-HF strata and 6 Table 3 methods
    (2,000-replicate wild-type protein-cluster bootstrap 95% CIs, seed = 2027), plus the
    separate 10-test Benjamini-Hochberg FDR adjustment across the 5 strata x 2 calibrated
    comparators (SPURS, ThermoMPNN).
    """
    fp_p = require_file(res_dir / "preds_thermostate_fireprot_hf.csv")
    df_fp = pd.read_csv(fp_p)
    require_columns(
        df_fp,
        ["prot_id", "ddG", "ddG_pred", "is_functional_site", "rsa_proxy", "kl_evol_struct"],
        fp_p,
    )

    kl_vals = df_fp["kl_evol_struct"].values.astype(np.float64)
    q75_kl = float(np.percentile(kl_vals, 75.0))
    is_func = df_fp["is_functional_site"].values.astype(bool)
    rsa = df_fp["rsa_proxy"].values.astype(np.float64)

    subset_defs = [
        ("fireprot_all", "All (70, 1696)", np.ones(len(df_fp), dtype=bool)),
        ("non_functional", "Non-Func. (63, 1397)", ~is_func),
        ("functional_all", "Func. All (39, 299)", is_func),
        ("exposed_functional", "Exp. Func. (23, 71)", is_func & (rsa >= 0.50)),
        ("high_dkl_q75", "High-D_KL (49, 425)", kl_vals >= q75_kl),
    ]
    all_method_defs = [
        ("thermostate", "ThermoState", "ddG_pred", True),
        ("spurs", "SPURS", "pred_spurs", True),
        ("thermompnn", "ThermoMPNN", "pred_thermompnn", True),
        ("proteindpo", "ProteinDPO", "pred_proteindpo", False),
        ("fampnn", "FAMPNN", "pred_fampnn", False),
        ("esm2_3b_zeroshot", "ESM-2 3B ZS", "pred_zs_esm2_3b", False),
    ]
    method_defs = [all_method_defs[0]]
    skipped_methods_s4b: List[str] = []
    for m_item in all_method_defs[1:]:
        mkey, mlabel, col, _ = m_item
        if col in df_fp.columns and np.all(np.isfinite(df_fp[col].to_numpy(dtype=np.float64))):
            method_defs.append(m_item)
        else:
            skipped_methods_s4b.append(f"{mlabel} ({col})")
    if skipped_methods_s4b:
        print(
            f"[WARN] Table S4b skipped {len(skipped_methods_s4b)} external baseline column(s) with "
            f"missing/NaN values ({', '.join(skipped_methods_s4b)}). Download and extract "
            "`thermostate_benchmark_results_v1.0.0.tar.gz` from Release v1.0.0 for full Table S4b baselines.",
            file=sys.stderr,
        )

    subsets_out: Dict[str, Any] = {}
    cal_wx_records: List[Tuple[str, str, float, float]] = []

    for skey, slabel, mask in subset_defs:
        sub = df_fp.loc[mask].reset_index(drop=True)
        y = sub["ddG"].values.astype(np.float64)
        p_ts = sub["ddG_pred"].values.astype(np.float64)
        cid = sub["prot_id"].values
        uniq_c = np.unique(cid)
        c_idx = [np.where(cid == c)[0] for c in uniq_c]
        n_c = len(uniq_c)

        rng = np.random.default_rng(seed)
        boot_indices = [
            np.concatenate([c_idx[j] for j in rng.integers(0, n_c, size=n_c)])
            for _ in range(n_boot)
        ]

        methods_res: Dict[str, Any] = {}
        r_draws: Dict[str, np.ndarray] = {}
        rho_draws: Dict[str, np.ndarray] = {}
        rmse_draws: Dict[str, np.ndarray] = {}
        valid_draws: Dict[str, np.ndarray] = {}
        for mkey, mlabel, col, is_cal in method_defs:
            pm = sub[col].values.astype(np.float64)
            r_pt = float(pearsonr(y, pm)[0])
            rho_pt = float(spearmanr(y, pm)[0])
            rmse_pt = float(np.sqrt(np.mean((y - pm) ** 2))) if is_cal else None

            r_arr = np.full(n_boot, np.nan, dtype=np.float64)
            rho_arr = np.full(n_boot, np.nan, dtype=np.float64)
            rmse_arr = np.full(n_boot, np.nan, dtype=np.float64)
            val_arr = np.zeros(n_boot, dtype=bool)
            for b_i, idx in enumerate(boot_indices):
                yb, pmb = y[idx], pm[idx]
                if np.std(yb) < 1e-8 or np.std(pmb) < 1e-8:
                    continue
                val_arr[b_i] = True
                r_arr[b_i] = float(np.corrcoef(yb, pmb)[0, 1])
                rho_arr[b_i] = float(spearmanr(yb, pmb)[0])
                if is_cal:
                    rmse_arr[b_i] = float(np.sqrt(np.mean((yb - pmb) ** 2)))

            r_draws[mkey] = r_arr
            rho_draws[mkey] = rho_arr
            rmse_draws[mkey] = rmse_arr
            valid_draws[mkey] = val_arr

            r_v = r_arr[val_arr]
            rho_v = rho_arr[val_arr]
            rmse_v = rmse_arr[val_arr]
            methods_res[mkey] = {
                "label": mlabel,
                "r": round(r_pt, 5),
                "r_ci95": [round(float(np.percentile(r_v, 2.5)), 5), round(float(np.percentile(r_v, 97.5)), 5)],
                "spearman": round(rho_pt, 5),
                "spearman_ci95": [round(float(np.percentile(rho_v, 2.5)), 5), round(float(np.percentile(rho_v, 97.5)), 5)],
                "rmse": round(rmse_pt, 5) if rmse_pt is not None else None,
                "rmse_ci95": (
                    [round(float(np.percentile(rmse_v, 2.5)), 5), round(float(np.percentile(rmse_v, 97.5)), 5)]
                    if is_cal
                    else None
                ),
            }

        paired_res: Dict[str, Any] = {}
        for mkey, mlabel, col, is_cal in method_defs[1:]:
            pc = sub[col].values.astype(np.float64)
            dr_pt = float(pearsonr(y, p_ts)[0] - pearsonr(y, pc)[0])
            drho_pt = float(spearmanr(y, p_ts)[0] - spearmanr(y, pc)[0])
            drmse_pt = float(np.sqrt(np.mean((y - p_ts) ** 2)) - np.sqrt(np.mean((y - pc) ** 2))) if is_cal else None

            both_ok = valid_draws["thermostate"] & valid_draws[mkey]
            dr_b = r_draws["thermostate"][both_ok] - r_draws[mkey][both_ok]
            drho_b = rho_draws["thermostate"][both_ok] - rho_draws[mkey][both_ok]

            dr_ci = [round(float(np.percentile(dr_b, 2.5)), 5), round(float(np.percentile(dr_b, 97.5)), 5)]
            drho_ci = [round(float(np.percentile(drho_b, 2.5)), 5), round(float(np.percentile(drho_b, 97.5)), 5)]
            entry: Dict[str, Any] = {
                "comparator": mlabel,
                "delta_r": round(dr_pt, 5),
                "delta_r_ci95": dr_ci,
                "delta_r_ci95_excludes_zero": bool(dr_ci[0] > 0.0 or dr_ci[1] < 0.0),
                "delta_spearman": round(drho_pt, 5),
                "delta_spearman_ci95": drho_ci,
                "delta_spearman_ci95_excludes_zero": bool(drho_ci[0] > 0.0 or drho_ci[1] < 0.0),
            }
            if is_cal:
                drmse_b = rmse_draws["thermostate"][both_ok] - rmse_draws[mkey][both_ok]
                drmse_ci = [round(float(np.percentile(drmse_b, 2.5)), 5), round(float(np.percentile(drmse_b, 97.5)), 5)]
                # Supplementary Note S3: Panel b variant-level Wilcoxon tests use correction=False
                wx = safe_paired_wilcoxon(y, p_ts, pc, continuity_correction=False)
                entry.update(
                    {
                        "delta_rmse": round(float(drmse_pt), 5),
                        "delta_rmse_ci95": drmse_ci,
                        "wilcoxon": wx,
                    }
                )
                cal_wx_records.append((skey, mkey, float(wx["p_greater"]), float(wx["p_two_sided"])))
            else:
                entry.update({"delta_rmse": None, "delta_rmse_ci95": None, "wilcoxon": None})
            paired_res[mkey] = entry

        subsets_out[skey] = {
            "label": slabel,
            "n_clusters": int(n_c),
            "n_variants": int(len(sub)),
            "methods": methods_res,
            "paired": paired_res,
        }

    # Separate Benjamini-Hochberg FDR across FireProt-HF strata x available calibrated comparators (10 tests when complete)
    q1_10 = benjamini_hochberg_fdr([rec[2] for rec in cal_wx_records])
    q2_10 = benjamini_hochberg_fdr([rec[3] for rec in cal_wx_records])
    calibrated_rows: List[Dict[str, Any]] = []
    for idx_rec, (skey, mkey, p1, p2) in enumerate(cal_wx_records):
        wx_ref = subsets_out[skey]["paired"][mkey]["wilcoxon"]
        wx_ref["q_bh_10_one_sided"] = round(q1_10[idx_rec], 6)
        wx_ref["q_bh_10_two_sided"] = round(q2_10[idx_rec], 6)
        calibrated_rows.append(
            {
                "subset": subsets_out[skey]["label"],
                "comparator": subsets_out[skey]["paired"][mkey]["comparator"],
                "p_one_sided": round(p1, 6),
                "q_bh_10_one_sided": round(q1_10[idx_rec], 6),
                "p_two_sided": round(p2, 6),
                "q_bh_10_two_sided": round(q2_10[idx_rec], 6),
            }
        )

    return {
        "n_calibrated_tests": len(cal_wx_records),
        "skipped_external_comparators": skipped_methods_s4b,
        "high_dkl_q75_threshold_nats": round(q75_kl, 7),
        "n_delta_r_ci95_excludes_zero": sum(
            1
            for s in subsets_out.values()
            for p in s["paired"].values()
            if p["delta_r_ci95_excludes_zero"]
        ),
        "calibrated_10test_bh_fdr": calibrated_rows,
        "subsets": subsets_out,
    }


def run_site_frustration_checks(res_dir: Path) -> Dict[str, Any]:
    """Evolutionary-structural KL divergence Mann-Whitney tests on FireProt-HF and TP53."""
    out: Dict[str, Any] = {}

    fp_sites_csv = res_dir / "fireprot_site_frustration.csv"
    if fp_sites_csv.exists():
        df_fs = pd.read_csv(fp_sites_csv)
        require_columns(df_fs, ["site_class", "rsa_proxy", "kl_evol_struct", "alpha_wt"], fp_sites_csv)
        kl_func = df_fs.loc[df_fs["site_class"] == "Functional_Catalytic_Ligand_Site", "kl_evol_struct"].values
        kl_core = df_fs.loc[df_fs["site_class"] == "Buried_Structural_Core", "kl_evol_struct"].values
        _, p_fc = mannwhitneyu(kl_func, kl_core, alternative="greater")

        exp_mask = df_fs["rsa_proxy"].values >= 0.50
        is_f = df_fs["site_class"].values == "Functional_Catalytic_Ligand_Site"
        kl_exp_f = df_fs.loc[exp_mask & is_f, "kl_evol_struct"].values
        kl_exp_nf = df_fs.loc[exp_mask & (~is_f), "kl_evol_struct"].values
        _, p_exp = mannwhitneyu(kl_exp_f, kl_exp_nf, alternative="greater")

        alpha_exp_f = df_fs.loc[exp_mask & is_f, "alpha_wt"].values
        alpha_core = df_fs.loc[df_fs["site_class"] == "Buried_Structural_Core", "alpha_wt"].values
        _, p_alpha = mannwhitneyu(alpha_core, alpha_exp_f, alternative="greater")

        out["FireProt_Site_Divergence"] = {
            "n_functional_sites": int(len(kl_func)),
            "n_core_sites": int(len(kl_core)),
            "mean_kl_functional": round(float(np.mean(kl_func)), 4),
            "mean_kl_core": round(float(np.mean(kl_core)), 4),
            "mannwhitney_p_func_gt_core": float(p_fc),
            "n_exposed_func_sites_rsa_ge_050": int(len(kl_exp_f)),
            "n_exposed_nonfunc_sites_rsa_ge_050": int(len(kl_exp_nf)),
            "mean_kl_exposed_func": round(float(np.mean(kl_exp_f)), 4),
            "mean_kl_exposed_nonfunc": round(float(np.mean(kl_exp_nf)), 4),
            "mannwhitney_p_exposed_func_gt_nonfunc": float(p_exp),
            "mean_alpha_exposed_func": round(float(np.mean(alpha_exp_f)), 4),
            "mean_alpha_core": round(float(np.mean(alpha_core)), 4),
            "mannwhitney_p_core_gt_exposed_func_alpha": float(p_alpha),
        }

    tp_sites_csv = res_dir / "tp53_domain_frustration.csv"
    if tp_sites_csv.exists():
        df_tp = pd.read_csv(tp_sites_csv)
        require_columns(df_tp, ["region_class", "kl_evol_struct", "alpha_mean"], tp_sites_csv)
        kl_f = df_tp.loc[df_tp["region_class"] == "Functional_DNA_Zn_Site", "kl_evol_struct"].values
        kl_c = df_tp.loc[df_tp["region_class"] == "Buried_Structural_Core", "kl_evol_struct"].values
        _, p_tp = mannwhitneyu(kl_f, kl_c, alternative="greater")
        a_f = df_tp.loc[df_tp["region_class"] == "Functional_DNA_Zn_Site", "alpha_mean"].values
        a_c = df_tp.loc[df_tp["region_class"] == "Buried_Structural_Core", "alpha_mean"].values
        _, p_tp_a = mannwhitneyu(a_c, a_f, alternative="greater")
        out["TP53_Domain_Divergence"] = {
            "n_functional_sites": int(len(kl_f)),
            "n_core_sites": int(len(kl_c)),
            "mean_kl_functional": round(float(np.mean(kl_f)), 4),
            "mean_kl_core": round(float(np.mean(kl_c)), 4),
            "mannwhitney_p_func_gt_core": float(p_tp),
            "mean_alpha_functional": round(float(np.mean(a_f)), 4),
            "mean_alpha_core": round(float(np.mean(a_c)), 4),
            "mannwhitney_p_core_gt_func_alpha": float(p_tp_a),
        }

    return out


def print_readable_summary(report: Dict[str, Any]) -> None:
    s4a = report["table_s4a_48_tests"]
    s4b = report["table_s4b_fireprot_5strata"]

    print("=" * 124)
    print("Supplementary Table S4a: Paired Protein-Cluster Bootstrap 95% CIs (2,000 draws, seed=2027) & 48-Test BH-FDR")
    print("=" * 124)
    hdr = (
        f"{'#':>2s} {'Comparator':31s} {'Set (K)':23s} "
        f"{'Delta_r [95% CI]':26s} {'Delta_RMSE [95% CI]':26s} "
        f"{'p1':>9s} {'q1(48)':>9s}"
    )
    print(hdr)
    print("-" * 124)
    for r in s4a["rows"]:
        dr_s = f"{r['delta_r']:+.4f} [{r['delta_r_ci95'][0]:+.4f},{r['delta_r_ci95'][1]:+.4f}]"
        drm_s = f"{r['delta_rmse']:+.4f} [{r['delta_rmse_ci95'][0]:+.4f},{r['delta_rmse_ci95'][1]:+.4f}]"
        hy_s = ""
        if r["delta_hyst"] is not None:
            hy_s = f" | dH={r['delta_hyst']:+.4f}[{r['delta_hyst_ci95'][0]:+.4f},{r['delta_hyst_ci95'][1]:+.4f}]"
        print(
            f"{r['row']:2d} {r['comparator']:31s} {r['benchmark']:23s} "
            f"{dr_s:26s} {drm_s:26s} "
            f"{r['wilcoxon']['p_greater_str']:>9s} {r['bh_fdr_global_48']['q_one_sided_str']:>9s}{hy_s}"
        )
    sm = s4a["summary"]
    print(
        f"\nTable S4a BH-FDR Summary (m=48): "
        f"one-sided raw p1<0.05: {sm['one_sided_raw_p_lt_005']}/48 -> BH q1<0.05: {sm['one_sided_bh48_q_lt_005']}/48 "
        f"(per-block: {sm['one_sided_per_block_q_lt_005']}/48); "
        f"two-sided raw p2<0.05: {sm['two_sided_raw_p_lt_005']}/48 -> BH q2<0.05: {sm['two_sided_bh48_q_lt_005']}/48"
    )

    print("\n" + "=" * 124)
    print("Supplementary Table S4b: Held-Out FireProt-HF 5-Stratum Cluster Bootstrap 95% CIs & Separate 10-Test BH-FDR")
    print("=" * 124)
    skeys = list(s4b["subsets"].keys())
    col_hdr = " ".join(
        f"{s4b['subsets'][k]['label']:>20s}" for k in skeys
    )
    print(f"{'Method / Contrast':24s} {col_hdr}")
    print("-" * 124)
    for mkey, mname in [
        ("thermostate", "ThermoState r"),
        ("spurs", "SPURS r"),
        ("thermompnn", "ThermoMPNN r"),
        ("proteindpo", "ProteinDPO r"),
        ("fampnn", "FAMPNN r"),
        ("esm2_3b_zeroshot", "ESM-2 3B ZS r"),
    ]:
        if not all(mkey in s4b["subsets"][k]["methods"] for k in skeys):
            continue
        vals = " ".join(
            f"{s4b['subsets'][k]['methods'][mkey]['r']:.3f}"
            f"[{s4b['subsets'][k]['methods'][mkey]['r_ci95'][0]:.3f},{s4b['subsets'][k]['methods'][mkey]['r_ci95'][1]:.3f}]".rjust(20)
            for k in skeys
        )
        print(f"{mname:24s} {vals}")
    print("-" * 124)
    for mkey, mname in [
        ("spurs", "Delta_r vs SPURS"),
        ("thermompnn", "Delta_r vs TMPNN"),
        ("proteindpo", "Delta_r vs ProteinDPO"),
        ("fampnn", "Delta_r vs FAMPNN"),
        ("esm2_3b_zeroshot", "Delta_r vs ESM-2 ZS"),
    ]:
        if not all(mkey in s4b["subsets"][k]["paired"] for k in skeys):
            continue
        vals = " ".join(
            f"{s4b['subsets'][k]['paired'][mkey]['delta_r']:+.3f}"
            f"[{s4b['subsets'][k]['paired'][mkey]['delta_r_ci95'][0]:+.3f},{s4b['subsets'][k]['paired'][mkey]['delta_r_ci95'][1]:+.3f}]".rjust(20)
            for k in skeys
        )
        print(f"{mname:24s} {vals}")
    print(
        f"\nTable S4b paired Delta_r 95% CIs excluding zero: {s4b['n_delta_r_ci95_excludes_zero']}/25"
    )
    print("Table S4b Separate 10-Test Calibrated Wilcoxon & BH-FDR (5 strata x {SPURS, ThermoMPNN}):")
    for rec in s4b["calibrated_10test_bh_fdr"]:
        print(
            f"  {rec['subset']:26s} vs {rec['comparator']:10s}: "
            f"p1={rec['p_one_sided']:.4f}, q1(10)={rec['q_bh_10_one_sided']:.4f} | "
            f"p2={rec['p_two_sided']:.4f}, q2(10)={rec['q_bh_10_two_sided']:.4f}"
        )

    site_checks = report.get("site_frustration_checks", {})
    if site_checks:
        print("\n" + "=" * 124)
        print("Evolutionary-Structural Divergence Site-Level Mann-Whitney Checks")
        print("=" * 124)
        print(json.dumps(site_checks, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only statistical audit reproducing Supplementary Table S4a (48-test BH-FDR) and Table S4b (10-test BH-FDR)."
    )
    parser.add_argument("--res_dir", type=Path, default=RES_DIR, help="Directory containing evaluation prediction CSVs/NPZ.")
    parser.add_argument("--n_boot", type=int, default=2000, help="Number of protein-cluster bootstrap replicates (default: 2000).")
    parser.add_argument("--seed", type=int, default=2027, help="Bootstrap RNG seed (default: 2027).")
    parser.add_argument("--json", action="store_true", help="Print complete JSON report to stdout instead of formatted tables.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save full JSON report (disabled by default).")
    args = parser.parse_args()

    res_dir = args.res_dir
    if not res_dir.exists():
        raise FileNotFoundError(f"Results directory not found at {res_dir}")

    report = {
        "protocol": {
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "bidirectional_wilcoxon_unit": "pair-averaged absolute error (669 pairs on S669; 342 pairs on Ssym)",
            "table_s4a_bh_family_size": 48,
            "table_s4b_bh_family_size": 10,
        },
        "table_s4a_48_tests": run_table_s4a_audit(res_dir, n_boot=args.n_boot, seed=args.seed),
        "table_s4b_fireprot_5strata": run_table_s4b_audit(res_dir, n_boot=args.n_boot, seed=args.seed),
        "site_frustration_checks": run_site_frustration_checks(res_dir),
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_readable_summary(report)


if __name__ == "__main__":
    main()
