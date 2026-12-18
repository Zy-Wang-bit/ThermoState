"""
Paired protein-cluster bootstrap confidence intervals (2,000 resamples, seed = 2027),
Wilcoxon signed-rank tests, and evolutionary-structural divergence Mann-Whitney tests
across Mega-Scale Test, FireProt-HF, Dual-3D S669, paired-crystal Ssym, and TP53.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, rankdata, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"


def safe_paired_wilcoxon(y_true: np.ndarray, p_full: np.ndarray, p_comp: np.ndarray) -> Dict[str, object]:
    """One-sided paired Wilcoxon signed-rank test on |e_comp| - |e_full| (H1: median > 0)."""
    d = np.abs(y_true - p_comp) - np.abs(y_true - p_full)
    d_nz = d[d != 0.0]
    n_nz = len(d_nz)
    if n_nz == 0:
        return {"n_nonzero": 0, "mean_abs_err_reduction": 0.0, "p_greater": 1.0, "p_str": "1.00e+00"}

    res = wilcoxon(d_nz, alternative="greater", method="approx")
    pval = float(res.pvalue)
    z_stat = getattr(res, "zstatistic", None)
    if z_stat is None or math.isnan(float(z_stat)):
        ranks = rankdata(np.abs(d_nz))
        w_plus = float(np.sum(ranks[d_nz > 0]))
        mean_w = n_nz * (n_nz + 1.0) / 4.0
        _, counts = np.unique(np.abs(d_nz), return_counts=True)
        tie_term = float(np.sum(counts ** 3 - counts)) / 48.0
        var_w = n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0 - tie_term
        z_val = (w_plus - mean_w - 0.5) / max(math.sqrt(var_w), 1e-12)
    else:
        z_val = float(z_stat)

    log10_p = float(norm.logsf(z_val) / math.log(10.0))
    if pval <= 1e-300:
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        p_str = f"{mant:.2f}e{exp10:+d}"
    else:
        p_str = f"{pval:.3e}"
    return {
        "n_nonzero": int(n_nz),
        "mean_abs_err_reduction": round(float(np.mean(d)), 6),
        "p_greater": pval,
        "p_str": p_str,
    }


def unidirectional_cluster_bootstrap_ci(
    y_true: np.ndarray,
    p_full: np.ndarray,
    p_comp: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, float]:
    """2,000-replicate paired wild-type protein-cluster bootstrap 95% CI on unidirectional benchmarks."""
    rng = np.random.default_rng(seed)
    uniq_c, inv = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    r_f0 = float(np.corrcoef(y_true, p_full)[0, 1])
    r_c0 = float(np.corrcoef(y_true, p_comp)[0, 1])
    rm_f0 = float(np.sqrt(np.mean((y_true - p_full) ** 2)))
    rm_c0 = float(np.sqrt(np.mean((y_true - p_comp) ** 2)))

    dr_list, drm_list = [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_to_idx[c] for c in sampled])
        yt, pf, pc = y_true[idx], p_full[idx], p_comp[idx]
        if np.std(yt) < 1e-8 or np.std(pf) < 1e-8 or np.std(pc) < 1e-8:
            continue
        dr_list.append(float(np.corrcoef(yt, pf)[0, 1] - np.corrcoef(yt, pc)[0, 1]))
        drm_list.append(float(np.sqrt(np.mean((yt - pf) ** 2)) - np.sqrt(np.mean((yt - pc) ** 2))))

    dr_arr = np.array(dr_list)
    drm_arr = np.array(drm_list)
    return {
        "n_clusters": int(n_c),
        "delta_r": round(r_f0 - r_c0, 5),
        "delta_r_ci95_low": round(float(np.percentile(dr_arr, 2.5)), 5),
        "delta_r_ci95_high": round(float(np.percentile(dr_arr, 97.5)), 5),
        "delta_rmse": round(rm_f0 - rm_c0, 5),
        "delta_rmse_ci95_low": round(float(np.percentile(drm_arr, 2.5)), 5),
        "delta_rmse_ci95_high": round(float(np.percentile(drm_arr, 97.5)), 5),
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
) -> Dict[str, float]:
    """2,000-replicate paired protein-cluster bootstrap 95% CI preserving forward/reverse pairing."""
    rng = np.random.default_rng(seed)
    uniq_c, inv = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    def _stats(yd, yi, pd_v, pi_v):
        rmean = 0.5 * (float(np.corrcoef(yd, pd_v)[0, 1]) + float(np.corrcoef(yi, pi_v)[0, 1]))
        rmse_m = 0.5 * (float(np.sqrt(np.mean((yd - pd_v) ** 2))) + float(np.sqrt(np.mean((yi - pi_v) ** 2))))
        hyst = float(np.mean(np.abs(pd_v + pi_v)))
        return rmean, rmse_m, hyst

    rf0, rmf0, hf0 = _stats(y_dir, y_inv, pf_dir, pf_inv)
    rc0, rmc0, hc0 = _stats(y_dir, y_inv, pc_dir, pc_inv)

    dr_l, drm_l, dh_l = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_to_idx[c] for c in sampled])
        if (
            np.std(y_dir[idx]) < 1e-8
            or np.std(pf_dir[idx]) < 1e-8
            or np.std(pc_dir[idx]) < 1e-8
            or np.std(pf_inv[idx]) < 1e-8
            or np.std(pc_inv[idx]) < 1e-8
        ):
            continue
        rf, rmf, hf = _stats(y_dir[idx], y_inv[idx], pf_dir[idx], pf_inv[idx])
        rc, rmc, hc = _stats(y_dir[idx], y_inv[idx], pc_dir[idx], pc_inv[idx])
        dr_l.append(rf - rc)
        drm_l.append(rmf - rmc)
        dh_l.append(hf - hc)

    dr_a, drm_a, dh_a = np.array(dr_l), np.array(drm_l), np.array(dh_l)
    return {
        "n_clusters": int(n_c),
        "delta_r_mean": round(rf0 - rc0, 5),
        "delta_r_mean_ci95_low": round(float(np.percentile(dr_a, 2.5)), 5),
        "delta_r_mean_ci95_high": round(float(np.percentile(dr_a, 97.5)), 5),
        "delta_rmse_mean": round(rmf0 - rmc0, 5),
        "delta_rmse_mean_ci95_low": round(float(np.percentile(drm_a, 2.5)), 5),
        "delta_rmse_mean_ci95_high": round(float(np.percentile(drm_a, 97.5)), 5),
        "delta_hyst": round(hf0 - hc0, 5),
        "delta_hyst_ci95_low": round(float(np.percentile(dh_a, 2.5)), 5),
        "delta_hyst_ci95_high": round(float(np.percentile(dh_a, 97.5)), 5),
    }


def main() -> None:
    if not RES_DIR.exists():
        print(f"Results directory not found at {RES_DIR}")
        return

    report: Dict[str, object] = {}

    s669_csv = RES_DIR / "preds_thermostate_s669_dual3d.csv"
    if s669_csv.exists():
        df_s = pd.read_csv(s669_csv)
        yd, yi = df_s["ddG"].values, -df_s["ddG"].values
        cid = df_s["prot_id"].values
        for comp, col_d, col_i in [
            ("SPURS", "spurs_dir", "spurs_inv"),
            ("ThermoMPNN", "thermompnn_dir", "thermompnn_inv"),
        ]:
            if col_d in df_s.columns and col_i in df_s.columns:
                ci = bidirectional_paired_cluster_bootstrap_ci(
                    yd, yi, df_s["ddG_pred_dir"].values, df_s["ddG_pred_inv"].values,
                    df_s[col_d].values, df_s[col_i].values, cid,
                )
                wx = safe_paired_wilcoxon(
                    np.concatenate([yd, yi]),
                    np.concatenate([df_s["ddG_pred_dir"].values, df_s["ddG_pred_inv"].values]),
                    np.concatenate([df_s[col_d].values, df_s[col_i].values]),
                )
                report[f"S669_Dual3D_vs_{comp}"] = {**ci, "wilcoxon_p": wx["p_str"]}

    ssym_csv = RES_DIR / "preds_thermostate_ssym_dual.csv"
    if ssym_csv.exists():
        df_ss = pd.read_csv(ssym_csv)
        yd = df_ss["ddG_dir"].values if "ddG_dir" in df_ss.columns else df_ss["ddG"].values
        yi = df_ss["ddG_inv"].values if "ddG_inv" in df_ss.columns else -yd
        cid = df_ss["prot_id_dir"].values if "prot_id_dir" in df_ss.columns else df_ss["prot_id"].values
        if "spurs_dir" in df_ss.columns and "spurs_inv" in df_ss.columns:
            ci = bidirectional_paired_cluster_bootstrap_ci(
                yd, yi, df_ss["ddG_pred_dir"].values, df_ss["ddG_pred_inv"].values,
                df_ss["spurs_dir"].values, df_ss["spurs_inv"].values, cid,
            )
            wx = safe_paired_wilcoxon(
                np.concatenate([yd, yi]),
                np.concatenate([df_ss["ddG_pred_dir"].values, df_ss["ddG_pred_inv"].values]),
                np.concatenate([df_ss["spurs_dir"].values, df_ss["spurs_inv"].values]),
            )
            report["Ssym_Dual_vs_SPURS"] = {**ci, "wilcoxon_p": wx["p_str"]}

    fp_sites_csv = RES_DIR / "fireprot_site_frustration.csv"
    if fp_sites_csv.exists():
        df_fs = pd.read_csv(fp_sites_csv)
        kl_func = df_fs.loc[df_fs["site_class"] == "Functional_Catalytic_Ligand_Site", "kl_evol_struct"].values
        kl_core = df_fs.loc[df_fs["site_class"] == "Buried_Structural_Core", "kl_evol_struct"].values
        _, p_mw = mannwhitneyu(kl_func, kl_core, alternative="greater")
        report["FireProt_Site_Divergence"] = {
            "n_functional_sites": int(len(kl_func)),
            "n_core_sites": int(len(kl_core)),
            "mean_kl_functional": round(float(np.mean(kl_func)), 4),
            "mean_kl_core": round(float(np.mean(kl_core)), 4),
            "mannwhitney_p_func_gt_core": float(p_mw),
        }

    tp_sites_csv = RES_DIR / "tp53_domain_frustration.csv"
    if tp_sites_csv.exists():
        df_tp = pd.read_csv(tp_sites_csv)
        kl_f = df_tp.loc[df_tp["region_class"] == "Functional_DNA_Zn_Site", "kl_evol_struct"].values
        kl_c = df_tp.loc[df_tp["region_class"] == "Buried_Structural_Core", "kl_evol_struct"].values
        _, p_tp = mannwhitneyu(kl_f, kl_c, alternative="greater")
        report["TP53_Domain_Divergence"] = {
            "mean_kl_functional": round(float(np.mean(kl_f)), 4),
            "mean_kl_core": round(float(np.mean(kl_c)), 4),
            "mannwhitney_p_func_gt_core": float(p_tp),
        }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
