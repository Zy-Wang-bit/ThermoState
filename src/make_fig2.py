"""
Figure 2 generator for ThermoState.

Generates `figures/fig2_benchmarks_and_cycles.{pdf,png}`:
  - Panel a: Held-out Mega-Scale blind test scatter (N = 28,172)
  - Panel b: Experimental dual-crystal reversibility on Ssym (N = 342)
  - Panel c: Single-backbone 2-state & 3-state cycle audit on S669
  - Panel d: Local backbone RMSD vs. dual-crystal reversibility error on Ssym
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

C_PRIMARY = "#1D5FA7"
C_TEAL = "#0E8A72"
C_ACCENT = "#D95F02"
C_PURPLE = "#7B3F9E"
C_RED = "#C62828"
C_GRAY = "#73808C"


def _apply_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.8,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_fig2_benchmarks_and_cycles() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_rcparams()

    summ = json.loads((RES_DIR / "thermostate_complete_summary.json").read_text())
    ext = json.loads((RES_DIR / "external_baselines_reference.json").read_text())
    b26 = json.loads((RES_DIR / "baselines_2025_2026_summary.json").read_text())

    ts_full = summ["blind_5fold"]["full"]
    ts_pair = summ["blind_5fold"]["pairwise_antisym"]
    ts_uncon = summ["blind_5fold"]["unconstrained_mlp"]
    tm_cyc = ext["thermompnn_cycle_audit_s669"]
    spurs_ss = b26["SPURS_2025_NatCommun"]["ssym_dual_crystal"]

    fig = plt.figure(figsize=(12.4, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.25)

    ax_a = fig.add_subplot(gs[0, 0])
    df_mega_p = pd.read_csv(RES_DIR / "preds_thermostate_mega_test.csv")
    y_t_m = df_mega_p["ddG"].values
    y_p_m = df_mega_p["ddG_pred"].values
    rng = np.random.default_rng(42)
    sub_i = rng.choice(len(y_t_m), size=min(5500, len(y_t_m)), replace=False)
    xy = np.vstack([y_t_m[sub_i], y_p_m[sub_i]])
    z = gaussian_kde(xy)(xy)
    ord_i = z.argsort()
    ax_a.scatter(
        y_t_m[sub_i][ord_i],
        y_p_m[sub_i][ord_i],
        c=z[ord_i],
        s=7,
        cmap="Blues",
        alpha=0.82,
        rasterized=True,
    )
    lims_m = [-3.2, 6.2]
    ax_a.plot(lims_m, lims_m, "--", color="#566573", lw=1.0, label="$y = x$")
    m_s, b_s = np.polyfit(y_t_m, y_p_m, 1)
    xs_m = np.linspace(lims_m[0], lims_m[1], 100)
    fit_sign = "+" if b_s >= 0 else "-"
    fit_label = f"$y = {m_s:.2f}x {fit_sign} {abs(b_s):.2f}$"
    ax_a.plot(xs_m, m_s * xs_m + b_s, "-", color=C_RED, lw=1.3, label=fit_label)
    ax_a.set_xlim(lims_m)
    ax_a.set_ylim(lims_m)

    n_mega_str = f"{len(y_t_m):,}".replace(",", "{,}")
    pcc = ts_full["mega_test"]["pcc"]
    spearman = ts_full["mega_test"]["spearman"]
    rmse = ts_full["mega_test"]["rmse"]
    ax_a.text(0.04, 0.95, f"Mega-Scale ($N = {n_mega_str}$)", transform=ax_a.transAxes, va="top", ha="left", fontsize=8.3, fontweight="bold", color="#111111")
    ax_a.text(0.04, 0.89, f"$r = {pcc:.3f},\\ \\rho = {spearman:.3f},\\ \\mathrm{{RMSE}} = {rmse:.2f}$ kcal/mol", transform=ax_a.transAxes, va="top", ha="left", fontsize=7.9, color="#111111")
    ax_a.set_xlabel("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    ax_a.set_ylabel("Predicted $\\Delta\\Delta G$ (kcal/mol)")
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.5)

    ax_b = fig.add_subplot(gs[0, 1])
    df_ss_dual = pd.read_csv(RES_DIR / "preds_thermostate_ssym_dual.csv")
    hyst_ts = ts_full["ssym_dual"]["hyst"]
    hyst_sp = spurs_ss["mae_hysteresis"]
    sc_sp = ax_b.scatter(df_ss_dual["spurs_dir"], df_ss_dual["spurs_inv"], s=19, color=C_ACCENT, alpha=0.46, label=f"SPURS ($\\langle|\\delta|\\rangle = {hyst_sp:.2f}$)")
    sc_ts = ax_b.scatter(df_ss_dual["ddG_pred_dir"], df_ss_dual["ddG_pred_inv"], s=21, color=C_PRIMARY, alpha=0.82, label=f"ThermoState ($\\langle|\\delta|\\rangle = {hyst_ts:.2f}$)")
    lims_sym = [-3.4, 5.2]
    (ln_id,) = ax_b.plot(lims_sym, [-lims_sym[0], -lims_sym[1]], "--", color=C_RED, lw=1.35, label="$y = -x$")
    ax_b.set_xlim(lims_sym)
    ax_b.set_ylim([-5.2, 3.6])
    ax_b.text(0.04, 0.08, f"Ssym ($N = {len(df_ss_dual):,}$)", transform=ax_b.transAxes, va="bottom", ha="left", fontsize=8.3, fontweight="bold", color="#111111")
    ax_b.set_xlabel("Direct $\\Delta\\Delta G$, WT crystal (kcal/mol)")
    ax_b.set_ylabel("Inverse $\\Delta\\Delta G$, mutant crystal (kcal/mol)")
    ax_b.legend(handles=[sc_ts, sc_sp, ln_id], labels=[sc_ts.get_label(), sc_sp.get_label(), ln_id.get_label()], loc="upper right", frameon=False, fontsize=7.3)

    ax_c = fig.add_subplot(gs[1, 0])
    janus_cyc = b26["JanusDDG_2026_CommunBiol"]["cycle_audit_s669"]
    spurs_cyc = b26["SPURS_2025_NatCommun"]["cycle_audit_s669"]
    uncon_cyc = ts_uncon["s669_single_bb"]
    pair_cyc = ts_pair["s669_single_bb"]
    ts_cyc = ts_full["s669_single_bb"]
    floor = 1e-8
    cyc_labels = ["ThermoMPNN", "SPURS", "JanusDDG", "Unconstr.\nMLP", "Unprojected\nPairwise", "ThermoState"]
    pair_mae = [
        max(tm_cyc["pairwise_antisym_mae"], floor),
        max(spurs_cyc["pairwise_antisym_mae"], floor),
        max(janus_cyc["pairwise_antisym_mae"], floor),
        max(uncon_cyc["hyst"], floor),
        max(pair_cyc["hyst"], floor),
        max(ts_cyc["hyst"], floor),
    ]
    cyc3_mae = [
        max(tm_cyc["cycle3_closure_mae"], floor),
        max(spurs_cyc["cycle3_closure_mae"], floor),
        max(janus_cyc["cycle3_closure_mae"], floor),
        max(uncon_cyc["cycle3_mean_fp64"], floor),
        max(pair_cyc["cycle3_mean_fp64"], floor),
        max(ts_cyc["cycle3_mean_fp64"], floor),
    ]
    cyc3_max = [
        max(tm_cyc["cycle3_closure_max"], floor),
        max(spurs_cyc["cycle3_closure_max"], floor),
        max(janus_cyc["cycle3_closure_max"], floor),
        max(uncon_cyc["cycle3_max_fp64"], floor),
        max(pair_cyc["cycle3_max_fp64"], floor),
        max(ts_cyc["cycle3_max_fp64"], floor),
    ]
    xc = np.arange(len(cyc_labels))
    b_2s = ax_c.bar(xc - 0.18, pair_mae, width=0.34, color=C_TEAL, label="2-state MAE")
    b_3s = ax_c.bar(xc + 0.18, cyc3_mae, width=0.34, color=C_PURPLE, label="3-state MAE")
    sc_max = ax_c.scatter(xc + 0.18, cyc3_max, marker="^", s=34, facecolor="white", edgecolor=C_RED, lw=1.25, zorder=5, label="3-state max")
    ln_fl = ax_c.axhline(floor, ls=":", color=C_GRAY, lw=0.95, label="Display floor ($10^{-8}$)")
    ax_c.annotate(
        f"{cyc3_max[4]:.2f}",
        xy=(4.18, cyc3_max[4]),
        xytext=(4.18, 2.6),
        fontsize=6.8,
        fontweight="bold",
        color=C_RED,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8, shrinkA=1, shrinkB=2),
    )
    fp64_val = ts_cyc["cycle3_max_fp64"]
    fp64_exp = int(np.floor(np.log10(fp64_val)))
    fp64_mant = fp64_val / (10.0 ** fp64_exp)
    ax_c.annotate(
        f"FP64:\n${fp64_mant:.1f}{{\\times}}10^{{{fp64_exp}}}$",
        xy=(5.18, floor),
        xytext=(5.02, 2.2e-6),
        fontsize=6.6,
        fontweight="bold",
        color=C_PRIMARY,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8, shrinkA=1, shrinkB=2),
    )
    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-9, 250.0)
    ax_c.set_yticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 10.0])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cyc_labels, fontsize=7.2)
    ax_c.set_ylabel("S669 cycle violation (kcal/mol)")
    ax_c.legend(
        handles=[b_2s, b_3s, sc_max, ln_fl],
        labels=[b_2s.get_label(), b_3s.get_label(), sc_max.get_label(), ln_fl.get_label()],
        loc="upper right",
        ncol=2,
        frameon=False,
        fontsize=6.9,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    ax_d = fig.add_subplot(gs[1, 1])
    kabsch_m = summ["ssym_kabsch_and_strain_mechanisms"]
    bin_labels = ["Rigid\n($\\leq 0.12$)", "Mild\n($0.12$–$0.18$)", "Moderate\n($0.18$–$0.28$)", "Rearranged\n($>0.28$)"]
    df_ss_dual["RMSD_Bin"] = pd.cut(df_ss_dual["exp_local_rmsd_10A"], bins=[-0.01, 0.12, 0.18, 0.28, 3.0], labels=bin_labels)
    box_groups = [df_ss_dual.loc[df_ss_dual["RMSD_Bin"] == lb, "hysteresis_abs"].dropna().values for lb in bin_labels]
    bp = ax_d.boxplot(
        box_groups,
        positions=np.arange(len(bin_labels)),
        widths=0.48,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="#17202A", linewidth=1.5),
        whiskerprops=dict(color="#2C3E50", linewidth=1.0),
        capprops=dict(color="#2C3E50", linewidth=1.0),
    )
    for patch, fc in zip(bp["boxes"], ["#CCE3FD", "#84B9F3", "#338CED", C_PRIMARY]):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#2C3E50")
        patch.set_linewidth(1.0)
        patch.set_alpha(0.9)
    means_h = [float(np.mean(g)) for g in box_groups]
    ax_d.scatter(np.arange(len(bin_labels)), means_h, color="white", edgecolor="#191919", s=34, zorder=5, label="Bin mean $|\\delta|$")
    for idx_g, grp_v in enumerate(box_groups):
        ax_d.text(idx_g, np.quantile(grp_v, 0.75) + 0.04, f"$n={len(grp_v)}$", ha="center", va="bottom", fontsize=6.8, color="#2C3E50")

    rho_h = kabsch_m["spearman_rmsd_vs_hysteresis"]
    p_h = kabsch_m["p_rmsd_vs_hysteresis"]
    p_h_exp = int(np.floor(np.log10(p_h)))
    p_h_mant = p_h / (10.0 ** p_h_exp)
    ax_d.text(0.04, 0.95, f"Ssym ($N = {len(df_ss_dual):,}$)", transform=ax_d.transAxes, va="top", ha="left", fontsize=8.3, fontweight="bold", color="#111111")
    ax_d.text(0.04, 0.89, f"Spearman $\\rho = {rho_h:.3f}\\ (p = {p_h_mant:.1f}{{\\times}}10^{{{p_h_exp}}})$", transform=ax_d.transAxes, va="top", ha="left", fontsize=7.9, color="#111111")
    ax_d.set_xticks(np.arange(len(bin_labels)))
    ax_d.set_xticklabels(bin_labels)
    ax_d.set_ylim(0, 2.2)
    ax_d.set_xlabel("Local backbone RMSD (Å)")
    ax_d.set_ylabel("Dual-crystal reversibility error $|\\delta|$ (kcal/mol)")
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), frameon=False, fontsize=7.3)

    fig.canvas.draw()
    x0 = min(ax_a.get_position().x0, ax_c.get_position().x0) - 0.055
    x1 = min(ax_b.get_position().x0, ax_d.get_position().x0) - 0.055
    y0 = max(ax_a.get_position().y1, ax_b.get_position().y1) + 0.012
    y1 = max(ax_c.get_position().y1, ax_d.get_position().y1) + 0.012
    letter_kw = dict(fontsize=12, fontweight="bold", color="#111111", ha="left", va="bottom")
    fig.text(x0, y0, "a", **letter_kw)
    fig.text(x1, y0, "b", **letter_kw)
    fig.text(x0, y1, "c", **letter_kw)
    fig.text(x1, y1, "d", **letter_kw)

    save_kwargs = dict(dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(FIG_DIR / "fig2_benchmarks_and_cycles.pdf", **save_kwargs)
    fig.savefig(FIG_DIR / "fig2_benchmarks_and_cycles.png", **save_kwargs)
    plt.close(fig)
    print("Saved fig2_benchmarks_and_cycles.pdf and fig2_benchmarks_and_cycles.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 2 (benchmarks & thermodynamic cycles) in figures/.")
    parser.parse_args()
    make_fig2_benchmarks_and_cycles()
