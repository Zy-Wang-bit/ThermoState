"""
Figure 3 generator for ThermoState.

Generates `figures/fig3_frustration_and_tp53.{pdf,png}`:
  - Panel a: Held-out FireProt-HF site divergence (70 proteins, 928 sites)
  - Panel b: 3D evolutionary-structural divergence spectrum on TP53 (PDB: 2OCJ, PyMOL render)
  - Panel c: TP53 experimental vs. predicted stability changes (N = 42)
  - Panel d: Single-pass conservative saturation mutagenesis landscape (TP53 215-285)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

ALPHABET_20 = list("ACDEFGHIKLMNPQRSTVWY")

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

C_PRIMARY = "#1D5FA7"
C_TEAL = "#0E8A72"
C_RED = "#C62828"
C_GRAY = "#73808C"


def _fmt_sci_p(p: float) -> str:
    if p <= 0:
        return "0"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    if round(mant, 1) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.1f}{{\\times}}10^{{{exp}}}"


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", **save_kwargs)
    fig.savefig(FIG_DIR / f"{stem}.png", **save_kwargs)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def make_fig3_frustration_and_tp53() -> None:
    summ = json.loads((RES_DIR / "thermostate_complete_summary.json").read_text())
    df_fp_sites = pd.read_csv(RES_DIR / "fireprot_site_frustration.csv")
    df_42 = pd.read_csv(RES_DIR / "tp53_42muts_comparison.csv")
    ssm = np.load(RES_DIR / "tp53_2ocj_ssm_landscape.npz", allow_pickle=True)

    fp_stats = summ["fireprot_site_frustration_stats"]
    tp_stats = summ["engineering_and_invariance_audit"]["tp53_functional_vs_core_frustration"]
    b5 = summ["blind_5fold"]

    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.25)

    # ---------------- Panel a (untouched) ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    cls_order = [
        ("Buried_Structural_Core", f"Buried core\n($n = {fp_stats['n_core_sites']}$)", C_PRIMARY),
        ("Solvent_Exposed_Surface", f"Exposed surface\n($n = {fp_stats['n_surface_sites']}$)", C_TEAL),
        ("Functional_Catalytic_Ligand_Site", f"Functional site\n($n = {fp_stats['n_functional_sites']}$)", C_RED),
    ]
    data_fp = [
        df_fp_sites.loc[df_fp_sites["site_class"] == k, "kl_evol_struct"].values
        for k, _, _ in cls_order
    ]
    bp_a = ax_a.boxplot(
        data_fp,
        positions=[0, 1, 2],
        widths=0.48,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="#191919", lw=1.5),
        whiskerprops=dict(color="#2C3E50", lw=1.0),
        capprops=dict(color="#2C3E50", lw=1.0),
    )
    for patch, (_, _, col_c) in zip(bp_a["boxes"], cls_order):
        patch.set_facecolor(col_c)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#191919")

    means_fp = [float(np.mean(v)) for v in data_fp]
    ax_a.scatter(
        [0, 1, 2],
        means_fp,
        color="white",
        edgecolor="#191919",
        s=38,
        zorder=5,
        label="Class mean $\\bar{D}_{\\mathrm{KL}}$",
    )
    for idx_m, mv in enumerate(means_fp):
        ax_a.text(
            idx_m,
            mv + 0.11,
            f"{mv:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#191919",
        )

    p_fc = fp_stats["mannwhitney_p_kl_func_gt_core"]
    ax_a.text(
        0.04,
        0.95,
        f"FireProt-HF (70 proteins, {fp_stats['n_unique_mutated_sites']} sites)",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#191919",
    )
    ax_a.text(
        0.04,
        0.895,
        f"Functional vs. core: $p = {_fmt_sci_p(p_fc)}$",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color="#191919",
    )
    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels([lbl for _, lbl, _ in cls_order], fontsize=7.7)
    ax_a.set_ylim(0, 4.15)
    ax_a.set_ylabel("Evol.–struct. divergence $D_{\\mathrm{KL}}$ (nats)")
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.84),
        frameon=False,
        fontsize=7.3,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    # ---------------- Panel b (PyMOL 3D render + unscaled physical D_KL) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    pymol_dir = RES_DIR / "pymol_renders"
    img_path = pymol_dir / "fig3b_2ocj_chainA_divergence.png"
    coords_meta = json.loads((pymol_dir / "fig3b_2ocj_chainA_coords.json").read_text())
    im_raw = np.array(Image.open(img_path).convert("RGB"))
    H_raw, W_raw = im_raw.shape[:2]

    # Crop tight around non-white protein bounding box with clean margin for labels and header
    non_white = (im_raw < 250).any(axis=-1)
    ys_nw, xs_nw = np.where(non_white)
    pad_l, pad_r = 250, 300
    pad_t, pad_b = 310, 70
    x0_c = max(0, int(xs_nw.min()) - pad_l)
    x1_c = min(W_raw, int(xs_nw.max()) + pad_r)
    raw_y0 = int(ys_nw.min()) - pad_t
    top_pad_extra = max(0, -raw_y0)
    y0_c = max(0, raw_y0)
    y1_c = min(H_raw, int(ys_nw.max()) + pad_b)
    im_crop = im_raw[y0_c:y1_c, x0_c:x1_c]
    if top_pad_extra > 0:
        im_crop = np.pad(im_crop, ((top_pad_extra, 0), (0, 0), (0, 0)), constant_values=255)
    h_c, w_c = im_crop.shape[:2]

    ax_b.imshow(im_crop, interpolation="lanczos")
    ax_b.set_xlim(0, w_c)
    ax_b.set_ylim(h_c, 0)

    # Place callouts in clean exterior whitespace (data coordinates in cropped image)
    # Left/bottom-left margin for structural sites; right/bottom-right margin for functional sites
    res_proj = coords_meta["residues"]
    y_shift = top_pad_extra - y0_c
    exterior_callouts = [
        ("220", "Y220", (95, float(res_proj["220"]["py"]) + y_shift - 65), "right", C_PRIMARY),
        ("143", "V143", (145, float(res_proj["143"]["py"]) + y_shift + 95), "right", C_PRIMARY),
        ("ZN", "$\\mathrm{Zn}^{2+}$", (w_c - 105, float(res_proj["ZN"]["py"]) + y_shift - 55), "left", "#B9770E"),
        ("242", "C242", (w_c - 105, float(res_proj["242"]["py"]) + y_shift - 18), "left", C_RED),
        ("239", "N239", (w_c - 105, float(res_proj["239"]["py"]) + y_shift + 42), "left", C_RED),
        ("248", "R248", (w_c - 105, float(res_proj["248"]["py"]) + y_shift + 95), "left", C_RED),
        ("273", "R273", (float(res_proj["273"]["px"]) - x0_c - 175, h_c - 55), "right", C_RED),
    ]
    for key_id, lbl_txt, (tx, ty), ha_align, c_line in exterior_callouts:
        px = float(res_proj[key_id]["px"]) - x0_c
        py = float(res_proj[key_id]["py"]) + y_shift
        ax_b.annotate(
            lbl_txt,
            xy=(px, py),
            xytext=(tx, ty),
            xycoords="data",
            textcoords="data",
            ha=ha_align,
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#191919",
            zorder=11,
            arrowprops=dict(arrowstyle="-", color=c_line, lw=0.85, shrinkA=2.0, shrinkB=3.0),
        )

    ax_b.text(
        0.02,
        0.98,
        "TP53 core domain (PDB: 2OCJ)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#191919",
        zorder=12,
    )
    ax_b.text(
        0.02,
        0.905,
        f"DNA/$\\mathrm{{Zn}}^{{2+}}$ vs. core $\\bar{{D}}_{{\\mathrm{{KL}}}}$: "
        f"${tp_stats['mean_kl_functional']:.2f}$ vs. ${tp_stats['mean_kl_buried_core']:.2f}$ nats "
        f"($p = {_fmt_sci_p(tp_stats['mannwhitney_p_kl_func_gt_core'])}$)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color="#191919",
        zorder=12,
    )

    cmap_frust = mcolors.LinearSegmentedColormap.from_list(
        "pymol_cw",
        [
            (0.165, 0.345, 0.725),
            (0.490, 0.675, 0.945),
            (0.935, 0.935, 0.935),
            (0.945, 0.525, 0.415),
            (0.750, 0.090, 0.165),
        ],
    )
    norm_frust = mcolors.Normalize(vmin=0.0, vmax=4.3)
    sm = cm.ScalarMappable(cmap=cmap_frust, norm=norm_frust)
    sm.set_array([])
    cbar_b = fig.colorbar(
        sm,
        ax=ax_b,
        orientation="horizontal",
        fraction=0.052,
        pad=0.02,
        aspect=28,
        ticks=[0.0, 1.0, 2.0, 3.0, 4.0],
    )
    cbar_b.set_label("Evol.–struct. divergence $D_{\\mathrm{KL}}$ (nats)", fontsize=7.8)
    ax_b.axis("off")

    # ---------------- Panel c (OLS linear fit + clean Pearson r badge) ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    pcc_ts = b5["full"]["tp53"]["pcc"]
    rmse_ts = b5["full"]["tp53"]["rmse"]
    n_tp53 = int(b5["full"]["tp53"]["n"])

    class_colors = {
        "Functional_DNA_Zn_Site": C_RED,
        "Buried_Structural_Core": C_PRIMARY,
        "Solvent_Exposed_Surface": C_TEAL,
    }
    class_labels = {
        "Solvent_Exposed_Surface": "Exposed surface",
        "Buried_Structural_Core": "Buried core",
        "Functional_DNA_Zn_Site": "DNA / $\\mathrm{Zn}^{2+}$ site",
    }

    xlim_tp = [-1.9, 5.3]
    ylim_tp = [-1.45, 3.35]
    m_tp, b_tp = np.polyfit(df_42["ddG"].values, df_42["ddG_pred"].values, 1)
    xs_tp = np.linspace(xlim_tp[0], xlim_tp[1], 100)
    ax_c.plot(xs_tp, m_tp * xs_tp + b_tp, "-", color="#2C3E50", lw=1.35, zorder=2)

    for cls_k in ("Solvent_Exposed_Surface", "Buried_Structural_Core", "Functional_DNA_Zn_Site"):
        grp = df_42[df_42["region_class"] == cls_k]
        ax_c.scatter(
            grp["ddG"],
            grp["ddG_pred"],
            s=36,
            color=class_colors[cls_k],
            alpha=0.88,
            zorder=3,
            label=class_labels[cls_k],
        )

    offsets_tp = {
        "L145Q": (-28, 6),
        "P151S": (7, 8),
        "I195T": (-16, 12),
        "V143A": (-30, 10),
        "Y220C": (14, 7),
        "R175H": (-42, -1),
        "C242S": (-36, -16),
        "R273H": (10, -9),
        "R248Q": (10, -4),
        "N239Y": (10, -4),
    }
    for _, row in df_42.iterrows():
        lbl_mut = str(row["mut_pdb"])
        if lbl_mut not in offsets_tp:
            continue
        ox, oy = offsets_tp[lbl_mut]
        ax_c.annotate(
            lbl_mut,
            (row["ddG"], row["ddG_pred"]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold",
            color="#191919",
            zorder=4,
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.6, shrinkA=0, shrinkB=2),
        )

    ax_c.set_xlim(xlim_tp)
    ax_c.set_ylim(ylim_tp)
    ax_c.text(
        0.04,
        0.95,
        f"TP53 ($N = {n_tp53}$)",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color="#191919",
    )
    ax_c.text(
        0.04,
        0.89,
        f"$r = {pcc_ts:.3f}$",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        color="#191919",
    )
    ax_c.text(
        0.04,
        0.83,
        f"RMSE = ${rmse_ts:.2f}$ kcal/mol",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        color="#191919",
    )
    ax_c.set_xlabel("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    ax_c.set_ylabel("Predicted $\\Delta\\Delta G$ (kcal/mol)")
    ax_c.legend(loc="lower right", frameon=False, fontsize=7.3)

    # ---------------- Panel d (untouched) ----------------
    ax_d = fig.add_subplot(gs[1, 1])
    res_nums = np.array([int(x) for x in ssm["res_ids"]])
    wt_seq = [str(x) for x in ssm["seq"]]
    proj_M = ssm["proj_M"]
    ssm_ddg = np.zeros((len(res_nums), 20), dtype=np.float64)
    for i_pos, wt_aa in enumerate(wt_seq):
        wt_idx = ALPHABET_20.index(wt_aa)
        ssm_ddg[i_pos, :] = proj_M[i_pos, wt_idx, :]

    win_mask = (res_nums >= 215) & (res_nums <= 285)
    sub_mat = ssm_ddg[win_mask].T
    sub_rnums = res_nums[win_mask]

    div_norm = mcolors.TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=3.8)
    im = ax_d.imshow(sub_mat, aspect="auto", cmap="RdBu_r", norm=div_norm, interpolation="nearest")
    ax_d.set_yticks(np.arange(20))
    ax_d.set_yticklabels(ALPHABET_20, fontsize=7.0)
    tick_pos = [i for i, rn in enumerate(sub_rnums) if rn in (220, 232, 242, 248, 258, 273, 282)]
    ax_d.set_xticks(tick_pos)
    ax_d.set_xticklabels([str(sub_rnums[i]) for i in tick_pos])
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.044, pad=0.03)
    cbar.set_label("Predicted $\\Delta\\Delta G$ (kcal/mol)", fontsize=8.0)
    ax_d.set_xlabel("TP53 residue position")
    ax_d.set_ylabel("Mutant amino acid")

    fig.canvas.draw()
    x0 = min(ax_a.get_position().x0, ax_c.get_position().x0) - 0.055
    x1 = ax_d.get_position().x0 - 0.055
    y0 = ax_a.get_position().y1 + 0.012
    y1 = max(ax_c.get_position().y1, ax_d.get_position().y1) + 0.012
    letter_kw = dict(fontsize=12, fontweight="bold", color="#111111", ha="left", va="bottom")
    fig.text(x0, y0, "a", **letter_kw)
    fig.text(x1, y0, "b", **letter_kw)
    fig.text(x0, y1, "c", **letter_kw)
    fig.text(x1, y1, "d", **letter_kw)

    _save_both(fig, "fig3_frustration_and_tp53")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 3 (frustration divergence & TP53 SSM) in figures/.")
    parser.parse_args()
    make_fig3_frustration_and_tp53()
