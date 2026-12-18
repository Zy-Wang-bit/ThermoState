"""
Architecture figure generator for ThermoState (Figure 1).

Generates `figures/fig1_architecture.pdf` and `figures/fig1_architecture.png`
using a three-zone horizontal layout.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

INK = "#1E293B"
SUB_INK = "#475569"

BLUE_ZONE = "#EEF5FB"
BLUE_ZONE_EC = "#BCD6EE"
BLUE_FILL = "#D6E8FA"
BLUE_DARK = "#1E5B94"
BLUE_DOT = "#4A89C7"

TEAL_FILL = "#CBECE2"
TEAL_DARK = "#116958"
TEAL_DOT = "#2D9B83"

AMBER_ZONE = "#FDF7E7"
AMBER_ZONE_EC = "#E5CA8A"
AMBER_FILL = "#FBE8BF"
AMBER_DARK = "#8A5A00"

ROSE_FILL = "#FADBD8"
ROSE_DARK = "#A93226"
CRIMSON = "#C0392B"

PURPLE_ZONE = "#F4EFFA"
PURPLE_ZONE_EC = "#D2BFEB"
PURPLE_FILL = "#E5D8F6"
PURPLE_DARK = "#5B2C83"

GRAY_LINE = "#94A3B8"


def extract_clean_monomer_rgba() -> np.ndarray:
    src = RES_DIR / "pymol_renders" / "panel_b_2ocj_frustration_spectrum.png"
    im = Image.open(src).convert("RGBA")
    w, h = im.size
    crop = im.crop((int(w * 0.265), int(h * 0.052), int(w * 0.585), int(h * 0.495)))
    arr = np.array(crop)
    rgb = arr[..., :3].astype(float)
    dist_white = np.sqrt(((255.0 - rgb) ** 2).sum(axis=-1))
    alpha = np.clip((dist_white - 14.0) / 34.0, 0.0, 1.0)

    yy, xx = np.ogrid[: arr.shape[0], : arr.shape[1]]
    neighbor_corner = ((yy > 425) & (xx < 82)) | ((yy > 395) & (xx < 22))
    alpha[neighbor_corner] = 0.0

    mask = alpha > 0.12
    dil = ndimage.binary_dilation(mask, iterations=2)
    labeled, n_comp = ndimage.label(dil)
    if n_comp > 1:
        sizes = ndimage.sum(mask, labeled, range(1, n_comp + 1))
        main_label = int(np.argmax(sizes)) + 1
        alpha = alpha * (labeled == main_label)

    arr[..., 3] = (alpha * 255).astype(np.uint8)
    ys, xs = np.where(arr[..., 3] > 20)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
    return arr[y0:y1, x0:x1]


def draw_zone(
    ax,
    x,
    y,
    w,
    h,
    fc,
    ec,
    title,
    title_color=INK,
    r=0.14,
    fontsize=8.8,
    linespacing=1.14,
    lw=1.0,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=0.5,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.11,
        title,
        ha="center",
        va="top",
        fontsize=fontsize,
        fontweight="bold",
        color=title_color,
        linespacing=linespacing,
        zorder=2,
    )


def draw_module_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    fc="#FFFFFF",
    ec=GRAY_LINE,
    title_color=INK,
    r=0.11,
    lw=1.05,
    fontsize=7.8,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=(0, (4, 2.5)),
        zorder=1.2,
    )
    ax.add_patch(patch)
    if title:
        ax.text(
            x + w / 2,
            y + h - 0.08,
            title,
            ha="center",
            va="top",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )


def draw_pill(
    ax,
    x,
    y,
    w,
    h,
    text,
    fc,
    ec,
    text_color=INK,
    vertical=False,
    fontsize=7.0,
    lw=1.0,
    r_override=None,
):
    r = r_override if r_override is not None else min(w, h) * 0.36
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        rotation=90 if vertical else 0,
        fontsize=fontsize,
        fontweight="bold",
        color=text_color,
        linespacing=1.18,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, color=INK, lw=1.25, head_l=5.2, head_w=3.2, z=4):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle="arc3,rad=0.0",
        arrowstyle=f"-|>,head_length={head_l},head_width={head_w}",
        color=color,
        linewidth=lw,
        linestyle="-",
        zorder=z,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)


def draw_elbow_arrow(ax, pts, color=INK, lw=1.25, head_l=5.2, head_w=3.2, z=4):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(
            xs,
            ys,
            color=color,
            lw=lw,
            ls="-",
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=z,
        )
    draw_arrow(
        ax,
        pts[-2][0],
        pts[-2][1],
        pts[-1][0],
        pts[-1][1],
        color=color,
        lw=lw,
        head_l=head_l,
        head_w=head_w,
        z=z,
    )


def draw_seq_beads(ax, x, y, residues, mask_idx, tile_w=0.17, tile_h=0.24, gap=0.015):
    cur_x = x
    for idx, aa in enumerate(residues):
        is_mask = idx == mask_idx
        fc = "#FDEDEC" if is_mask else "#FFFFFF"
        ec = CRIMSON if is_mask else BLUE_DARK
        ls = (0, (2.2, 1.4)) if is_mask else "-"
        lw = 1.25 if is_mask else 0.85
        tc = CRIMSON if is_mask else INK
        rect = FancyBboxPatch(
            (cur_x, y),
            tile_w,
            tile_h,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=3,
        )
        ax.add_patch(rect)
        disp = "$\\cdots$" if aa == "…" else aa
        fs = 7.2 if aa == "…" else 7.0
        ax.text(
            cur_x + tile_w / 2,
            y + tile_h / 2,
            disp,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        cur_x += tile_w + gap
    return cur_x - gap


def draw_stacked_feature_cards(
    ax,
    x,
    y,
    w=0.175,
    h=0.54,
    n_layers=3,
    dx=0.04,
    dy=0.038,
    fc="#DCECFB",
    ec=BLUE_DARK,
    dot_color=BLUE_DOT,
):
    for k in range(n_layers - 1, -1, -1):
        ox = x + k * dx
        oy = y + k * dy
        card = FancyBboxPatch(
            (ox, oy),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            zorder=2.5 + (n_layers - k) * 0.2,
        )
        ax.add_patch(card)
        if k == 0:
            r_dot = min(w * 0.29, 0.05)
            for cy in (oy + h * 0.8, oy + h * 0.57, oy + h * 0.2):
                ax.add_patch(
                    Circle(
                        (ox + w / 2, cy),
                        r_dot,
                        facecolor=dot_color,
                        edgecolor="none",
                        zorder=3.8,
                    )
                )
            ax.text(
                ox + w / 2,
                oy + h * 0.39,
                "⋮",
                ha="center",
                va="center",
                fontsize=6.4,
                fontweight="bold",
                color=ec,
                zorder=3.8,
            )


def draw_mini_dist(
    ax,
    x,
    y,
    w,
    h,
    vals,
    bar_color,
    hi_idx=None,
    hi_color=CRIMSON,
    title="",
    title_y_off=-0.08,
    title_fs=6.6,
):
    bg = FancyBboxPatch(
        (x - 0.035, y - 0.03),
        w + 0.07,
        h + 0.075,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=0.7,
        zorder=2.2,
    )
    ax.add_patch(bg)
    ax.plot([x, x + w], [y, y], color=SUB_INK, lw=0.7, zorder=3)
    n = len(vals)
    bw = w / n
    vmax = max(vals) if max(vals) > 0 else 1.0
    for i, v in enumerate(vals):
        bh = (v / vmax) * (h * 0.9)
        c = hi_color if (hi_idx is not None and i == hi_idx) else bar_color
        ax.add_patch(
            Rectangle(
                (x + i * bw + bw * 0.12, y),
                bw * 0.76,
                bh,
                facecolor=c,
                edgecolor="none",
                zorder=3.2,
            )
        )
    if title:
        ax.text(
            x + w / 2,
            y + title_y_off,
            title,
            ha="center",
            va="top",
            fontsize=title_fs,
            fontweight="bold",
            color=INK,
            zorder=4,
        )


def draw_zero_mean_bars(
    ax,
    x,
    y,
    w,
    h,
    vals,
    pos_color="#C0392B",
    neg_color="#2E86C1",
    title="",
    title_y_off=-0.08,
    boxed=True,
    title_fs=6.6,
):
    if boxed:
        bg = FancyBboxPatch(
            (x - 0.035, y - 0.03),
            w + 0.07,
            h + 0.075,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=0.7,
            zorder=2.2,
        )
        ax.add_patch(bg)
    mid_y = y + h * 0.5
    ax.plot([x, x + w], [mid_y, mid_y], color=SUB_INK, lw=0.65, zorder=3)
    v = np.asarray(vals, dtype=float)
    v = v - v.mean()
    vmax = max(float(np.max(np.abs(v))), 1e-6)
    n = len(v)
    bw = w / n
    half_h = h * 0.43
    for i, gv in enumerate(v):
        bh = (gv / vmax) * half_h
        col = neg_color if gv < 0 else pos_color
        y0 = mid_y if bh >= 0 else mid_y + bh
        ax.add_patch(
            Rectangle(
                (x + i * bw + bw * 0.12, y0),
                bw * 0.76,
                abs(bh),
                facecolor=col,
                edgecolor="none",
                zorder=3.2,
            )
        )
    if title:
        ax.text(
            x + w / 2,
            y + title_y_off,
            title,
            ha="center",
            va="top",
            fontsize=title_fs,
            fontweight="bold",
            color=INK,
            zorder=4,
        )


def draw_hollow_mask_matrix(ax, x, y, size=0.35, n=5, mask_idx=2):
    cell = size / n
    for r in range(n):
        for c in range(n):
            cx = x + c * cell
            cy = y + (n - 1 - r) * cell
            if c == mask_idx:
                fc = "#FADBD8" if r == mask_idx else "#FDEDEC"
                ec = CRIMSON if r == mask_idx else "#E6B0AA"
            else:
                fc = "#D4EFE5" if (r + c) % 2 == 0 else "#E7F6F0"
                ec = "#95C9B6"
            ax.add_patch(
                Rectangle(
                    (cx, cy),
                    cell,
                    cell,
                    facecolor=fc,
                    edgecolor=ec,
                    lw=0.55,
                    zorder=3,
                )
            )
            if c == mask_idx:
                pad = cell * 0.24
                lc = CRIMSON if r == mask_idx else "#D98880"
                lw = 1.1 if r == mask_idx else 0.7
                ax.plot(
                    [cx + pad, cx + cell - pad],
                    [cy + pad, cy + cell - pad],
                    color=lc,
                    lw=lw,
                    zorder=4,
                )
                ax.plot(
                    [cx + pad, cx + cell - pad],
                    [cy + cell - pad, cy + pad],
                    color=lc,
                    lw=lw,
                    zorder=4,
                )
    ax.add_patch(
        Rectangle(
            (x, y),
            size,
            size,
            facecolor="none",
            edgecolor=TEAL_DARK,
            lw=0.9,
            zorder=4.5,
        )
    )


def draw_iso_tensor_cube(
    ax,
    x,
    y,
    nx=4,
    ny=3,
    nz=4,
    cell=0.1,
    dx=0.046,
    dy=0.038,
    front_colors=None,
    top_color="#FDEDEC",
    side_color="#E6B0AA",
    ec=ROSE_DARK,
):
    if front_colors is None:
        front_colors = ["#FADBD8", "#F5B7B1", "#F1948A"]
    for k in range(nz - 1, -1, -1):
        ox = x + k * dx
        oy = y + k * dy
        for ix in range(nx):
            for iy in range(ny):
                fx = ox + ix * cell
                fy = oy + iy * cell
                if k == 0:
                    fc = front_colors[iy % len(front_colors)]
                    ax.add_patch(
                        Rectangle(
                            (fx, fy),
                            cell,
                            cell,
                            facecolor=fc,
                            edgecolor=ec,
                            lw=0.55,
                            zorder=3.5,
                        )
                    )
                if iy == ny - 1:
                    poly_top = Polygon(
                        [
                            (fx, fy + cell),
                            (fx + dx, fy + cell + dy),
                            (fx + cell + dx, fy + cell + dy),
                            (fx + cell, fy + cell),
                        ],
                        facecolor=top_color,
                        edgecolor=ec,
                        lw=0.5,
                        zorder=3.2 - k * 0.05,
                    )
                    ax.add_patch(poly_top)
                if ix == nx - 1:
                    poly_side = Polygon(
                        [
                            (fx + cell, fy),
                            (fx + cell + dx, fy + dy),
                            (fx + cell + dx, fy + cell + dy),
                            (fx + cell, fy + cell),
                        ],
                        facecolor=side_color,
                        edgecolor=ec,
                        lw=0.5,
                        zorder=3.2 - k * 0.05,
                    )
                    ax.add_patch(poly_side)


def draw_local_neighbor_graph(ax, cx, cy, r=0.22, dot_r=0.042, center_r=0.068):
    ax.add_patch(
        Circle(
            (cx, cy),
            r * 1.08,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            lw=0.75,
            ls=(0, (2.5, 2)),
            zorder=2.2,
        )
    )
    angles = np.deg2rad([22, 80, 140, 200, 258, 320])
    radii = [r * 0.85, r * 0.78, r * 0.88, r * 0.82, r * 0.76, r * 0.84]
    for ang, rad in zip(angles, radii):
        nx = cx + rad * np.cos(ang)
        ny = cy + rad * np.sin(ang)
        ax.plot([cx, nx], [cy, ny], color="#94A3B8", lw=0.75, ls="-", zorder=2.6)
        ax.add_patch(
            Circle(
                (nx, ny),
                dot_r,
                facecolor=TEAL_FILL,
                edgecolor=TEAL_DARK,
                lw=0.8,
                zorder=3.5,
            )
        )
    ax.add_patch(
        Circle(
            (cx, cy),
            center_r,
            facecolor="#FDEDEC",
            edgecolor=CRIMSON,
            lw=1.15,
            ls=(0, (2, 1.3)),
            zorder=4.2,
        )
    )
    ax.text(
        cx,
        cy,
        "i",
        ha="center",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        color=CRIMSON,
        zorder=4.6,
    )


def draw_antisym_matrix(ax, x, y, size=0.82):
    rng = np.random.default_rng(11)
    g = np.linspace(-1.3, 1.6, 20)
    raw = g[None, :] - g[:, None] + rng.normal(0, 0.35, (20, 20))
    mat = 0.5 * (raw - raw.T)
    vmax = np.max(np.abs(mat))
    cmap = plt.get_cmap("PuOr_r")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    n = 20
    cw = size / n
    for r in range(n):
        for c in range(n):
            col = "#FFFFFF" if r == c else cmap(norm(mat[r, c]))
            ax.add_patch(
                Rectangle(
                    (x + c * cw, y + (n - 1 - r) * cw),
                    cw,
                    cw,
                    facecolor=col,
                    edgecolor="none",
                    zorder=3,
                )
            )
    ax.plot([x, x + size], [y + size, y], color=PURPLE_DARK, lw=0.75, ls=":", zorder=4.2)
    ax.add_patch(
        Rectangle(
            (x, y),
            size,
            size,
            facecolor="none",
            edgecolor=PURPLE_DARK,
            lw=0.9,
            zorder=4.3,
        )
    )


def draw_ssm_heatmap(ax, x, y, size=0.78):
    rng = np.random.default_rng(7)
    g = np.linspace(-1.4, 1.8, 20) + rng.normal(0, 0.25, 20)
    g = g - g.mean()
    perm = [0, 3, 7, 1, 5, 11, 2, 9, 14, 4, 8, 12, 16, 6, 10, 15, 18, 13, 17, 19]
    g = g[perm]
    mat = g[None, :] - g[:, None]
    vmax = np.max(np.abs(mat))
    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    n = 20
    cw = size / n
    for r in range(n):
        for c in range(n):
            val = mat[r, c]
            col = "#FFFFFF" if r == c else cmap(norm(val))
            ax.add_patch(
                Rectangle(
                    (x + c * cw, y + (n - 1 - r) * cw),
                    cw,
                    cw,
                    facecolor=col,
                    edgecolor="none",
                    zorder=3,
                )
            )
    ax.add_patch(
        Rectangle(
            (x, y),
            size,
            size,
            facecolor="none",
            edgecolor=INK,
            lw=0.9,
            zorder=4,
        )
    )


def draw_card(ax, x, y, w, h, ec, fc="#FFFFFF", zorder=1.8):
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.085",
        facecolor=fc,
        edgecolor=ec,
        linewidth=0.9,
        alpha=0.97,
        zorder=zorder,
    )
    ax.add_patch(card)


def draw_kl_curve(ax, dx0, dy0, dw, dh, base_offset=0.23, title_fs=6.2):
    draw_card(ax, dx0, dy0, dw, dh, "#E2D3A8", fc="#FFFFFF", zorder=2.2)
    xx = np.linspace(0, 1, 80)
    y_ev = np.exp(-(((xx - 0.64) / 0.08) ** 2)) * 0.85
    y_st = 0.3 * np.exp(-(((xx - 0.34) / 0.22) ** 2)) + 0.25 * np.exp(
        -(((xx - 0.68) / 0.24) ** 2)
    )
    xs = dx0 + 0.08 + xx * (dw - 0.16)
    base_y = dy0 + base_offset
    peak_h = dh * 0.56
    ax.fill_between(xs, base_y, base_y + y_ev * peak_h, color=BLUE_DOT, alpha=0.25, zorder=2.6)
    ax.plot(xs, base_y + y_ev * peak_h, color=BLUE_DARK, lw=1.2, zorder=3)
    ax.fill_between(xs, base_y, base_y + y_st * peak_h, color=TEAL_DOT, alpha=0.25, zorder=2.5)
    ax.plot(xs, base_y + y_st * peak_h, color=TEAL_DARK, lw=1.2, ls="--", zorder=3)
    ax.text(
        dx0 + dw / 2,
        dy0 + dh - 0.09,
        "KL Divergence",
        ha="center",
        va="top",
        fontsize=title_fs,
        fontweight="bold",
        color=AMBER_DARK,
        zorder=4,
    )


def draw_backbone_oval(
    ax,
    cx,
    cy,
    ow,
    oh,
    zoom=0.09,
    img_dx=0.005,
    img_dy=0.01,
    ring_dx=0.115,
    ring_dy=0.165,
    ring_r=0.072,
):
    oval = Ellipse(
        (cx, cy),
        ow,
        oh,
        facecolor="#FFFFFF",
        edgecolor=TEAL_DARK,
        linewidth=0.95,
        linestyle=(0, (3.2, 2.2)),
        zorder=1.6,
    )
    ax.add_patch(oval)
    try:
        mono_rgba = extract_clean_monomer_rgba()
        imgbox = OffsetImage(mono_rgba, zoom=zoom)
        ab = AnnotationBbox(imgbox, (cx + img_dx, cy + img_dy), frameon=False, zorder=2.6)
        ax.add_artist(ab)
        ax.add_patch(
            Circle(
                (cx + ring_dx, cy + ring_dy),
                ring_r,
                facecolor="none",
                edgecolor=CRIMSON,
                lw=1.25,
                ls=(0, (2, 1.2)),
                zorder=4.5,
            )
        )
    except Exception:
        ax.text(cx, cy, "3D Backbone", ha="center", va="center", fontsize=6.8, color=TEAL_DARK)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.85))
    ax.set_xlim(0.1, 10.5)
    ax.set_ylim(0.12, 5.72)
    ax.axis("off")

    zy, zh = 0.14, 5.56
    draw_zone(ax, 0.12, zy, 3.68, zh, BLUE_ZONE, BLUE_ZONE_EC, "1. Focal-Masked Inputs", BLUE_DARK)
    draw_zone(ax, 4.04, zy, 3.74, zh, AMBER_ZONE, AMBER_ZONE_EC, "2. Gating & Strain Modules", AMBER_DARK)
    draw_zone(
        ax,
        8.0,
        zy,
        2.48,
        zh,
        PURPLE_ZONE,
        PURPLE_ZONE_EC,
        "3. Antisymmetric Operator\n& Hodge Projection",
        PURPLE_DARK,
        fontsize=8.2,
        linespacing=1.12,
    )

    seq_end_x = draw_seq_beads(
        ax,
        0.24,
        4.42,
        ["…", "G", "R", "M", "V", "C", "…"],
        mask_idx=3,
        tile_w=0.17,
        tile_h=0.24,
        gap=0.015,
    )
    seq_mid_x = 0.24 + (seq_end_x - 0.24) / 2
    ax.text(
        seq_mid_x,
        4.74,
        "Masked Sequence",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=BLUE_DARK,
        zorder=4,
    )

    enc_x, enc_w = 1.75, 0.34
    draw_pill(
        ax,
        enc_x,
        3.92,
        enc_w,
        1.24,
        "ESM-2",
        BLUE_FILL,
        BLUE_DARK,
        BLUE_DARK,
        vertical=True,
        fontsize=6.9,
        r_override=0.15,
    )
    draw_arrow(ax, seq_end_x + 0.03, 4.54, enc_x - 0.03, 4.54, color=BLUE_DARK, lw=1.2)

    draw_card(ax, 2.29, 3.9, 1.39, 1.28, "#9CC3E8")
    draw_arrow(ax, enc_x + enc_w + 0.03, 4.54, 2.26, 4.54, color=BLUE_DARK, lw=1.2)
    draw_stacked_feature_cards(
        ax,
        2.4,
        4.08,
        w=0.175,
        h=0.54,
        n_layers=3,
        dx=0.038,
        dy=0.036,
        fc="#DCECFB",
        ec=BLUE_DARK,
        dot_color=BLUE_DOT,
    )
    p_evol_vals = [
        0.02, 0.03, 0.02, 0.04, 0.02, 0.05, 0.03, 0.02, 0.03, 0.02,
        0.04, 0.85, 0.03, 0.02, 0.05, 0.03, 0.02, 0.03, 0.02, 0.02,
    ]
    draw_mini_dist(ax, 2.84, 4.13, 0.72, 0.51, p_evol_vals, BLUE_DOT, hi_idx=11, hi_color=CRIMSON)
    ax.text(
        2.985,
        5.08,
        "Evol. Features",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=BLUE_DARK,
        zorder=4,
    )

    draw_backbone_oval(ax, 0.59, 2.96, 0.8, 1.02, zoom=0.09)
    ax.text(
        0.59,
        2.37,
        "3D Backbone",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=TEAL_DARK,
        zorder=4,
    )

    draw_hollow_mask_matrix(ax, 1.18, 2.685, size=0.35, n=5, mask_idx=2)
    ax.text(
        1.355,
        2.61,
        "Hollow\nMask",
        ha="center",
        va="top",
        fontsize=5.7,
        color=CRIMSON,
        linespacing=1.08,
        zorder=4,
    )

    draw_pill(
        ax,
        enc_x,
        2.24,
        enc_w,
        1.24,
        "Task-Adapted\nProteinMPNN",
        TEAL_FILL,
        TEAL_DARK,
        TEAL_DARK,
        vertical=True,
        fontsize=6.0,
        r_override=0.15,
    )
    draw_arrow(ax, 1.01, 2.86, 1.16, 2.86, color=TEAL_DARK, lw=1.15, head_l=4.2, head_w=2.6)
    draw_arrow(ax, 1.55, 2.86, enc_x - 0.03, 2.86, color=TEAL_DARK, lw=1.15, head_l=4.2, head_w=2.6)

    draw_card(ax, 2.29, 2.22, 1.39, 1.28, "#95C9B6")
    draw_arrow(ax, enc_x + enc_w + 0.03, 2.86, 2.26, 2.86, color=TEAL_DARK, lw=1.2)
    draw_stacked_feature_cards(
        ax,
        2.4,
        2.4,
        w=0.175,
        h=0.54,
        n_layers=3,
        dx=0.038,
        dy=0.036,
        fc=TEAL_FILL,
        ec=TEAL_DARK,
        dot_color=TEAL_DOT,
    )
    p_ref_vals = [
        0.09, 0.14, 0.07, 0.18, 0.06, 0.12, 0.15, 0.05, 0.10, 0.16,
        0.08, 0.11, 0.09, 0.17, 0.06, 0.13, 0.08, 0.11, 0.07, 0.09,
    ]
    draw_mini_dist(ax, 2.84, 2.45, 0.72, 0.51, p_ref_vals, TEAL_DOT, hi_idx=11, hi_color="#116958")
    ax.text(
        2.985,
        3.4,
        "3D Features",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=TEAL_DARK,
        zorder=4,
    )

    draw_card(ax, 1.75, 0.44, 1.93, 0.9, "#95C9B6")
    draw_local_neighbor_graph(ax, 2.16, 0.89, r=0.22)
    ax.text(
        3.04,
        0.89,
        "Pocket\nGeometry",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=TEAL_DARK,
        linespacing=1.15,
        zorder=4,
    )
    draw_elbow_arrow(ax, [(0.59, 2.14), (0.59, 0.89), (1.72, 0.89)], color=TEAL_DARK, lw=1.2)

    draw_module_box(
        ax,
        4.18,
        3.12,
        3.46,
        2.12,
        "ESFD Frustration Gate",
        fc="#FFFDF7",
        ec="#C08A1A",
        title_color=AMBER_DARK,
    )
    draw_kl_curve(ax, 4.29, 3.36, 1.02, 1.38, base_offset=0.23, title_fs=6.2)
    draw_pill(
        ax,
        5.53,
        3.6,
        0.8,
        0.9,
        "Gate MLP",
        AMBER_FILL,
        AMBER_DARK,
        AMBER_DARK,
        vertical=False,
        fontsize=6.4,
        r_override=0.11,
    )
    alpha_vals = [
        0.46, 0.44, 0.41, 0.48, 0.43, 0.39, 0.45, 0.42, 0.37, 0.44,
        0.40, 0.16, 0.41, 0.45, 0.36, 0.43, 0.47, 0.40, 0.44, 0.42,
    ]
    draw_mini_dist(
        ax,
        6.57,
        3.74,
        0.93,
        0.58,
        alpha_vals,
        "#D4A017",
        hi_idx=11,
        hi_color=CRIMSON,
        title="Gated Evol.",
        title_y_off=-0.08,
    )
    draw_arrow(ax, 5.33, 4.05, 5.51, 4.05, color=AMBER_DARK, lw=1.15)
    draw_arrow(ax, 6.35, 4.05, 6.51, 4.05, color=AMBER_DARK, lw=1.15)

    draw_module_box(
        ax,
        4.18,
        0.34,
        3.46,
        2.26,
        "Multi-Scale & Steric Strain",
        fc="#FFFBF9",
        ec=ROSE_DARK,
        title_color=ROSE_DARK,
    )
    draw_card(ax, 4.29, 0.6, 1.02, 1.5, "#E6B0AA", fc="#FFFFFF", zorder=2.2)
    draw_iso_tensor_cube(
        ax,
        4.53,
        1.32,
        nx=4,
        ny=3,
        nz=4,
        cell=0.1,
        dx=0.046,
        dy=0.038,
        front_colors=["#FADBD8", "#F5B7B1", "#F1948A"],
        top_color="#FDEDEC",
        side_color="#E6B0AA",
        ec=ROSE_DARK,
    )
    ax.text(
        4.8,
        1.11,
        "Multi-Scale\nSpectra",
        ha="center",
        va="top",
        fontsize=6.2,
        fontweight="bold",
        color=ROSE_DARK,
        linespacing=1.12,
        zorder=4,
    )
    draw_pill(
        ax,
        5.53,
        0.9,
        0.8,
        0.9,
        "Strain MLP",
        ROSE_FILL,
        ROSE_DARK,
        ROSE_DARK,
        vertical=False,
        fontsize=6.4,
        r_override=0.11,
    )
    strain_vals = [
        -0.45, -0.25, 0.15, 0.55, 0.70, -0.60, 0.30, 0.10, -0.35, 0.25,
        -0.15, 0.80, -0.50, 0.20, 0.65, -0.30, -0.20, 0.40, 0.90, -0.40,
    ]
    draw_zero_mean_bars(
        ax,
        6.57,
        1.04,
        0.93,
        0.58,
        strain_vals,
        pos_color=ROSE_DARK,
        neg_color=TEAL_DOT,
        title="Strain Potential",
        title_y_off=-0.08,
    )
    draw_arrow(ax, 5.33, 1.35, 5.51, 1.35, color=ROSE_DARK, lw=1.15)
    draw_arrow(ax, 6.35, 1.35, 6.51, 1.35, color=ROSE_DARK, lw=1.15)

    draw_arrow(ax, 3.71, 4.54, 4.15, 4.54, color=BLUE_DARK, lw=1.25)
    draw_arrow(ax, 3.71, 2.86, 4.01, 2.86, color=TEAL_DARK, lw=1.25)
    draw_arrow(ax, 3.71, 0.89, 4.01, 0.89, color=TEAL_DARK, lw=1.25)

    cx3 = 9.24
    c3_x, c3_w = 8.2, 2.08
    draw_card(ax, c3_x, 3.64, c3_w, 1.4, PURPLE_DARK)
    ax.text(
        cx3,
        4.96,
        "Pairwise Operator",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=PURPLE_DARK,
        zorder=4,
    )
    draw_antisym_matrix(ax, cx3 - 0.4, 3.92, size=0.8)
    ax.text(
        cx3,
        3.7,
        "$M_{ab} = -M_{ba}$",
        ha="center",
        va="bottom",
        fontsize=6.7,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    draw_arrow(ax, 7.66, 4.5, c3_x - 0.03, 4.5, color=AMBER_DARK, lw=1.25)
    draw_elbow_arrow(
        ax,
        [(7.66, 1.35), (7.89, 1.35), (7.89, 4.12), (c3_x - 0.03, 4.12)],
        color=ROSE_DARK,
        lw=1.25,
    )

    draw_arrow(ax, cx3, 3.61, cx3, 3.23, color=PURPLE_DARK, lw=1.35)
    ax.text(
        cx3 + 0.09,
        3.42,
        "Hodge\nProjection",
        ha="left",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=PURPLE_DARK,
        linespacing=1.1,
        zorder=5,
    )

    draw_card(ax, c3_x, 1.94, c3_w, 1.26, PURPLE_DARK)
    ax.text(
        cx3,
        3.12,
        "Gibbs State Potential",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=PURPLE_DARK,
        zorder=4,
    )
    ax.text(
        cx3,
        2.9,
        "$G_b = \\frac{1}{20}\\sum_a M_{ab}$",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=INK,
        zorder=4,
    )
    g_vals = np.array(
        [
            -0.8, -0.5, -0.2, 0.1, 0.6, 0.9, -0.4, 0.3, -0.6, 0.7,
            0.2, -0.3, 0.5, -0.7, 0.8, 0.1, -0.5, 0.4, -0.2, 0.3,
        ]
    )
    draw_zero_mean_bars(
        ax,
        c3_x + 0.14,
        2.03,
        c3_w - 0.28,
        0.53,
        g_vals,
        pos_color="#C0392B",
        neg_color="#2E86C1",
        boxed=False,
    )

    draw_arrow(ax, cx3, 1.91, cx3, 1.68, color=PURPLE_DARK, lw=1.35)
    draw_card(ax, c3_x, 0.3, c3_w, 1.35, PURPLE_DARK)
    ax.text(
        cx3,
        1.57,
        "Site-Saturation Matrix",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=PURPLE_DARK,
        zorder=4,
    )
    draw_ssm_heatmap(ax, cx3 - 0.39, 0.57, size=0.78)
    ax.text(
        cx3,
        0.35,
        "$\\Delta\\Delta G_{a\\to b} = G_b - G_a$",
        ha="center",
        va="bottom",
        fontsize=6.6,
        fontweight="bold",
        color=INK,
        zorder=4,
    )

    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300, facecolor="white")
    fig.savefig(FIG_DIR / "fig1_architecture.png", bbox_inches="tight", pad_inches=0.01, dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated figures/fig1_architecture.{pdf,png}")


if __name__ == "__main__":
    make_fig1_architecture()
