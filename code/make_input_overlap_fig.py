#!/usr/bin/env python3
"""Generate Figure 8: input overlap between K_orig and tractability.

Panels:
  A  Venn diagram of the shared components
  B  Sankey-style weight flow from raw evidence terms to K_orig, tractability,
     disease score and the balanced score
  C  Spearman correlation with tractability for K_orig and the two
     sensitivity indexes (shared inputs removed)

Outputs: Figure8_input_overlap_venn_sankey.{png,pdf,svg,tif}
"""
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
D = Path(os.environ.get("GPCR_DATA_DIR", ROOT / "data"))
OUTDIR = Path(os.environ.get("GPCR_OUT_DIR", ROOT / "figures"))
OUTDIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0F4D92"
C_RED = "#B64342"
C_TEAL = "#42949E"
C_VIOLET = "#9A4D8E"
C_GREEN = "#4E9F4E"
C_GREY = "#767676"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.5,
    "axes.linewidth": 1.15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def panel_label(ax, label, x=-0.12, y=1.04, fontsize=9.5):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", va="bottom", ha="left")


def save_all(fig, stem, outdir):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.tif", bbox_inches="tight", dpi=600,
                format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# ---------------------------------------------------------------------
# Panel A: Venn diagram
# ---------------------------------------------------------------------
def draw_venn(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-3.05, 3.05)
    ax.set_ylim(-2.55, 2.15)
    ax.axis("off")

    r = 1.70
    d = 0.74
    cy = 0.15
    ax.add_patch(Circle((-d, cy), r, facecolor=C_BLUE, alpha=0.10,
                        edgecolor=C_BLUE, linewidth=1.35, zorder=1))
    ax.add_patch(Circle((d, cy), r, facecolor=C_RED, alpha=0.10,
                        edgecolor=C_RED, linewidth=1.35, zorder=1))

    # headings inside the circles
    ax.text(-1.25, cy + 1.22, "$K_{\\rm orig}$", ha="center", va="center",
            fontsize=8.2, color=C_BLUE, fontweight="bold")
    ax.text(-1.25, cy + 0.90, "knowledge-volume\nindex",
            ha="center", va="center", fontsize=5.2, color=C_BLUE,
            linespacing=1.10)
    ax.text(1.25, cy + 1.22, "Tractability", ha="center", va="center",
            fontsize=7.2, color=C_RED, fontweight="bold")
    ax.text(1.25, cy + 0.90, "weighted percentile\ncomposite",
            ha="center", va="center", fontsize=5.2, color=C_RED,
            linespacing=1.10)

    # K-only items
    ax.text(-1.65, cy + 0.46, "lit_n", ha="center", va="center", fontsize=6.3,
            color="#222222")
    ax.text(-1.65, cy - 0.02, "n_pdb", ha="center", va="center", fontsize=6.3,
            color="#222222")
    ax.text(-1.65, cy - 0.56, "each 25%\nof $K_{\\rm orig}$", ha="center",
            va="center", fontsize=4.9, color=C_BLUE, linespacing=1.15)

    # shared items
    ax.text(0.0, cy + 0.46, "n_ligands", ha="center", va="center", fontsize=6.3,
            color="#222222", fontweight="bold")
    ax.text(0.0, cy - 0.02, "n_potent_ligands", ha="center", va="center",
            fontsize=6.3, color="#222222", fontweight="bold")
    ax.text(0.0, cy - 0.60, "2 shared inputs\n(50% of tractability weight)",
            ha="center", va="center", fontsize=4.7, color=C_VIOLET,
            fontweight="bold", linespacing=1.20)

    # tractability-only items
    ax.text(1.65, cy + 0.50, "lit_grounded", ha="center", va="center",
            fontsize=6.3, color="#222222")
    ax.text(1.65, cy + 0.30, "(35%)", ha="center", va="center", fontsize=4.9,
            color=C_RED)
    ax.text(1.65, cy - 0.04, "lit_new_pair", ha="center", va="center",
            fontsize=6.3, color="#222222")
    ax.text(1.65, cy - 0.24, "(15%)", ha="center", va="center", fontsize=4.9,
            color=C_RED)

    # literature-family note + key statistics below the circles
    ax.text(0.0, -1.78,
            "lit_n ($K_{\\rm orig}$) and lit_grounded / lit_new_pair (tractability) come from the\n"
            "same literature layer (13,237 of 16,044 records grounded).",
            ha="center", va="center", fontsize=4.9, color="#555555",
            linespacing=1.20)
    ax.text(0.0, -2.17,
            "r($K_{\\rm orig}$, tractability) = 0.92\u20130.94   \u00b7   "
            "R\u00b2(tractability ~ its four inputs) = 0.98",
            ha="center", va="center", fontsize=5.5, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F4F4",
                      edgecolor="#CCCCCC", linewidth=0.5))


# ---------------------------------------------------------------------
# Panel B: Sankey-style flow
# ---------------------------------------------------------------------
def ribbon(ax, x0, y0, h0, x1, y1, h1, color, alpha=0.32):
    mid = (x0 + x1) / 2.0
    verts = [
        (x0, y0), (mid, y0), (mid, y1), (x1, y1),
        (x1, y1 - h1),
        (mid, y1 - h1), (mid, y0 - h0), (x0, y0 - h0),
        (x0, y0),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color,
                           edgecolor="none", alpha=alpha, zorder=1))


def draw_sankey(ax):
    ax.set_xlim(-0.34, 1.15)
    ax.set_ylim(-0.075, 1.0)
    ax.axis("off")

    unit = 0.50
    w = 0.042
    x_left, x_mid, x_right = 0.17, 0.52, 0.92

    # ---- middle nodes ----
    h_half = 0.5 * unit
    K_top = 0.94
    T_top = K_top - h_half - 0.075
    D_top = T_top - h_half - 0.075
    ax.add_patch(Rectangle((x_mid - w / 2, K_top - h_half), w, h_half,
                           facecolor=C_BLUE, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x_mid - w / 2, T_top - h_half), w, h_half,
                           facecolor=C_RED, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x_mid - w / 2, D_top - h_half), w, h_half,
                           facecolor=C_TEAL, edgecolor="none", zorder=3))
    bbox_txt = dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6)
    ax.text(x_mid + 0.026, K_top - 0.060, "$K_{\\rm orig}$ (25% each)",
            ha="left", va="center", fontsize=6.6, color=C_BLUE,
            fontweight="bold", bbox=bbox_txt, zorder=6)
    ax.text(x_mid + 0.026, K_top - 0.135,
            "knowledge-volume index\n(not an input to balanced score)",
            ha="left", va="center", fontsize=4.8, color="#555555",
            linespacing=1.15, bbox=bbox_txt, zorder=6)
    ax.text(x_mid + 0.026, T_top - 0.075, "Tractability",
            ha="left", va="center", fontsize=6.6, color=C_RED,
            fontweight="bold", bbox=bbox_txt, zorder=6)
    ax.text(x_mid + 0.026, T_top - 0.150, "50% of balanced",
            ha="left", va="center", fontsize=4.8, color="#555555",
            bbox=bbox_txt, zorder=6)
    ax.text(x_mid + 0.026, D_top - 0.075, "Disease score",
            ha="left", va="center", fontsize=6.6, color=C_TEAL,
            fontweight="bold", bbox=bbox_txt, zorder=6)
    ax.text(x_mid + 0.026, D_top - 0.150, "50% of balanced",
            ha="left", va="center", fontsize=4.8, color="#555555",
            bbox=bbox_txt, zorder=6)

    # ---- right node: balanced ----
    bal_top = (T_top + D_top - h_half) / 2.0 + h_half
    bal_h = 2 * h_half
    ax.add_patch(Rectangle((x_right - w / 2, bal_top - bal_h), w, bal_h,
                           facecolor="#1F2937", edgecolor="none", zorder=3))
    ax.text(x_right + 0.024, bal_top - bal_h / 2 + 0.025, "Balanced\nscore",
            ha="left", va="center", fontsize=6.6, color="#1F2937",
            fontweight="bold", linespacing=1.1)
    ax.text(x_right + 0.024, bal_top - bal_h / 2 - 0.045,
            "0.5 $\u00b7$ tract\n+ 0.5 $\u00b7$ disease",
            ha="left", va="center", fontsize=4.5, color="#555555",
            linespacing=1.15)

    # ---- left nodes ----
    gap = 0.020
    specs = [
        ("lit_n", "K", 0.125, C_BLUE, "K 25%"),
        ("n_pdb", "K", 0.125, C_BLUE, "K 25%"),
        ("n_ligands", "KT", 0.225, C_VIOLET, "K 25% \u00b7 T 20%"),
        ("n_potent_ligands", "KT", 0.275, C_VIOLET, "K 25% \u00b7 T 30%"),
        ("lit_grounded", "T", 0.175, C_RED, "T 35%"),
        ("lit_new_pair", "T", 0.075, C_RED, "T 15%"),
        ("Disease evidence", "D", 0.500, C_TEAL, "100% of disease score"),
    ]
    y = 0.94
    node_pos = {}
    for name, ftype, val, col, sub in specs:
        h = val * unit
        y_top = y
        node_pos[name] = (y_top, h)
        ax.add_patch(Rectangle((x_left - w / 2, y_top - h), w, h,
                               facecolor=col, edgecolor="none", zorder=3))
        yc = y_top - h / 2
        ax.text(x_left - 0.034, yc + 0.011, name, ha="right", va="center",
                fontsize=5.9, color="#222222")
        ax.text(x_left - 0.034, yc - 0.018, sub, ha="right", va="center",
                fontsize=4.5, color="#555555")
        y -= h + gap

    # port allocations at the middle nodes (flow units; height = flow * unit)
    k_ports = {"lit_n": 0.125, "n_pdb": 0.125, "n_ligands": 0.125,
               "n_potent_ligands": 0.125}
    t_ports = {"n_ligands": 0.100, "n_potent_ligands": 0.150,
               "lit_grounded": 0.175, "lit_new_pair": 0.075}
    k_y = K_top
    k_alloc = {}
    for nm in ["lit_n", "n_pdb", "n_ligands", "n_potent_ligands"]:
        h = k_ports[nm] * unit
        k_alloc[nm] = k_y
        k_y -= h
    t_y = T_top
    t_alloc = {}
    for nm in ["n_ligands", "n_potent_ligands", "lit_grounded", "lit_new_pair"]:
        h = t_ports[nm] * unit
        t_alloc[nm] = t_y
        t_y -= h

    # flows
    for name, ftype, val, col, sub in specs:
        y_top, h_node = node_pos[name]
        yy = y_top
        if name == "n_ligands":
            for v, tc, dest in [(0.125, C_BLUE, k_alloc[name]),
                                (0.100, C_RED, t_alloc[name])]:
                hv = v * unit
                ribbon(ax, x_left + w / 2, yy, hv, x_mid - w / 2, dest, hv,
                       tc, alpha=0.32)
                yy -= hv
        elif name == "n_potent_ligands":
            for v, tc, dest in [(0.125, C_BLUE, k_alloc[name]),
                                (0.150, C_RED, t_alloc[name])]:
                hv = v * unit
                ribbon(ax, x_left + w / 2, yy, hv, x_mid - w / 2, dest, hv,
                       tc, alpha=0.32)
                yy -= hv
        elif ftype == "K":
            hv = val * unit
            ribbon(ax, x_left + w / 2, yy, hv, x_mid - w / 2,
                   k_alloc[name], hv, C_BLUE, alpha=0.32)
        elif ftype == "T":
            hv = val * unit
            ribbon(ax, x_left + w / 2, yy, hv, x_mid - w / 2,
                   t_alloc[name], hv, C_RED, alpha=0.30)
        elif ftype == "D":
            hv = val * unit
            ribbon(ax, x_left + w / 2, yy, hv, x_mid - w / 2,
                   D_top, hv, C_TEAL, alpha=0.30)

    ribbon(ax, x_mid + w / 2, T_top, h_half, x_right - w / 2, bal_top,
           h_half, C_RED, alpha=0.26)
    ribbon(ax, x_mid + w / 2, D_top, h_half, x_right - w / 2,
           bal_top - h_half, h_half, C_TEAL, alpha=0.26)

    ax.text(-0.32, -0.035,
            "node colour: blue = $K_{\\rm orig}$ only \u00b7 violet = shared input \u00b7 "
            "red = tractability only \u00b7 teal = disease evidence",
            ha="left", va="center", fontsize=4.5, color="#666666")


# ---------------------------------------------------------------------
# Panel C: coupling with tractability vs shared-input removal
# ---------------------------------------------------------------------
def draw_coupling(ax):
    summary = json.load(open(D / "revised_decomposition_summary.json",
                             encoding="utf-8"))
    diseases = ["IPF", "Asthma", "T2D"]
    dcols = {"IPF": C_BLUE, "Asthma": C_TEAL, "T2D": C_GREEN}
    indices = [("K_original", "$K_{\\rm orig}$\n(shared inputs)"),
               ("K_no_tractability_inputs",
                "$K_{\\rm no\\_tractability\\_inputs}$\n(no direct inputs)"),
               ("K_pdb_otlit",
                "$K_{\\rm pdb\\_otlit}$\n(structure + OT literature)")]
    x = np.arange(len(indices))
    w = 0.25
    for k, (idx, label) in enumerate(indices):
        for j, d in enumerate(diseases):
            r = summary["diseases"][d]["spearman"][idx]["tractability_score"]["r"]
            xi = x[k] + (j - 1) * w
            ax.bar(xi, r, w * 0.92, color=dcols[d], edgecolor="white",
                   linewidth=0.55, zorder=3)
            ax.text(xi, r + 0.018, f"{r:.2f}", ha="center", va="bottom",
                    fontsize=5.2, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in indices], fontsize=5.6)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Spearman r with tractability", fontsize=7.2)
    ax.set_title("Coupling weakens when shared inputs are removed",
                 fontsize=7.8, pad=4)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=dcols[d], edgecolor="white")
               for d in diseases]
    ax.legend(handles, diseases, loc="upper right", frameon=False, fontsize=5.6,
              handlelength=0.9, handletextpad=0.35, borderaxespad=0.2,
              labelspacing=0.25)


# ---------------------------------------------------------------------
def make_fig8():
    fig = plt.figure(figsize=(7.1, 4.85))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.22],
                          height_ratios=[1.18, 0.92],
                          hspace=0.40, wspace=0.28,
                          left=0.075, right=0.985, top=0.96, bottom=0.075)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_venn(ax_a)
    panel_label(ax_a, "A", x=-0.09, y=0.98)

    ax_b = fig.add_subplot(gs[:, 1])
    draw_sankey(ax_b)
    panel_label(ax_b, "B", x=0.0, y=0.985)

    ax_c = fig.add_subplot(gs[1, 0])
    draw_coupling(ax_c)
    panel_label(ax_c, "C", x=-0.16, y=1.07)

    save_all(fig, "Figure8_input_overlap_venn_sankey", OUTDIR)


if __name__ == "__main__":
    make_fig8()
    print("saved Figure 8")
