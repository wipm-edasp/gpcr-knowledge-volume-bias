#!/usr/bin/env python3
"""Generate structural / chemical and additional field-standard figures.

Outputs (in figures/):
  Figure7_p2ry1_structure_molecule.{png,pdf,svg,tif}
      A  GPCR 7TM topology schematic
      B  P2RY1-2MeSADP structure (PDB 7XXH)
      C  P2RY1-BPTU structure (PDB 4XNV)
      D  2D chemical structures of the three P2RY1 ligands
      E  ligand-bound structure coverage by disease and clinical status
      F  structural-chemical knowledge map (T2D targets)

Requires: matplotlib, numpy, pandas, Pillow, rdkit (for 2D depictions).
Structure renders come from render_p2ry1_structures.py (run in a PyMOL env).
"""
import json
import os
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from PIL import Image

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
D = Path(os.environ.get("GPCR_DATA_DIR", ROOT / "data"))
OUTDIR = Path(os.environ.get("GPCR_OUT_DIR", ROOT / "figures"))
ASSETS = Path(os.environ.get("GPCR_ASSET_DIR", OUTDIR / "assets"))
STRUCT_DIR = ASSETS / "structures"
LIG_DIR = ASSETS / "ligands"
OUTDIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)
LIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication-safe semantic palette (scientific-figure-making house style)
C_BLUE = "#0F4D92"
C_BLUE2 = "#3775BA"
C_GREEN = "#4E9F4E"
C_RED = "#B64342"
C_TEAL = "#42949E"
C_VIOLET = "#9A4D8E"
C_GREY = "#767676"
C_LGREY = "#CFCECE"
C_GOLD = "#FFD700"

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


def as_bool_series(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "yes"])


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n)


def imread_trim(path, white_thresh=250, pad=4):
    """Read an image and trim white borders."""
    arr = np.asarray(Image.open(path).convert("RGB"))
    mask = (arr < white_thresh).any(axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return arr
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, arr.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, arr.shape[1])
    return arr[y0:y1, x0:x1]


def fetch_ligand_sdf(comp_id):
    path = LIG_DIR / f"{comp_id}_ideal.sdf"
    if not path.exists():
        url = f"https://files.rcsb.org/ligands/download/{comp_id}_ideal.sdf"
        urllib.request.urlretrieve(url, path)
    return path


def draw_ligand_png(comp_id, width=1500, height=950):
    """Render a 2D chemical structure with RDKit and save to LIG_DIR."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    sdf = fetch_ligand_sdf(comp_id)
    mol = Chem.MolFromMolBlock(sdf.read_text(encoding="utf-8"), removeHs=True, sanitize=True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 3.2
    opts.padding = 0.06
    opts.clearBackground = True
    opts.minFontSize = 18
    opts.maxFontSize = 28
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    out_path = LIG_DIR / f"{comp_id}_2d.png"
    out_path.write_bytes(drawer.GetDrawingText())
    mw = Descriptors.MolWt(mol)
    formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
    return out_path, mw, formula


# ---------------------------------------------------------------------
# Panel A: generic GPCR 7TM topology schematic
# ---------------------------------------------------------------------
def draw_gpcr_topology(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.9)
    ax.axis("off")

    # membrane band
    ax.add_patch(Rectangle((0.05, 2.75), 9.9, 3.15, facecolor="#EAF1F8",
                           edgecolor="none", zorder=0))
    for yy in (2.75, 5.9):
        ax.plot([0.05, 9.95], [yy, yy], color="#9FB3C8", lw=0.8,
                ls=(0, (2.5, 2)), zorder=1)

    tms = [1.35, 2.55, 3.75, 4.95, 6.15, 7.35, 8.55]
    for i, xc in enumerate(tms, start=1):
        helix = FancyBboxPatch((xc - 0.30, 2.82), 0.60, 3.01,
                               boxstyle="round,pad=0.0,rounding_size=0.16",
                               linewidth=0.95, edgecolor=C_BLUE,
                               facecolor="#D3E3F3", zorder=2)
        ax.add_patch(helix)
        ax.text(xc, 4.33, f"TM{i}", rotation=90, ha="center", va="center",
                fontsize=5.3, color=C_BLUE, fontweight="bold", zorder=4)

    # orthosteric pocket (TM3-TM7, extracellular half)
    ax.add_patch(Ellipse((6.22, 5.02), width=2.55, height=1.18,
                         facecolor=C_GOLD, alpha=0.22, edgecolor="#B08D00",
                         lw=0.9, ls=(0, (3, 2)), zorder=5))
    # lipid-facing allosteric site (TM2-TM3 outer surface)
    ax.plot([2.92], [4.45], marker="D", ms=4.2, color=C_RED,
            markeredgecolor="white", markeredgewidth=0.4, zorder=6)

    # loops (arc3; negative rad bends outward above for left-to-right)
    def loop(x1, x2, upper=True, rad=0.42):
        y = 5.9 if upper else 2.75
        r = -rad if upper else rad
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y),
                                     connectionstyle=f"arc3,rad={r}",
                                     arrowstyle="-", lw=1.15, color="#333333",
                                     shrinkA=0, shrinkB=0, zorder=3))

    loop(tms[1], tms[2], upper=True)          # ECL1
    loop(tms[3], tms[4], upper=True)          # ECL2
    loop(tms[5], tms[6], upper=True)          # ECL3
    loop(tms[0], tms[1], upper=False)         # ICL1
    loop(tms[2], tms[3], upper=False)         # ICL2
    loop(tms[4], tms[5], upper=False)         # ICL3

    # N- and C-termini
    ax.plot([tms[0], tms[0], 0.55], [5.9, 7.15, 7.15], color="#333333", lw=1.3,
            solid_capstyle="round", zorder=3)
    ax.text(0.36, 7.15, "N", fontsize=6.2, fontweight="bold", va="center", ha="right")
    ax.plot([tms[6], tms[6], 9.42], [2.75, 1.42, 1.42], color="#333333", lw=1.3,
            solid_capstyle="round", zorder=3)
    ax.text(9.55, 1.42, "C", fontsize=6.2, fontweight="bold", va="center", ha="left")

    loop_labels = [
        (3.15, 6.68, "ECL1"), (5.55, 6.74, "ECL2"), (7.95, 6.68, "ECL3"),
        (1.95, 1.78, "ICL1"), (4.35, 1.78, "ICL2"), (6.75, 1.78, "ICL3"),
    ]
    for lx, ly, lt in loop_labels:
        ax.text(lx, ly, lt, ha="center", va="center", fontsize=5.0, color="#555555")

    ax.text(5.8, 8.55, "Extracellular", fontsize=5.4, color="#555555",
            style="italic", ha="center", va="center")
    ax.text(9.92, 0.62, "Intracellular", fontsize=5.4, color="#555555",
            style="italic", ha="right", va="center")

    # site legend
    ax.add_patch(Ellipse((0.42, 0.78), width=0.42, height=0.26,
                         facecolor=C_GOLD, alpha=0.30, edgecolor="#B08D00",
                         lw=0.8, ls=(0, (2.5, 1.8))))
    ax.text(0.78, 0.78, "Orthosteric site (2MeSADP, MRS2500)",
            fontsize=4.9, va="center", ha="left", color="#333333")
    ax.plot([0.42], [0.40], marker="D", ms=3.5, color=C_RED,
            markeredgecolor="white", markeredgewidth=0.3)
    ax.text(0.78, 0.40, "Lipid-facing allosteric site (BPTU)",
            fontsize=4.9, va="center", ha="left", color="#333333")


# ---------------------------------------------------------------------
# Figure 7
# ---------------------------------------------------------------------
def make_fig7():
    diseases = ["IPF", "Asthma", "T2D"]
    ev = pd.read_csv(D / "inputs" / "external_target_evidence.csv")

    fig = plt.figure(figsize=(7.1, 6.35))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.16, 0.66, 0.98],
                          hspace=0.50, wspace=0.62,
                          left=0.055, right=0.985, top=0.975, bottom=0.055)

    # ---- Panel A: topology ----
    ax_a = fig.add_subplot(gs[0, 0:2])
    draw_gpcr_topology(ax_a)
    panel_label(ax_a, "A", x=0.01, y=0.96)

    # ---- Panel B: 7XXH structure ----
    ax_b = fig.add_subplot(gs[0, 2:4])
    img_b = imread_trim(STRUCT_DIR / "p2ry1_7xxh_2mesadp.png")
    ax_b.imshow(img_b, interpolation="lanczos")
    ax_b.axis("off")
    ax_b.set_title("P2RY1\u20132MeSADP (7XXH)\ncryo-EM, 2.90 \u00c5",
                   fontsize=7.4, pad=3, linespacing=1.25)
    ax_b.annotate("2MeSADP", xy=(320, 250), xytext=(560, 55),
                  textcoords="data", fontsize=5.4, color="#B36B00",
                  fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color="#B36B00", lw=0.6,
                                  shrinkA=0, shrinkB=2))
    panel_label(ax_b, "B", x=-0.02, y=1.14)

    # ---- Panel C: 4XNV structure ----
    ax_c = fig.add_subplot(gs[0, 4:6])
    img_c = imread_trim(STRUCT_DIR / "p2ry1_4xnv_bptu.png")
    ax_c.imshow(img_c, interpolation="lanczos")
    ax_c.axis("off")
    ax_c.set_title("P2RY1\u2013BPTU (4XNV)\nX-ray, 2.20 \u00c5",
                   fontsize=7.4, pad=3, linespacing=1.25)
    ax_c.annotate("BPTU", xy=(520, 515), xytext=(465, 415),
                  textcoords="data", fontsize=5.4, color="#B36B00",
                  fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color="#B36B00", lw=0.6,
                                  shrinkA=0, shrinkB=2))
    panel_label(ax_c, "C", x=-0.02, y=1.14)

    # ---- Panel D: ligand 2D structures ----
    mol_specs = [
        ("6AD", "2MeSADP", "orthosteric agonist \u00b7 7XXH"),
        ("2ID", "MRS2500", "orthosteric antagonist \u00b7 4XNW"),
        ("BUR", "BPTU", "lipid-facing allosteric antagonist \u00b7 4XNV"),
    ]
    sub_d = gs[1, 0:6].subgridspec(1, 3, wspace=0.30)
    d_axes = []
    for j, (comp, name, role) in enumerate(mol_specs):
        png, mw, formula = draw_ligand_png(comp)
        ax_d = fig.add_subplot(sub_d[0, j])
        d_axes.append(ax_d)
        img_d = imread_trim(png)
        ax_d.imshow(img_d, interpolation="lanczos")
        ax_d.axis("off")
        ax_d.set_title(name, fontsize=7.2, fontweight="bold", pad=1)
        ax_d.text(0.5, -0.04, f"{role}\nMW {mw:.1f} \u00b7 {formula}",
                  transform=ax_d.transAxes, ha="center", va="top",
                  fontsize=5.2, color="#555555", linespacing=1.25)
    panel_label(d_axes[0], "D", x=-0.16, y=1.14)

    # ---- Panel E: ligand-bound structure coverage ----
    ax_e = fig.add_subplot(gs[2, 0:3])
    stats = {}
    for d in diseases:
        df = pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv")
        m = df.merge(ev[["display_symbol", "has_structure", "has_ligand_structure"]]
                     .add_prefix("ev_"), left_on="ot_symbol",
                     right_on="ev_display_symbol", how="left")
        cl = as_bool_series(m["is_clinical"])
        lig = m["ev_has_ligand_structure"].astype(str).str.lower().eq("true")
        any_s = m["ev_has_structure"].astype(str).str.lower().eq("true")
        stats[d] = dict(
            n=len(df), clin_n=int(cl.sum()), non_n=int((~cl).sum()),
            clin_lig=100 * lig[cl].mean(), non_lig=100 * lig[~cl].mean(),
            clin_any=100 * any_s[cl].mean(), non_any=100 * any_s[~cl].mean(),
        )

    x = np.arange(3)
    w = 0.34
    vals_clin = [stats[d]["clin_lig"] for d in diseases]
    vals_non = [stats[d]["non_lig"] for d in diseases]
    bars1 = ax_e.bar(x - w / 2 - 0.01, vals_clin, w, color=C_RED, edgecolor="white",
                     linewidth=0.65, zorder=3, label="Clinical")
    bars2 = ax_e.bar(x + w / 2 + 0.01, vals_non, w, color=C_LGREY, edgecolor="white",
                     linewidth=0.65, zorder=3, label="Non-clinical")
    for xi, v in zip(x - w / 2 - 0.01, vals_clin):
        ax_e.text(xi, v - 3.0, f"{v:.0f}", ha="center", va="top", fontsize=5.8,
                  color="white")
    for xi, v in zip(x + w / 2 + 0.01, vals_non):
        ax_e.text(xi, v - 3.0, f"{v:.0f}", ha="center", va="top", fontsize=5.8,
                  color="#333333")
    # any-structure % as open diamonds
    ax_e.scatter(x - w / 2 - 0.01, [stats[d]["clin_any"] for d in diseases],
                 marker="D", s=13, facecolors="white", edgecolors="#222222",
                 linewidths=0.7, zorder=5)
    ax_e.scatter(x + w / 2 + 0.01, [stats[d]["non_any"] for d in diseases],
                 marker="D", s=13, facecolors="white", edgecolors="#222222",
                 linewidths=0.7, zorder=5)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([f"{d}\nn={stats[d]['n']}" for d in diseases], fontsize=6.8)
    ax_e.set_ylim(0, 114)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_ylabel("% of targets", fontsize=7.4)
    ax_e.set_title("Ligand-bound structure coverage", fontsize=8, pad=4)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_RED, edgecolor="white"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_LGREY, edgecolor="white"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white",
               markeredgecolor="#222222", markersize=3.8),
    ]
    ax_e.legend(handles, ["Clinical (ligand-bound)", "Non-clinical (ligand-bound)",
                          "Any structure"],
                loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=3,
                frameon=False, fontsize=5.5, handlelength=1.0, columnspacing=0.9,
                handletextpad=0.35)
    panel_label(ax_e, "E", x=-0.14, y=1.07)

    # ---- Panel F: structural-chemical knowledge map (T2D) ----
    ax_f = fig.add_subplot(gs[2, 3:6])
    t2d = pd.read_csv(D / "t2d_debias_ranking.csv")
    lx = np.log1p(pd.to_numeric(t2d["n_potent_ligands"], errors="coerce").fillna(0).to_numpy())
    ly = np.log1p(pd.to_numeric(t2d["n_pdb"], errors="coerce").fillna(0).to_numpy())
    cl = as_bool_series(t2d["is_clinical"]).to_numpy()
    ax_f.scatter(lx[~cl], ly[~cl], s=8.5, c=C_LGREY, alpha=0.70, edgecolors="white",
                 linewidths=0.28, zorder=2)
    ax_f.scatter(lx[cl], ly[cl], s=10.5, c=C_RED, alpha=0.80, edgecolors="white",
                 linewidths=0.28, zorder=3)
    rho = float(pd.Series(lx).rank().corr(pd.Series(ly).rank()))
    ann = {
        "ADORA2A": (-52, 6), "ADRB2": (-48, -10), "GLP1R": (8, -9),
        "OPRM1": (6, 8), "DRD2": (6, 2), "P2RY1": (6, -11),
    }
    for sym, off in ann.items():
        row = t2d[t2d["ot_symbol"] == sym].iloc[0]
        px = float(np.log1p(row["n_potent_ligands"]))
        py = float(np.log1p(row["n_pdb"]))
        if sym == "P2RY1":
            ax_f.scatter([px], [py], marker="D", s=50, facecolor=C_VIOLET,
                         edgecolor="white", linewidth=0.85, zorder=6)
            ax_f.annotate(sym, (px, py), xytext=off, textcoords="offset points",
                          fontsize=5.7, color=C_VIOLET, fontweight="bold",
                          arrowprops=dict(arrowstyle="-", color=C_VIOLET, lw=0.6))
        else:
            ax_f.annotate(sym, (px, py), xytext=off, textcoords="offset points",
                          fontsize=5.4, color="#333333",
                          arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
    ax_f.text(0.03, 0.96, f"Spearman r = {rho:.2f}\nn = {len(t2d)} targets",
              transform=ax_f.transAxes, va="top", ha="left", fontsize=6.2,
              color="#222222")
    ax_f.set_xlim(-0.3, 9.8)
    ax_f.set_ylim(-0.25, 6.0)
    ax_f.set_xlabel("log1p(potent ligands)", fontsize=7.4)
    ax_f.set_ylabel("log1p(PDB structures)", fontsize=7.4)
    ax_f.set_title("Structural\u2013chemical knowledge map (T2D)", fontsize=8, pad=4)
    handles_f = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_LGREY,
               markersize=4.0, label="Non-clinical"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RED,
               markersize=4.0, label="Clinical"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_VIOLET,
               markeredgecolor="white", markersize=4.0, label="P2RY1"),
    ]
    ax_f.legend(handles=handles_f, loc="lower right", frameon=False, fontsize=5.4,
                handletextpad=0.25, labelspacing=0.2, borderaxespad=0.3)
    panel_label(ax_f, "F", x=-0.14, y=1.07)

    save_all(fig, "Figure7_p2ry1_structure_molecule", OUTDIR)


# ---------------------------------------------------------------------
# Figure S5: knowledge concentration, overlap, class and clinical stage
# ---------------------------------------------------------------------
def make_figS5():
    diseases = ["IPF", "Asthma", "T2D"]
    frames = {d: pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv") for d in diseases}
    ev = pd.read_csv(D / "inputs" / "external_target_evidence.csv")

    fig = plt.figure(figsize=(7.1, 5.75))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42,
                          left=0.085, right=0.985, top=0.955, bottom=0.115)

    # ---- Panel A: Lorenz curves (T2D) ----
    ax = fig.add_subplot(gs[0, 0])
    df = frames["T2D"]
    comps = [("n_ligands", "Ligands", C_BLUE),
             ("n_potent_ligands", "Potent ligands", C_TEAL),
             ("lit_n", "Literature", C_VIOLET),
             ("n_pdb", "PDB structures", C_RED)]
    for col, lab, color in comps:
        vals = np.sort(pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy())
        cum = np.cumsum(vals) / vals.sum()
        frac = np.arange(1, len(vals) + 1) / len(vals)
        x = np.r_[0, frac]
        y = np.r_[0, cum]
        ax.plot(x, y, color=color, lw=1.5, label=f"{lab} (Gini {gini(vals):.2f})")
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Cumulative share of targets (sorted by count)", fontsize=7.2)
    ax.set_ylabel("Cumulative share of count", fontsize=7.2)
    ax.set_title("Knowledge volume is concentrated in a few targets",
                 fontsize=8, pad=4)
    ax.legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=1.2,
              borderaxespad=0.3, labelspacing=0.25)
    ax.axvline(0.9, color="#BBBBBB", lw=0.65, ls=(0, (2, 2)), zorder=0)
    ax.text(0.985, 0.05, "top 10% of targets", rotation=90, ha="right",
            va="bottom", fontsize=5.0, color="#888888")
    panel_label(ax, "A", x=-0.15, y=1.07)

    # ---- Panel B: UpSet overlap across the three diseases ----
    sub = gs[0, 1].subgridspec(2, 2, width_ratios=[0.22, 0.78],
                               height_ratios=[0.68, 0.32],
                               hspace=0.06, wspace=0.05)
    ax_bar = fig.add_subplot(sub[0, 1])
    ax_set = fig.add_subplot(sub[1, 0])
    ax_mat = fig.add_subplot(sub[1, 1])

    names = ["IPF", "Asthma", "T2D"]
    sets = {d: set(frames[d]["ot_symbol"].astype(str)) for d in diseases}
    combos = []
    for r in range(1, 4):
        for c in combinations(range(3), r):
            inter = set.intersection(*[sets[names[i]] for i in c])
            rest = [sets[names[i]] for i in range(3) if i not in c]
            others = set.union(*rest) if rest else set()
            combos.append((c, len(inter - others)))
    combos.sort(key=lambda t: -t[1])
    xs = np.arange(len(combos))
    sizes = [v for _, v in combos]
    ax_bar.bar(xs, sizes, color=C_BLUE, width=0.62, edgecolor="white", lw=0.55,
               zorder=3)
    for xi, v in zip(xs, sizes):
        ax_bar.text(xi, v + 1.8, str(v), ha="center", va="bottom", fontsize=5.8,
                    color="#333333")
    ax_bar.set_xlim(-0.6, len(combos) - 0.4)
    ax_bar.set_ylim(0, max(sizes) * 1.32)
    ax_bar.set_xticks([])
    ax_bar.set_ylabel("Targets", fontsize=7.2)
    ax_bar.set_title("Cross-disease target overlap", fontsize=8, pad=4)
    n_all3 = [v for c, v in combos if len(c) == 3][0]
    clin_sets = {d: set(frames[d].loc[as_bool_series(frames[d]["is_clinical"]),
                                     "ot_symbol"].astype(str)) for d in diseases}
    all3_clin = len(clin_sets["IPF"] & clin_sets["Asthma"] & clin_sets["T2D"])
    ax_bar.text(0.98, 0.93, f"all three: {n_all3} targets\n({all3_clin} clinical)",
                transform=ax_bar.transAxes, ha="right", va="top", fontsize=5.4,
                color="#333333", linespacing=1.2)

    ypos = np.arange(3)
    ax_set.barh(ypos, [len(sets[n]) for n in names], color=C_BLUE2,
                height=0.55, zorder=3)
    ax_set.set_yticks(ypos)
    ax_set.set_yticklabels(names, fontsize=6.2)
    ax_set.invert_yaxis()
    ax_set.set_xlim(0, max(len(sets[n]) for n in names) * 1.35)
    for i, n in enumerate(names):
        ax_set.text(len(sets[n]) + 5, i, str(len(sets[n])), va="center", ha="left",
                    fontsize=5.8, color="#333333")
    ax_set.set_xticks([])
    for sp in ax_set.spines.values():
        sp.set_visible(False)
    ax_set.tick_params(axis="y", length=0)

    for j, (c, v) in enumerate(combos):
        if len(c) > 1:
            ax_mat.plot([j, j], [min(c), max(c)], color="#333333", lw=1.2, zorder=1)
        for i in range(3):
            if i in c:
                ax_mat.scatter(j, i, s=30, color="#333333", zorder=3)
            else:
                ax_mat.scatter(j, i, s=13, facecolors="none", edgecolors="#D8D8D8",
                               linewidths=0.65, zorder=2)
    ax_mat.set_xlim(-0.6, len(combos) - 0.4)
    ax_mat.set_ylim(2.6, -0.6)
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])
    for sp in ax_mat.spines.values():
        sp.set_visible(False)
    ax_bar.text(-0.43, 1.16, "B", transform=ax_bar.transAxes, fontsize=9.5,
                fontweight="bold", va="bottom", ha="left")

    # ---- Panel C: GPCR class composition ----
    ax = fig.add_subplot(gs[1, 0])
    class_order = ["SmallMol", "Peptide", "Orphan", "Class B1", "Opsin", "Unclassified"]
    class_colors = {"SmallMol": C_BLUE, "Peptide": C_TEAL, "Orphan": C_LGREY,
                    "Class B1": C_VIOLET, "Opsin": "#E0B000", "Unclassified": "#E8E8E8"}
    dark_text = {"Orphan", "Opsin", "Unclassified"}
    present = set()
    for i, d in enumerate(diseases):
        m = frames[d].merge(ev[["display_symbol", "class_l2"]],
                            left_on="ot_symbol", right_on="display_symbol", how="left")
        vc = m["class_l2"].fillna("Unclassified").value_counts()
        left = 0
        for cat in class_order:
            cnt = int(vc.get(cat, 0))
            if cnt == 0:
                continue
            present.add(cat)
            ax.barh(i, cnt, left=left, color=class_colors[cat], edgecolor="white",
                    height=0.62, lw=0.65, zorder=3)
            if cnt >= 12:
                ax.text(left + cnt / 2, i, str(cnt), ha="center", va="center",
                        fontsize=5.7,
                        color="#222222" if cat in dark_text else "white")
            left += cnt
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{d} ({len(frames[d])})" for d in diseases], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Targets (n)", fontsize=7.2)
    ax.set_title("GPCR class composition", fontsize=8, pad=4)
    ax.set_xlim(0, 238)
    handles = [Patch(facecolor=class_colors[c], edgecolor="white", label=c)
               for c in class_order if c in present]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              ncol=6, frameon=False, fontsize=5.5, handlelength=0.9,
              columnspacing=0.8, handletextpad=0.35)
    panel_label(ax, "C", x=-0.15, y=1.07)

    # ---- Panel D: clinical development stage ----
    ax = fig.add_subplot(gs[1, 1])
    stage_order = ["Approved", "Phase 3", "Phase 2", "Phase 1", "Unknown", "Not clinical"]
    stage_colors = {"Approved": "#0F4D92", "Phase 3": "#3775BA", "Phase 2": C_TEAL,
                    "Phase 1": "#8BCF8B", "Unknown": C_LGREY, "Not clinical": "#EDEDED"}

    def stage_cat(v):
        if pd.isna(v):
            return "Not clinical"
        v = str(v).upper()
        if v == "APPROVAL":
            return "Approved"
        if v in ("PHASE_3", "PHASE_2_3"):
            return "Phase 3"
        if v in ("PHASE_2", "PHASE_1_2"):
            return "Phase 2"
        if v in ("PHASE_1", "EARLY_PHASE_1"):
            return "Phase 1"
        if v == "UNKNOWN":
            return "Unknown"
        return "Not clinical"

    for i, d in enumerate(diseases):
        vc = frames[d]["clinical_max_stage"].map(stage_cat).value_counts()
        left = 0
        for cat in stage_order:
            cnt = int(vc.get(cat, 0))
            if cnt == 0:
                continue
            ax.barh(i, cnt, left=left, color=stage_colors[cat], edgecolor="white",
                    height=0.62, lw=0.65, zorder=3)
            if cnt >= 6:
                if cat in ("Approved", "Phase 3", "Phase 2"):
                    tcol = "white"
                else:
                    tcol = "#222222"
                ax.text(left + cnt / 2, i, str(cnt), ha="center", va="center",
                        fontsize=5.2, color=tcol)
            left += cnt
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{d} ({len(frames[d])})" for d in diseases], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Targets (n)", fontsize=7.2)
    ax.set_title("Clinical development stage by disease", fontsize=8, pad=4)
    ax.set_xlim(0, 238)
    handles = [Patch(facecolor=stage_colors[c], edgecolor="#CCCCCC", label=c)
               for c in stage_order]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              ncol=6, frameon=False, fontsize=5.5, handlelength=0.9,
              columnspacing=0.8, handletextpad=0.35)
    panel_label(ax, "D", x=-0.15, y=1.07)

    save_all(fig, "FigureS5_knowledge_concentration_overlap", OUTDIR)


# ---------------------------------------------------------------------
# Figure S6: approved-drug annotation and mechanism landscape (ChEMBL)
# ---------------------------------------------------------------------
def knowledge_index(df):
    vals = []
    for c in ["n_ligands", "n_potent_ligands", "lit_n", "n_pdb"]:
        vals.append(np.log1p(pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float).to_numpy()))
    return np.sum(np.vstack(vals), axis=0)


# Canonical SMILES (ChEMBL) used as an offline fallback when the API is flaky.
DRUG_SMILES_FALLBACK = {
    "CHEMBL714": "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",          # albuterol
    "CHEMBL134": "Clc1cccc(Cl)c1NC1=NCCN1",                 # clonidine
    "CHEMBL505": "CN(C)CCC(c1ccc(Cl)cc1)c1ccccn1",          # chlorpheniramine
    "CHEMBL80": "C=CCN1CC[C@]23c4c5ccc(O)c4O[C@H]2C(=O)CC[C@@]3(O)[C@H]1C5",  # naloxone
}


def fetch_chembl_smiles(chembl_id):
    cache = LIG_DIR / "chembl" / f"{chembl_id}.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            smi = data["molecule_structures"]["canonical_smiles"]
            if smi:
                return smi
        except Exception:
            pass
    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json"
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read().decode("utf-8")
            data = json.loads(raw)
            smi = data["molecule_structures"]["canonical_smiles"]
            cache.write_text(raw, encoding="utf-8")
            return smi
        except Exception:
            continue
    if chembl_id in DRUG_SMILES_FALLBACK:
        return DRUG_SMILES_FALLBACK[chembl_id]
    raise RuntimeError(f"Could not fetch SMILES for {chembl_id}")


def draw_smiles_png(smiles, stem, width=1200, height=760):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 3.0
    opts.padding = 0.07
    opts.clearBackground = True
    opts.minFontSize = 16
    opts.maxFontSize = 24
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    out = LIG_DIR / f"{stem}_2d.png"
    out.write_bytes(drawer.GetDrawingText())
    return out


def make_figS6():
    t2d = pd.read_csv(D / "t2d_debias_ranking.csv")
    mech = pd.read_csv(D / "inputs" / "chembl_mechanisms_gpcr.csv")
    m = mech.merge(t2d[["uniprot", "ot_symbol", "is_clinical", "is_approved"]],
                   on="uniprot", how="inner")

    fig = plt.figure(figsize=(7.1, 5.85))
    gs = fig.add_gridspec(2, 2, hspace=0.56, wspace=0.46,
                          left=0.085, right=0.985, top=0.955, bottom=0.07)

    # ---- Panel A: top targets by approved-drug count ----
    ax = fig.add_subplot(gs[0, 0])
    ap = m[m["max_phase"] == 4].groupby("ot_symbol").size().sort_values(ascending=False)
    top = ap.head(12)
    y = np.arange(len(top))
    ax.hlines(y, 0, top.values, color=C_BLUE, lw=1.15, alpha=0.55, zorder=1)
    ax.scatter(top.values, y, s=30, color=C_BLUE, edgecolor="white",
               linewidth=0.5, zorder=3)
    for i, v in enumerate(top.values):
        ax.text(v + 1.3, i, str(int(v)), va="center", ha="left", fontsize=5.8,
                color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(top.index, fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 74)
    ax.set_xlabel("Approved drugs annotated (ChEMBL, any indication)", fontsize=6.9)
    ax.set_title("Targets with the most approved drugs", fontsize=8, pad=4)
    ax.grid(axis="x", color="#ECECEC", lw=0.55, zorder=0)
    ax.set_axisbelow(True)
    panel_label(ax, "A", x=-0.20, y=1.07)

    # ---- Panel B: approved-drug count vs knowledge-volume index ----
    ax = fig.add_subplot(gs[0, 1])
    t2d["n_approved_chembl"] = t2d["ot_symbol"].map(ap).fillna(0).astype(int)
    K = knowledge_index(t2d)
    apc = t2d["n_approved_chembl"].to_numpy()
    clin = as_bool_series(t2d["is_clinical"]).to_numpy()
    yv = np.log1p(apc)
    ax.scatter(K[~clin], yv[~clin], s=8.5, c=C_LGREY, alpha=0.70,
               edgecolors="white", linewidths=0.28, zorder=2)
    ax.scatter(K[clin], yv[clin], s=10.5, c=C_RED, alpha=0.80,
               edgecolors="white", linewidths=0.28, zorder=3)
    rho = float(pd.Series(K).rank().corr(pd.Series(yv).rank()))
    for sym, off in {"DRD2": (-40, 5), "GLP1R": (6, -9), "P2RY1": (-38, 6)}.items():
        row = t2d[t2d["ot_symbol"] == sym].iloc[0]
        px = float(knowledge_index(t2d[t2d["ot_symbol"] == sym])[0])
        py = float(np.log1p(row["n_approved_chembl"]))
        if sym == "P2RY1":
            ax.scatter([px], [py], marker="D", s=48, facecolor=C_VIOLET,
                       edgecolor="white", linewidth=0.85, zorder=6)
            ax.annotate(sym, (px, py), xytext=off, textcoords="offset points",
                        fontsize=5.7, color=C_VIOLET, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=C_VIOLET, lw=0.6))
        else:
            ax.annotate(sym, (px, py), xytext=off, textcoords="offset points",
                        fontsize=5.4, color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
    ax.text(0.03, 0.96, f"Spearman r = {rho:.2f}\nn = {len(t2d)} targets",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.2,
            color="#222222")
    handles_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_LGREY,
               markersize=4.0, label="Non-clinical"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RED,
               markersize=4.0, label="Clinical"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_VIOLET,
               markeredgecolor="white", markersize=4.0, label="P2RY1"),
    ]
    ax.legend(handles=handles_b, loc="upper left", bbox_to_anchor=(0.02, 0.80),
              frameon=False, fontsize=5.4, handletextpad=0.25, labelspacing=0.2,
              borderaxespad=0.0)
    ax.set_xlim(4.2, 28.6)
    ax.set_ylim(-0.25, 4.6)
    ax.set_xlabel("Knowledge-volume index", fontsize=7.2)
    ax.set_ylabel("log1p(approved drugs)", fontsize=7.2)
    ax.set_title("Drug annotation tracks knowledge volume", fontsize=8, pad=4)
    panel_label(ax, "B", x=-0.16, y=1.07)

    # ---- Panel C: mechanism action-type composition by max phase ----
    ax = fig.add_subplot(gs[1, 0])

    def act_group(a):
        a = str(a).upper()
        if a == "ANTAGONIST":
            return "Antagonist"
        if a == "AGONIST":
            return "Agonist"
        if a == "PARTIAL AGONIST":
            return "Partial agonist"
        return "Other / modulator"

    mech["act_grp"] = mech["action_type"].map(act_group)
    phases = [1, 2, 3, 4]
    groups = ["Antagonist", "Agonist", "Partial agonist", "Other / modulator"]
    gcols = {"Antagonist": C_BLUE, "Agonist": C_TEAL,
             "Partial agonist": C_VIOLET, "Other / modulator": C_LGREY}
    ct = pd.crosstab(mech["max_phase"], mech["act_grp"]).reindex(phases).fillna(0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    for i, ph in enumerate(phases):
        left = 0.0
        for g in groups:
            v = float(pct.loc[ph, g])
            if v <= 0:
                continue
            ax.barh(i, v, left=left, color=gcols[g], edgecolor="white",
                    height=0.62, lw=0.65, zorder=3)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        fontsize=5.5, color="white" if g != "Other / modulator" else "#222222")
            left += v
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels([f"Phase {p} (n={int(ct.loc[p].sum())})" for p in phases], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mechanism records (%)", fontsize=7.0)
    ax.set_title("Action-type composition by maximum phase", fontsize=8, pad=4)
    handles = [Patch(facecolor=gcols[g], edgecolor="white", label=g) for g in groups]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              ncol=2, frameon=False, fontsize=5.5, handlelength=0.9,
              columnspacing=1.0, handletextpad=0.35)
    panel_label(ax, "C", x=-0.22, y=1.07)

    # ---- Panel D: representative approved GPCR drugs ----
    drug_specs = [
        ("CHEMBL714", "Albuterol", "ADRB2"),
        ("CHEMBL134", "Clonidine", "ADRA2A"),
        ("CHEMBL505", "Chlorpheniramine", "HRH1"),
        ("CHEMBL80", "Naloxone", "OPRM1"),
    ]
    ax_dp = fig.add_subplot(gs[1, 1])
    ax_dp.axis("off")
    ax_dp.set_title("Representative approved GPCR drugs", fontsize=8, pad=4)
    panel_label(ax_dp, "D", x=0.02, y=1.07)
    sub_d = gs[1, 1].subgridspec(2, 2, wspace=0.22, hspace=0.30)
    d_axes = []
    for j, (cid, name, target) in enumerate(drug_specs):
        smiles = fetch_chembl_smiles(cid)
        png = draw_smiles_png(smiles, cid)
        ax_d = fig.add_subplot(sub_d[j // 2, j % 2])
        d_axes.append(ax_d)
        img = imread_trim(png)
        ax_d.imshow(img, interpolation="lanczos")
        ax_d.axis("off")
        ax_d.text(0.5, -0.02, f"{name} \u2192 {target}", transform=ax_d.transAxes,
                  ha="center", va="top", fontsize=5.9, color="#111111",
                  fontweight="bold")
        ax_d.text(0.5, -0.20, cid, transform=ax_d.transAxes, ha="center",
                  va="top", fontsize=5.0, color="#666666")

    save_all(fig, "FigureS6_drug_mechanism_landscape", OUTDIR)


if __name__ == "__main__":
    make_fig7()
    make_figS5()
    make_figS6()
    print("saved structural / chemical figures")
