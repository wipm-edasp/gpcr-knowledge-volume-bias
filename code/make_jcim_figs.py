#!/usr/bin/env python3
"""Generate information-dense JCIM / Journal of Cheminformatics-style figures.

Outputs:
  discovery/fig_cross_disease_debias.{png,pdf,svg}
  discovery/fig_t2d_debias_benchmark.{png,pdf,svg}
  discovery/fig_p2ry1_public_islet.{png,pdf,svg}
  discovery/fig_disease_tractability_landscape.{png,pdf,svg}
  discovery/fig_knowledge_volume_sensitivity.{png,pdf,svg}
  discovery/fig_debias_rank_shift.{png,pdf,svg}
  manuscript/figures/FigureS3_knowledge_correlation_heatmap.{png,pdf,svg}
  manuscript/figures/FigureS4_auroc_heatmap.{png,pdf,svg}
  manuscript/figures/FigureS1_gpcrdb_workflow.{png,pdf,svg}
  manuscript/figures/FigureS2_gpcrdb_content.{png,pdf,svg}

The main figures use target-level scatter, precision-recall/ROC curves,
rank trajectories, donor-level distributions, cell-type dot plots and
annotated heatmaps rather than simple bar charts.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
D = Path(os.environ.get("GPCR_DATA_DIR", ROOT / "discovery"))
OUTDIR = Path(os.environ.get("GPCR_OUT_DIR", D))
FIGDIR = Path(os.environ.get("GPCR_SI_FIG_DIR", OUTDIR))
OUTDIR.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)


def p2ry1_json_path():
    candidates = [D / "public_islet" / "p2ry1_public_islet_summary.json",
                  D / "p2ry1_public_islet_summary.json"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("p2ry1_public_islet_summary.json not found in " + str(D))


# Okabe-Ito / publication-safe semantic palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#7F7F7F"
C_LGREY = "#BDBDBD"
C_RED = "#B04A3A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def panel_label(ax, label, x=-0.12, y=1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "p = NA"
    if p < 0.001:
        return f"p = {p:.1e}"
    if p < 0.1:
        return f"p = {p:.3f}"
    return f"p = {p:.3f}"


def save_all(fig, stem, outdir):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight")
    # Journal-quality TIFF: 600 dpi, LZW lossless compression
    fig.savefig(outdir / f"{stem}.tif", bbox_inches="tight", dpi=600,
                format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def as_bool_series(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "yes"])


def knowledge_index(df):
    vals = []
    for c in ["n_ligands", "n_potent_ligands", "lit_n", "n_pdb"]:
        vals.append(np.log1p(pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float).to_numpy()))
    return np.sum(np.vstack(vals), axis=0)


def spearman_r(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def ols_residual(y, X):
    """OLS with intercept; returns residual, R-squared and fitted values."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    Xb = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    fit = Xb @ coef
    resid = y - fit
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return resid, r2, fit


def auroc_score(y, score):
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    pos = score[y]
    neg = score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    cmp = pos[:, None] - neg[None, :]
    return float((np.sum(cmp > 0) + 0.5 * np.sum(cmp == 0)) / (len(pos) * len(neg)))


def pr_curve(y, score):
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(ys.sum()), 1)
    return np.r_[0.0, recall], np.r_[1.0, precision]


def roc_curve(y, score):
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tpr = np.cumsum(ys) / max(int(ys.sum()), 1)
    fpr = np.cumsum(~ys) / max(int((~ys).sum()), 1)
    return np.r_[0.0, fpr], np.r_[0.0, tpr]


# ---------------------------------------------------------------------
# Figure 1. Cross-disease knowledge-volume coupling and clinical recovery
# ---------------------------------------------------------------------
def make_fig1():
    s = json.load(open(D / "cross_disease_debias_summary.json", encoding="utf-8"))
    diseases = ["IPF", "Asthma", "T2D"]
    pr_scores = [
        ("balanced_score_50", "Balanced", C_BLUE),
        ("resid_balanced", "Resid. balanced", C_GREEN),
        ("tractability_score", "Tractability", C_RED),
        ("bio_no_lit", "Bio no lit.", C_ORANGE),
        ("resid_bio_no_lit", "Resid. bio no lit.", C_GRAY),
    ]

    fig = plt.figure(figsize=(7.1, 5.45))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.52, wspace=0.40)
    top_axes = []
    bottom_axes = []

    for j, d in enumerate(diseases):
        df = pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv")
        know = knowledge_index(df)
        clin = as_bool_series(df["is_clinical"]).to_numpy()
        y = df["balanced_score_50"].astype(float).to_numpy()
        ax = fig.add_subplot(gs[0, j])
        top_axes.append(ax)
        ax.scatter(know, y, s=8.5, c=np.where(clin, C_VERM, C_LGREY),
                   alpha=0.72, edgecolors="white", linewidths=0.22, zorder=3)
        coef = np.polyfit(know, y, 1)
        xx = np.linspace(know.min(), know.max(), 120)
        ax.plot(xx, coef[0] * xx + coef[1], color=C_BLUE, lw=0.85, zorder=4)
        r = s["diseases"][d]["knowledge_volume_correlation"]["balanced_score_50"]["spearman_r"]
        npos = int(s["diseases"][d]["positives"]["is_clinical"])
        ax.text(0.04, 0.96, f"Spearman r = {r:.2f}\nclinical n = {npos}",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.2, color="#222222")
        ax.set_title(d, fontsize=8, pad=4)
        ax.set_xlabel("Knowledge-volume index", fontsize=7.1)
        if j == 0:
            ax.set_ylabel("Balanced score", fontsize=7.4)
        ax.set_ylim(0, 1.03)
        panel_label(ax, "ABC"[j], x=-0.18 if j == 0 else -0.14)
        if j == 0:
            handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C_VERM,
                              markeredgecolor="white", markersize=4.5, label="Clinical target"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor=C_LGREY,
                              markeredgecolor="white", markersize=4.5, label="Other target")]
            ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=5.8,
                      handletextpad=0.2, borderaxespad=0.2)

        # Precision-recall panel for any-clinical targets
        ax2 = fig.add_subplot(gs[1, j])
        bottom_axes.append(ax2)
        yclin = as_bool_series(df["is_clinical"]).to_numpy()
        for sc, lab, col in pr_scores:
            rec, prec = pr_curve(yclin, df[sc].astype(float).to_numpy())
            ax2.step(rec, prec, where="post", color=col, lw=1.0,
                     label=lab if j == 0 else None)
        prev = yclin.mean()
        ax2.axhline(prev, color="#555555", lw=0.55, ls=(0, (3, 2)), zorder=0)
        ax2.text(0.98, prev + 0.025, f"prevalence {prev:.2f}", ha="right", va="bottom",
                 fontsize=5.7, color="#555555")
        m = s["diseases"][d]["metrics"]["is_clinical"]
        ax2.text(0.04, 0.05,
                 f"AP: balanced {m['balanced_score_50']['ap']:.2f} to resid. {m['resid_balanced']['ap']:.2f}",
                 transform=ax2.transAxes, fontsize=5.8, color="#222222")
        ax2.set_xlim(0, 1.02)
        ax2.set_ylim(0, 1.02)
        ax2.set_xlabel("Recall (any-clinical targets)", fontsize=7.1)
        if j == 0:
            ax2.set_ylabel("Precision", fontsize=7.4)
        panel_label(ax2, "DEF"[j], x=-0.18 if j == 0 else -0.14)

    handles, labels = bottom_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.004), handlelength=1.0, columnspacing=0.75,
               labelspacing=0.25, fontsize=6.0)
    fig.tight_layout(rect=[0, 0.105, 1, 1])
    save_all(fig, "fig_cross_disease_debias", OUTDIR)


# ---------------------------------------------------------------------
# Figure 2. T2D de-biasing benchmark, P2RY1 ranks and clinical recovery
# ---------------------------------------------------------------------
def make_fig2():
    s = json.load(open(D / "t2d_debias_summary.json", encoding="utf-8"))
    df = pd.read_csv(D / "t2d_debias_ranking.csv")
    know = knowledge_index(df)
    clin = as_bool_series(df["is_clinical"]).to_numpy()
    appr = as_bool_series(df["is_approved"]).to_numpy()
    prows = df[df["ot_symbol"] == "P2RY1"]
    if prows.empty:
        raise ValueError("P2RY1 not found in t2d_debias_ranking.csv")
    prow = prows.iloc[0]
    p_index = df.index[df["ot_symbol"] == "P2RY1"][0]

    fig = plt.figure(figsize=(7.1, 5.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], hspace=0.54, wspace=0.38)

    # Panel A: T2D target landscape
    ax = fig.add_subplot(gs[0, 0])
    y = df["balanced_score_50"].astype(float).to_numpy()
    ax.scatter(know, y, s=8.5, c=np.where(clin, C_VERM, C_LGREY),
               alpha=0.70, edgecolors="white", linewidths=0.22, zorder=3)
    coef = np.polyfit(know, y, 1)
    xx = np.linspace(know.min(), know.max(), 120)
    ax.plot(xx, coef[0] * xx + coef[1], color=C_BLUE, lw=0.85, zorder=4)
    px = know[p_index]
    py = float(prow["balanced_score_50"])
    ax.scatter([px], [py], s=58, marker="D", facecolor=C_BLUE, edgecolor="white",
               linewidth=0.8, zorder=6)
    ax.annotate("P2RY1", xy=(px, py), xytext=(-46, -20), textcoords="offset points",
                fontsize=6.4, color=C_BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.55))
    r = s["knowledge_volume_correlation"]["balanced_score_50"]["spearman_r"]
    ax.text(0.04, 0.96, f"Spearman r = {r:.2f}\nn = {len(df)} targets",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.2, color="#222222")
    ax.set_xlabel("Knowledge-volume index", fontsize=7.2)
    ax.set_ylabel("Balanced score", fontsize=7.5)
    ax.set_ylim(0, 1.03)
    ax.set_title("T2D score landscape", fontsize=8, pad=4)
    panel_label(ax, "A", x=-0.17)

    # Panel B: rank trajectories for top-20 disease-score targets
    ax = fig.add_subplot(gs[0, 1])
    schemes = [
        ("Disease", "rank_disease_score"),
        ("Balanced", "rank_balanced_score_50"),
        ("Bio no lit.", "rank_bio_no_lit"),
        ("Resid. balanced", "rank_resid_balanced"),
        ("Tractability", "rank_tractability_score"),
    ]
    xvals = np.arange(len(schemes))
    top20 = df[df["rank_disease_score"].astype(float) <= 20]
    for _, row in top20.iterrows():
        vals = [float(row[col]) for _, col in schemes]
        lw = 0.38
        alpha = 0.22
        if str(row["ot_symbol"]) == "P2RY1":
            continue
        ax.plot(xvals, vals, color=C_GRAY, lw=lw, alpha=alpha, zorder=1)
    # highlight approved targets in the top-20 set
    for _, row in top20.iterrows():
        if str(row["ot_symbol"]) == "P2RY1":
            continue
        if as_bool_series(pd.Series([row["is_approved"]])).iloc[0]:
            vals = [float(row[col]) for _, col in schemes]
            ax.plot(xvals, vals, color=C_BLUE, lw=0.55, alpha=0.35, zorder=2)
    pvals = [float(prow[col]) for _, col in schemes]
    ax.plot(xvals, pvals, color=C_BLUE, lw=1.55, marker="o", ms=4.2,
            markeredgecolor="white", markeredgewidth=0.5, zorder=6)
    for xi, pv in zip(xvals, pvals):
        ax.text(xi + 0.07, pv, f"{int(pv)}", va="center", ha="left",
                fontsize=5.9, color=C_BLUE)
    ax.axhspan(1, 20, color=C_BLUE, alpha=0.08, zorder=0)
    ax.text(4.08, 10.5, "top 20", fontsize=5.7, color=C_GRAY, va="center", ha="left")
    ax.set_xlim(-0.2, 4.55)
    ax.set_ylim(51, 1)
    ax.set_yticks([1, 10, 20, 30, 40, 50])
    ax.set_xticks(xvals)
    ax.set_xticklabels([lab for lab, _ in schemes], rotation=24, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Target rank (1 = top)", fontsize=7.5)
    ax.set_title("P2RY1 rank trajectory", fontsize=8, pad=4)
    panel_label(ax, "B", x=-0.17)

    # Panel C: precision-recall curves for any-clinical T2D targets
    ax = fig.add_subplot(gs[1, 0])
    score_specs = [
        ("balanced_score_50", "Balanced", C_BLUE),
        ("resid_balanced", "Resid. balanced", C_GREEN),
        ("tractability_score", "Tractability", C_RED),
        ("bio_no_lit", "Bio no lit.", C_ORANGE),
        ("resid_bio_no_lit", "Resid. bio no lit.", C_GRAY),
        ("genetic_score", "Genetic", C_PURPLE),
    ]
    yclin = clin
    for sc, lab, col in score_specs:
        rec, prec = pr_curve(yclin, df[sc].astype(float).to_numpy())
        ax.step(rec, prec, where="post", color=col, lw=1.0, label=lab)
    prev = yclin.mean()
    ax.axhline(prev, color="#555555", lw=0.55, ls=(0, (3, 2)), zorder=0)
    ax.text(0.98, prev + 0.025, f"prevalence {prev:.2f}", ha="right", va="bottom",
            fontsize=5.7, color="#555555")
    m = s["metrics"]["is_clinical"]
    ax.text(0.04, 0.05,
            f"AP: balanced {m['balanced_score_50']['ap']:.2f} to resid. {m['resid_balanced']['ap']:.2f}",
            transform=ax.transAxes, fontsize=5.9, color="#222222")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (any-clinical targets)", fontsize=7.2)
    ax.set_ylabel("Precision", fontsize=7.5)
    panel_label(ax, "C", x=-0.17)

    # Panel D: ROC curves for approved T2D targets
    ax = fig.add_subplot(gs[1, 1])
    for sc, lab, col in score_specs:
        fpr, tpr = roc_curve(appr, df[sc].astype(float).to_numpy())
        ax.step(fpr, tpr, where="post", color=col, lw=1.0)
    ax.plot([0, 1], [0, 1], color="#555555", lw=0.55, ls=(0, (3, 2)), zorder=0)
    ma = s["metrics"]["is_approved"]
    ax.text(0.52, 0.05,
            f"AUROC: balanced {ma['balanced_score_50']['auroc']:.2f} to resid. {ma['resid_balanced']['auroc']:.2f}",
            transform=ax.transAxes, fontsize=5.9, color="#222222")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (approved targets)", fontsize=7.2)
    ax.set_ylabel("True positive rate", fontsize=7.5)
    panel_label(ax, "D", x=-0.17)

    handles, labels = ax.get_legend_handles_labels()
    # Use the PR panel handles for the shared legend
    # (identical colors/labels are used in both curve panels)
    h0, l0 = fig.axes[2].get_legend_handles_labels()
    if h0:
        handles, labels = h0, l0
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.004), handlelength=0.9, columnspacing=0.65,
               labelspacing=0.25, fontsize=5.9)
    fig.tight_layout(rect=[0, 0.105, 1, 1])
    save_all(fig, "fig_t2d_debias_benchmark", OUTDIR)


# ---------------------------------------------------------------------
# Figure 3. Public human islet P2RY1 and eight-gene shortlist
# ---------------------------------------------------------------------
def make_fig3():
    ps = json.load(open(p2ry1_json_path(), encoding="utf-8"))
    sl = pd.read_csv(D / "public_islet_shortlist_summary.csv")
    colors = {"ND": C_BLUE, "T2D": C_VERM}
    datasets = [ds["dataset"] for ds in ps["datasets"]]

    fig = plt.figure(figsize=(7.1, 5.95))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.32], hspace=0.58)
    top = outer[0].subgridspec(1, 3, wspace=0.38)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.62)

    # Panels A-C: donor-level P2RY1 distributions
    for j, ds in enumerate(ps["datasets"]):
        ax = fig.add_subplot(top[0, j])
        groups = ds["groups"]
        rng = np.random.RandomState(100 + j)
        for k, grp in enumerate(["ND", "T2D"]):
            means = list(groups[grp]["donor_beta_means"].values())
            y = np.log1p(np.asarray(means, dtype=float))
            x = np.full(len(y), k) + rng.normal(0, 0.055, len(y))
            ax.scatter(x, y, s=18, color=colors[grp], edgecolor="white",
                       linewidth=0.35, zorder=3, alpha=0.95)
            ax.plot([k - 0.19, k + 0.19], [np.median(y)] * 2, color="black", lw=1.0, zorder=4)
            ax.scatter([k], [np.mean(y)], marker="D", s=15, facecolor="white",
                       edgecolor="black", linewidth=0.45, zorder=5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"ND\nn={groups['ND']['n_donors']}",
                            f"T2D\nn={groups['T2D']['n_donors']}"], fontsize=6.2)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(bottom=-0.02)
        if j == 0:
            unit = "RPKM" if ds["dataset"] == "GSE81608" else "CPM"
            ax.set_ylabel(f"log1p(\u03b2-cell donor mean {unit})", fontsize=7.2)
        p = ds["beta_donor_comparison"]
        ax.set_title(f"{ds['dataset']}\nlog2FC = {p['log2FC_T2D_vs_ND_plus1']:.2f}, {fmt_p(p['mannwhitney_p'])}",
                     fontsize=7.0, pad=4)
        panel_label(ax, "ABC"[j], x=-0.28 if j == 0 else -0.22, y=1.15)

    # Panel D: cell-type expression dot plot
    ax = fig.add_subplot(bottom[0, 0])
    cell_types = ["alpha", "beta", "delta", "pp"]
    cell_labels = ["α", "β", "δ", "PP"]
    mean_mat = np.zeros((len(datasets), len(cell_types)))
    det_mat = np.zeros((len(datasets), len(cell_types)))
    for i, ds in enumerate(ps["datasets"]):
        for k, ct in enumerate(cell_types):
            v = ds["cell_type_expression"][ct]
            mean_mat[i, k] = float(v["mean_cpm"])
            det_mat[i, k] = float(v["detection_rate"])
    xs, ys = np.meshgrid(np.arange(len(cell_types)), np.arange(len(datasets)))
    sc = ax.scatter(xs.ravel(), ys.ravel(), s=16 + det_mat.ravel() * 230,
                    c=np.log1p(mean_mat.ravel()), cmap="YlGnBu", vmin=0,
                    vmax=np.log1p(max(mean_mat.max(), 1.0)), edgecolors="white",
                    linewidths=0.35, zorder=3)
    ax.set_xticks(np.arange(len(cell_types)))
    ax.set_xticklabels(cell_labels, fontsize=7.2)
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Islet cell type (dot size = detection rate)", fontsize=6.8)
    ax.grid(color="#EAEAEA", lw=0.45, zorder=0)
    ax.set_axisbelow(True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("log1p mean expression (RPKM or CPM)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    panel_label(ax, "D", x=-0.24, y=1.10)

    # Panel E: eight-gene log2FC heatmap with significance marks
    ax = fig.add_subplot(bottom[0, 1])
    pivot = sl.pivot(index="gene", columns="dataset", values="log2FC_t2d_vs_nd_plus1")
    pval = sl.pivot(index="gene", columns="dataset", values="mannwhitney_p")
    pivot = pivot[["GSE81608", "GSE86469", "GSE83139"]]
    pval = pval[["GSE81608", "GSE86469", "GSE83139"]]
    order = ["P2RY1"] + [g for g in ["GPR6", "FFAR1", "GPR119", "SSTR5", "ADRA2A", "GLP1R", "GIPR"] if g in pivot.index]
    pivot = pivot.loc[order]
    pval = pval.loc[order]
    norm = TwoSlopeNorm(vcenter=0, vmin=-2.0, vmax=4.5)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks(np.arange(-0.5, pivot.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, pivot.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    for i in range(pivot.shape[0]):
        for k in range(pivot.shape[1]):
            v = pivot.values[i, k]
            p = pval.values[i, k]
            star = "*" if (pd.notna(p) and p < 0.05) else ""
            ax.text(k, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=6.5,
                    color="white" if (v < -1.5 or v > 2.3) else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.015)
    cb.set_label("log2FC (T2D/ND, pseudocount +1)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.text(0.985, -0.16, "* p < 0.05 (Mann–Whitney)", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.8, color="#444444")
    panel_label(ax, "E", x=-0.085, y=1.10)

    save_all(fig, "fig_p2ry1_public_islet", OUTDIR)


# ---------------------------------------------------------------------
# Supplementary Figures S3-S4
# ---------------------------------------------------------------------
def make_si():
    s = json.load(open(D / "cross_disease_debias_summary.json", encoding="utf-8"))
    diseases = ["IPF", "Asthma", "T2D"]

    # S1: knowledge-volume Spearman correlation
    scores1 = ["disease_score", "balanced_score_50", "bio_score", "genetic_score", "tractability_score"]
    labels1 = ["Disease", "Balanced", "Biological", "Genetic", "Tractability"]
    mat1 = np.array([[s["diseases"][d]["knowledge_volume_correlation"][sc]["spearman_r"] for sc in scores1] for d in diseases])

    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.3, vmax=1.0)
    im = ax.imshow(mat1, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(labels1)))
    ax.set_xticklabels(labels1, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(diseases)))
    ax.set_yticklabels(diseases)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks(np.arange(-0.5, len(labels1), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(diseases), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    for i in range(mat1.shape[0]):
        for j in range(mat1.shape[1]):
            val = mat1[i, j]
            shown = 0.0 if abs(val) < 0.005 else val
            ax.text(j, i, f"{shown:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(val) > 0.62 else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Spearman r", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    save_all(fig, "FigureS3_knowledge_correlation_heatmap", FIGDIR)

    # S2: any-clinical AUROC
    scores2 = ["disease_score", "balanced_score_50", "tractability_score", "resid_balanced",
               "bio_no_lit", "resid_bio_no_lit", "genetic_score"]
    labels2 = ["Disease", "Balanced", "Tractability", "Resid. balanced",
               "Bio no lit.", "Resid. bio no lit.", "Genetic"]
    mat2 = np.array([[s["diseases"][d]["metrics"]["is_clinical"][sc]["auroc"] for sc in scores2] for d in diseases])

    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    im = ax.imshow(mat2, cmap="YlGnBu", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(labels2)))
    ax.set_xticklabels(labels2, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(diseases)))
    ax.set_yticklabels(diseases)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks(np.arange(-0.5, len(labels2), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(diseases), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    for i in range(mat2.shape[0]):
        for j in range(mat2.shape[1]):
            val = mat2[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if val > 0.78 else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("AUROC", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    save_all(fig, "FigureS4_auroc_heatmap", FIGDIR)


def _schematic_box(ax, x, y, w, h, title, body, facecolor):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.006,rounding_size=0.018",
                         linewidth=0.65, edgecolor="#5D6D6A",
                         facecolor=facecolor, zorder=2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top",
            fontsize=6.9, fontweight="bold", color="#17201E", zorder=3)
    ax.text(x + 0.010, y + h - 0.082, body, ha="left", va="top",
            fontsize=5.25, linespacing=1.24, color="#222222", zorder=3)


def _lollipop_h(ax, labels, values, color, xlabel, logx=False, fmt=None):
    vals = np.asarray(values, float)
    y = np.arange(len(labels))
    if logx:
        xmin = max(vals[vals > 0].min() * 0.35, 0.1)
        ax.hlines(y, xmin, vals, color=color, lw=0.8, alpha=0.55, zorder=1)
        ax.scatter(vals, y, s=22, color=color, edgecolor="white", linewidth=0.35, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(xmin, vals.max() * 3.0)
    else:
        ax.hlines(y, 0, vals, color=color, lw=0.8, alpha=0.55, zorder=1)
        ax.scatter(vals, y, s=22, color=color, edgecolor="white", linewidth=0.35, zorder=3)
        ax.set_xlim(0, vals.max() * 1.38)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=7.0)
    ax.grid(axis="x", color="#ECECEC", lw=0.45, zorder=0)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        txt = fmt(v) if fmt is not None else f"{int(v):,}"
        if logx:
            ax.text(v * 1.45, i, txt, ha="left", va="center", fontsize=5.9, color="#333333")
        else:
            ax.text(v + vals.max() * 0.035, i, txt, ha="left", va="center", fontsize=5.9, color="#333333")


def make_legacy_si():
    """Supplementary Figures S1-S2 plus main Figure 4 from legacy-figure information."""
    # S3: GPCR-LigandKB construction and query workflow
    fig, ax = plt.subplots(figsize=(7.0, 3.05))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top_y, top_h, top_w = 0.60, 0.27, 0.225
    xs = [0.02, 0.255, 0.49, 0.725]
    _schematic_box(ax, xs[0], top_y, top_w, top_h, "Public data",
                   "SARfari bioactivity\nChEMBL 36 CTI\nPMC OA full texts\nOpen Targets evidence\nUniProt + PubChem IDs",
                   "#EAF2F7")
    _schematic_box(ax, xs[1], top_y, top_w, top_h, "Unified core",
                   "927 GPCR targets\n236,124 molecules\n1,216,529 activities\nInChIKey repair (RDKit)\n236,123 fingerprints",
                   "#EAF6F1")
    _schematic_box(ax, xs[2], top_y, top_w, top_h, "Literature (M3–M5)",
                   "DeepSeek extraction\nverbatim quote check\nstructure/target mapping\n16,044 records\n1,905 new pairs (48.4%)",
                   "#FDF3E3")
    _schematic_box(ax, xs[3], top_y, top_w, top_h, "Disease layer (M6)",
                   "IPF · asthma · T2D\nOT evidence percentile\ntractability percentile\n50/50 balanced score\nfailed-trial adjustment",
                   "#F4F4F4")

    for i in range(3):
        ax.add_patch(FancyArrowPatch((xs[i] + top_w + 0.006, top_y + top_h / 2),
                                     (xs[i + 1] - 0.008, top_y + top_h / 2),
                                     arrowstyle="->", mutation_scale=8,
                                     lw=0.9, color=C_GREEN, zorder=4))
    # connector from the four top modules to the knowledge layer
    ax.plot([0.13, 0.84], [0.555, 0.555], color="#5D6D6A", lw=0.7, zorder=1)
    for xx in [0.13, 0.37, 0.60, 0.84]:
        ax.add_patch(FancyArrowPatch((xx, top_y - 0.008), (xx, 0.565),
                                     arrowstyle="-", lw=0.65, color="#5D6D6A", zorder=1))
    ax.add_patch(FancyArrowPatch((0.16, 0.555), (0.16, 0.505),
                                 arrowstyle="->", mutation_scale=8,
                                 lw=0.8, color=C_GREEN, zorder=4))

    bot_y, bot_h, bot_w = 0.23, 0.27, 0.28
    bxs = [0.02, 0.36, 0.70]
    _schematic_box(ax, bxs[0], bot_y, bot_w, bot_h, "SQLite layer (487 MB)",
                   "activity_all  1,216,529\nmolecule  236,124\ntarget_ligand  435,915\nliterature  16,044\ntarget_summary  927\ndisease_target  481",
                   "#EAF2F7")
    _schematic_box(ax, bxs[1], bot_y, bot_w, bot_h, "Flask REST API",
                   "11 JSON endpoints\n/api/target/<key>\n/api/ligand/<key>\n/api/disease/<efo>\n/api/similar?smiles=",
                   "#EAF6F1")
    _schematic_box(ax, bxs[2], bot_y, bot_w, bot_h, "Single-page Web UI",
                   "Overview\nTargets + quotes\nLigands by name/ID\nDisease rankings\nTanimoto similarity",
                   "#FDF3E3")
    for i in range(2):
        ax.add_patch(FancyArrowPatch((bxs[i] + bot_w + 0.008, bot_y + bot_h / 2),
                                     (bxs[i + 1] - 0.008, bot_y + bot_h / 2),
                                     arrowstyle="->", mutation_scale=8,
                                     lw=0.9, color=C_GREEN, zorder=4))

    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.13,
                                boxstyle="round,pad=0.006,rounding_size=0.018",
                                linewidth=0.55, edgecolor="#AAB7B3",
                                facecolor="#F8FAF9", zorder=2))
    ax.text(0.032, 0.132,
            "Traceability: PMC quote → extracted value / unit → ligand structure (InChIKey) → GPCR UniProt → assay context → disease-level score",
            fontsize=5.8, va="top", ha="left", color="#1E4C4A", fontweight="bold")
    ax.text(0.032, 0.078,
            "All source tables retain provenance fields (source, verify_status, in_sarfari, in_chembl, new_pair); partial and rejected records remain queryable with flags.",
            fontsize=5.3, va="top", ha="left", color="#444444")
    fig.tight_layout()
    save_all(fig, "FigureS1_gpcrdb_workflow", FIGDIR)

    # S4: GPCR-LigandKB content and evidence composition
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.75))
    axes = axes.ravel()

    _lollipop_h(axes[0], ["SARfari", "ChEMBL 36 CTI", "Literature"],
                [947914, 252571, 16044], C_BLUE, "Activity records (log scale)", logx=True)
    axes[0].set_title("Activity records by source", fontsize=7.8, pad=4)
    panel_label(axes[0], "A", x=-0.04, y=1.12)

    _lollipop_h(axes[1], ["Verified", "Verified, no usable value", "Partial", "Column mismatch", "Rejected"],
                [3512, 9725, 2637, 110, 60], C_GREEN, "Literature records (log scale)", logx=True)
    axes[1].set_title("Literature verification", fontsize=7.8, pad=4)
    panel_label(axes[1], "B", x=-0.04, y=1.12)

    _lollipop_h(axes[2], ["Peptide", "SmallMol", "Orphan", "Opsin", "Class B1"],
                [348, 344, 195, 25, 15], C_ORANGE, "Target entries")
    axes[2].set_title("Target classes (level 2)", fontsize=7.8, pad=4)
    panel_label(axes[2], "C", x=-0.04, y=1.12)

    _lollipop_h(axes[3], ["Small molecule", "Peptide", "Protein", "Antibody", "Radioligand", "Ion", "Other"],
                [11504, 3471, 556, 184, 159, 92, 78], C_RED, "Literature records (log scale)", logx=True)
    axes[3].set_title("Ligand classes (literature)", fontsize=7.8, pad=4)
    panel_label(axes[3], "D", x=-0.04, y=1.12)

    thresholds = [1, 10, 100, 1000]
    counts = [444, 346, 198, 53]
    axes[4].plot(thresholds, counts, color=C_PURPLE, lw=1.1, marker="o", ms=3.5,
                 markeredgecolor="white", markeredgewidth=0.4)
    for xv, yv in zip(thresholds, counts):
        axes[4].text(xv, yv + 18, str(yv), ha="center", va="bottom", fontsize=6.0, color="#333333")
    axes[4].set_xscale("log")
    axes[4].set_xticks(thresholds)
    axes[4].set_xticklabels(["≥1", "≥10", "≥100", "≥1,000"], rotation=32, ha="right", rotation_mode="anchor")
    axes[4].set_ylim(0, 510)
    axes[4].set_xlabel("Potent ligand count threshold", fontsize=7.0)
    axes[4].set_ylabel("GPCR targets", fontsize=7.2)
    axes[4].set_title("Targets by potent ligand count", fontsize=7.8, pad=4)
    axes[4].grid(axis="y", color="#ECECEC", lw=0.45)
    axes[4].set_axisbelow(True)
    panel_label(axes[4], "E", x=-0.04, y=1.12)

    _lollipop_h(axes[5], ["OPRM1", "DRD3", "CNR2", "OPRK1", "HTR1A", "DRD2", "HCRTR2", "ADORA2A", "HRH3", "HTR2A"],
                [4522, 4362, 4135, 4002, 3868, 3851, 3652, 3533, 3487, 3459],
                C_GREEN, "Potent ligands (n)")
    axes[5].set_title("Top targets by potent ligands", fontsize=7.8, pad=4)
    panel_label(axes[5], "F", x=-0.04, y=1.12)

    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save_all(fig, "FigureS2_gpcrdb_content", FIGDIR)

    # Figure 4: disease-tractability landscape across the three benchmark diseases
    diseases = ["IPF", "Asthma", "T2D"]
    quad_colors = {
        "Q1 disease+tractable": C_GREEN,
        "Q2 tractable-only": C_BLUE,
        "Q3 disease-only": C_VERM,
        "Q4 low": C_LGREY,
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for j, d in enumerate(diseases):
        df = pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv")
        ax = axes[j]
        for q, col in quad_colors.items():
            sub = df[df["quadrant"] == q]
            ax.scatter(sub["disease_pct"].astype(float), sub["tractability_pct"].astype(float),
                       s=9, color=col, alpha=0.75, edgecolor="white", linewidth=0.25, zorder=3,
                       label=q)
        # failed or stopped drug targets
        failed = df[pd.to_numeric(df["clinical_failed_n"], errors="coerce").fillna(0) > 0]
        ax.scatter(failed["disease_pct"].astype(float), failed["tractability_pct"].astype(float),
                   s=38, facecolors="none", edgecolors=C_RED, linewidths=0.7, zorder=4)
        ax.axvline(0.75, color=C_GRAY, lw=0.55, ls=(0, (3, 2)), zorder=0)
        ax.axhline(0.75, color=C_GRAY, lw=0.55, ls=(0, (3, 2)), zorder=0)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.02, 1.18)
        ax.set_xlabel("Disease-specific association percentile", fontsize=6.8)
        if j == 0:
            ax.set_ylabel("Tractability percentile", fontsize=7.2)
        ax.set_title(f"{d} (n={len(df)})", fontsize=7.8, pad=4)
        # annotate top 4 balanced targets with staggered leader lines
        top4 = df.sort_values("balanced_score_50", ascending=False).head(4)
        offsets = [(-54, 14), (10, 18), (10, -14), (-54, -12)]
        for (_, row), off in zip(top4.iterrows(), offsets):
            ax.annotate(str(row["ot_symbol"]),
                        (float(row["disease_pct"]), float(row["tractability_pct"])),
                        xytext=off, textcoords="offset points",
                        fontsize=5.0, color="#222222",
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.4))
        panel_label(ax, "ABC"[j], x=-0.22 if j == 0 else -0.15, y=1.05)

    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=col,
                      markeredgecolor="white", markersize=4.5, label=q)
               for q, col in quad_colors.items()]
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                          markeredgecolor=C_RED, markersize=4.5, label="Failed/stopped drug"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=5.8, handlelength=0.8,
               columnspacing=0.8, labelspacing=0.25)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    save_all(fig, "fig_disease_tractability_landscape", OUTDIR)


# ---------------------------------------------------------------------
# Figure 5. Decomposition and sensitivity of knowledge-volume coupling
# ---------------------------------------------------------------------
def make_fig5():
    diseases = ["IPF", "Asthma", "T2D"]
    dcols = {"IPF": C_BLUE, "Asthma": C_ORANGE, "T2D": C_GREEN}
    comps = [
        ("n_ligands", "Ligands"),
        ("n_potent_ligands", "Potent ligands"),
        ("lit_n", "Literature"),
        ("n_pdb", "PDB structures"),
        ("composite", "Composite index"),
    ]
    comp_cols = ["n_ligands", "n_potent_ligands", "lit_n", "n_pdb"]
    corr = np.zeros((5, 3))
    r2 = np.zeros((5, 3))
    drops = np.zeros((5, 3))
    dfs = {}
    for j, d in enumerate(diseases):
        df = pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv")
        dfs[d] = df
        y = df["balanced_score_50"].astype(float).to_numpy()
        clin = as_bool_series(df["is_clinical"]).to_numpy()
        xs = [np.log1p(pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float).to_numpy())
              for c in comp_cols]
        comp_idx = knowledge_index(df)
        all_x = xs + [comp_idx]
        for i, x in enumerate(all_x):
            corr[i, j] = spearman_r(y, x)
        base_auc = auroc_score(clin, y)
        for i, x in enumerate(xs):
            resid, r2v, _ = ols_residual(y, x)
            r2[i, j] = r2v
            drops[i, j] = base_auc - auroc_score(clin, resid)
        resid_full, r2f, _ = ols_residual(y, np.vstack(xs).T)
        r2[4, j] = r2f
        drops[4, j] = base_auc - auroc_score(clin, resid_full)

    fig = plt.figure(figsize=(7.15, 5.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.0], height_ratios=[1.0, 1.05],
                          hspace=0.55, wspace=0.50)

    # A: correlation matrix
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=0.85, aspect="auto", origin="upper")
    ax.set_xticks(range(3))
    ax.set_xticklabels(diseases, fontsize=6.8)
    ax.set_yticks(range(5))
    ax.set_yticklabels([c[1] for c in comps], fontsize=6.5)
    ax.tick_params(length=1.8)
    for i in range(5):
        for j in range(3):
            val = corr[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.0,
                    color="white" if val > 0.56 else "#222222")
    ax.set_title("Correlation with balanced score", fontsize=7.8, pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
    cb.set_label("Spearman r", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8, length=1.5)
    panel_label(ax, "A", x=-0.26, y=1.08)

    # B: variance explained
    ax = fig.add_subplot(gs[0, 1])
    for j, d in enumerate(diseases):
        col = dcols[d]
        off = (j - 1) * 0.22
        for i in range(5):
            yy = i + off
            ax.hlines(yy, 0, r2[i, j], color=col, lw=0.65, alpha=0.55, zorder=1)
            ax.plot(r2[i, j], yy, "o", color=col, ms=3.1, mec="white", mew=0.25, zorder=3)
            ax.text(r2[i, j] + 0.012, yy, f"{r2[i, j]:.2f}", fontsize=4.8,
                    va="center", ha="left", color="#333333")
    ax.set_yticks(range(5))
    ax.set_yticklabels([c[1] for c in comps], fontsize=6.5)
    ax.set_ylim(4.55, -0.55)
    ax.set_xlim(0, 0.86)
    ax.set_xlabel("Variance explained (R²)", fontsize=7.0)
    ax.set_title("Variance explained by knowledge-volume terms", fontsize=7.8, pad=4)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=dcols[d],
                      markeredgecolor="white", markersize=4.0, label=d) for d in diseases]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.99), frameon=False,
              fontsize=5.8, handlelength=0.8, borderaxespad=0.2)
    panel_label(ax, "B", x=-0.22, y=1.08)

    # C: AUROC loss after single-component residualization
    ax = fig.add_subplot(gs[1, 0])
    for j, d in enumerate(diseases):
        col = dcols[d]
        off = (j - 1) * 0.22
        for i in range(5):
            yy = i + off
            ax.hlines(yy, 0, drops[i, j], color=col, lw=0.65, alpha=0.55, zorder=1)
            ax.plot(drops[i, j], yy, "o", color=col, ms=3.1, mec="white", mew=0.25, zorder=3)
            ax.text(drops[i, j] + 0.004, yy, f"{drops[i, j]:.2f}", fontsize=4.8,
                    va="center", ha="left", color="#333333")
    ax.set_yticks(range(5))
    ax.set_yticklabels([c[1] for c in comps], fontsize=6.5)
    ax.set_ylim(4.55, -0.55)
    ax.set_xlim(0, 0.20)
    ax.axvline(0, color="#888888", lw=0.5)
    ax.set_xlabel("Any-clinical AUROC decrease", fontsize=7.0)
    ax.set_title("AUROC loss after residualization", fontsize=7.8, pad=4)
    panel_label(ax, "C", x=-0.26, y=1.08)

    # D: P2RY1 component percentiles in T2D
    ax = fig.add_subplot(gs[1, 1])
    df = dfs["T2D"]
    p2 = df[df["ot_symbol"] == "P2RY1"].iloc[0]
    rng = np.random.default_rng(0)
    labels4 = [c[1] for c in comps[:4]]
    for i, c in enumerate(comp_cols):
        vals = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float).to_numpy()
        n = len(vals)
        pct_all = (pd.Series(vals).rank(method="average").to_numpy() - 1) / (n - 1)
        yj = i + rng.normal(0, 0.055, n)
        ax.scatter(pct_all, yj, s=3.4, color=C_LGREY, alpha=0.5, linewidths=0, zorder=2)
        v = float(p2[c])
        p_pct = float((vals < v).sum()) / (n - 1)
        rank_desc = int((vals > v).sum() + 1)
        ax.plot(p_pct, i, marker="D", ms=4.8, color=C_PURPLE, mec="white", mew=0.4, zorder=5)
        ax.annotate(f"rank {rank_desc}/{n}", (p_pct, i), xytext=(7, -10),
                    textcoords="offset points", fontsize=5.3, color="#222222")
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels4, fontsize=6.5)
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Within-T2D component percentile", fontsize=7.0)
    ax.set_title("P2RY1 is not extreme for any single component", fontsize=7.8, pad=4)
    panel_label(ax, "D", x=-0.18, y=1.08)

    fig.tight_layout()
    save_all(fig, "fig_knowledge_volume_sensitivity", OUTDIR)


# ---------------------------------------------------------------------
# Figure 6. Rank reshuffling after de-biasing
# ---------------------------------------------------------------------
def make_fig6():
    diseases = ["IPF", "Asthma", "T2D"]
    dcols = {"IPF": C_BLUE, "Asthma": C_ORANGE, "T2D": C_GREEN}
    frames = {}
    for d in diseases:
        df = pd.read_csv(D / f"cross_disease_debias_ranking_{d}.csv")
        df["vol"] = knowledge_index(df)
        df["bal"] = df["balanced_score_50"].astype(float)
        df["rbal"] = df["resid_balanced"].astype(float)
        df["got_symbol"] = df["ot_symbol"].astype(str)
        # descending ranks: 1 = best
        df["rank_b"] = df["bal"].rank(ascending=False, method="min").astype(int)
        df["rank_r"] = df["rbal"].rank(ascending=False, method="min").astype(int)
        df["shift"] = df["rank_r"] - df["rank_b"]  # positive = rank number worsens after de-biasing
        frames[d] = df

    fig = plt.figure(figsize=(7.15, 5.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.02], height_ratios=[1.0, 1.02],
                          hspace=0.55, wspace=0.48)

    # A: T2D knowledge volume vs rank change
    ax = fig.add_subplot(gs[0, 0])
    df = frames["T2D"]
    clin = as_bool_series(df["is_clinical"]).to_numpy()
    appr = as_bool_series(df["is_approved"]).to_numpy()
    vol = df["vol"].to_numpy()
    shift = df["shift"].to_numpy()
    ax.scatter(vol[~clin], shift[~clin], s=8, c=C_LGREY, alpha=0.65,
               edgecolors="white", linewidths=0.2, zorder=2)
    ax.scatter(vol[clin & ~appr], shift[clin & ~appr], s=9, c=C_VERM, alpha=0.78,
               edgecolors="white", linewidths=0.2, zorder=3)
    ax.scatter(vol[appr], shift[appr], s=27, facecolors="none", edgecolors="#222222",
               linewidths=0.55, zorder=4)
    p2 = df[df["got_symbol"] == "P2RY1"].iloc[0]
    ax.plot(p2["vol"], p2["shift"], marker="D", ms=5.0, color=C_PURPLE, mec="black", mew=0.35, zorder=6)
    ax.axhline(0, color="#888888", lw=0.5, ls=(0, (3, 2)))
    rho = spearman_r(vol, shift)
    ax.text(0.04, 0.96, f"Spearman r = {rho:.2f}", transform=ax.transAxes,
            va="top", ha="left", fontsize=6.2, color="#222222")
    offsets = {
        "DRD2": (-42, 10), "DRD3": (10, 12), "GLP1R": (-50, -4),
        "P2RY1": (-36, -11),
    }
    for sym, off in offsets.items():
        row = df[df["got_symbol"] == sym].iloc[0]
        ax.annotate(sym, (row["vol"], row["shift"]), xytext=off, textcoords="offset points",
                    fontsize=5.4, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.35))
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_LGREY, markersize=4.0, label="Non-clinical"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_VERM, markersize=4.0, label="Clinical"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#222222", markersize=4.2, label="Approved"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_PURPLE, markeredgecolor="black", markersize=4.0, label="P2RY1"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.90), frameon=False,
              fontsize=5.2, handlelength=0.8, labelspacing=0.2)
    ax.set_xlabel("Knowledge-volume index", fontsize=7.0)
    ax.set_ylabel("Rank change (residual − original)", fontsize=7.0)
    ax.set_title("T2D rank downgrade tracks knowledge volume", fontsize=7.8, pad=4)
    panel_label(ax, "A", x=-0.19, y=1.08)

    # B: T2D targets with largest downgrade
    ax = fig.add_subplot(gs[0, 1])
    top = df.sort_values("shift", ascending=False).head(10).copy()
    y = np.arange(len(top))
    for k, (_, row) in enumerate(top.iterrows()):
        rb, rr = int(row["rank_b"]), int(row["rank_r"])
        ax.plot([rb, rr], [k, k], color="#C8D0CE", lw=1.2, zorder=1)
        ax.plot(rb, k, "o", color=C_BLUE, ms=4.0, mec="white", mew=0.3, zorder=3)
        ax.plot(rr, k, "o", color=C_VERM, ms=4.0, mec="white", mew=0.3, zorder=3)
        ax.text(rb - 5, k, str(rb), ha="right", va="center", fontsize=4.8, color=C_BLUE)
        ax.text(rr + 6, k, str(rr), ha="left", va="center", fontsize=4.8, color=C_VERM)
    ax.set_yticks(y)
    ax.set_yticklabels(top["got_symbol"].tolist(), fontsize=6.1)
    ax.set_ylim(len(top) - 0.35, -0.65)
    ax.set_xlim(-22, 242)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Target rank (1 = best)", fontsize=7.0)
    ax.set_title("Largest T2D rank downgrades after de-biasing", fontsize=7.8, pad=4)
    panel_label(ax, "B", x=-0.17, y=1.08)

    # C: median rank shift by knowledge-volume quartile
    ax = fig.add_subplot(gs[1, 0])
    for d in diseases:
        dfd = frames[d].sort_values("vol").reset_index(drop=True)
        n = len(dfd)
        q = n // 4
        meds = []
        for qi in range(4):
            seg = dfd.iloc[qi * q:(qi + 1) * q if qi < 3 else n]
            meds.append(float(seg["shift"].median()))
        xx = np.arange(4)
        col = dcols[d]
        ax.plot(xx, meds, color=col, lw=1.2, marker="o", ms=3.3, mec="white", mew=0.35)
        ax.text(xx[-1] + 0.08, meds[-1], d, color=col, fontsize=5.8, va="center", ha="left")
    ax.axhline(0, color="#888888", lw=0.5, ls=(0, (3, 2)))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"], fontsize=6.2)
    ax.set_xlim(-0.25, 3.75)
    ax.set_ylabel("Median rank change", fontsize=7.0)
    ax.set_title("De-biasing moves high-volume targets down", fontsize=7.8, pad=4)
    panel_label(ax, "C", x=-0.19, y=1.08)

    # D: top-k list overlap before/after de-biasing
    ax = fig.add_subplot(gs[1, 1])
    ks = [10, 20, 30, 50]
    for d in diseases:
        dfd = frames[d]
        fracs = []
        for k in ks:
            tb = set(dfd.nsmallest(min(k, len(dfd)), "rank_b")["got_symbol"])
            tr = set(dfd.nsmallest(min(k, len(dfd)), "rank_r")["got_symbol"])
            fracs.append(100.0 * len(tb & tr) / min(k, len(dfd)))
        col = dcols[d]
        ax.plot(range(len(ks)), fracs, color=col, lw=1.2, marker="o", ms=3.3,
                mec="white", mew=0.35)
        for xi, val in enumerate(fracs):
            ax.text(xi, val + 3.2, f"{val:.0f}", color=col, fontsize=4.9,
                    ha="center", va="bottom")
        ax.text(len(ks) - 1 + 0.08, fracs[-1], d, color=col, fontsize=5.8, va="center", ha="left")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks], fontsize=6.4)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.2, len(ks) - 1 + 0.62)
    ax.set_xlabel("Length of top-k list", fontsize=7.0)
    ax.set_ylabel("Targets retained after de-biasing (%)", fontsize=7.0)
    ax.set_title("Rank-list instability after residualization", fontsize=7.8, pad=4)
    panel_label(ax, "D", x=-0.18, y=1.08)

    fig.tight_layout()
    save_all(fig, "fig_debias_rank_shift", OUTDIR)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_si()
    make_legacy_si()
    make_fig5()
    make_fig6()
    print("saved information-dense JCIM-style figures")


