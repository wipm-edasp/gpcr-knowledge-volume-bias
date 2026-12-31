#!/usr/bin/env python3
"""Generate the graphical abstract for the BIB submission (5:2 landscape)."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
OUTDIR = Path(os.environ.get("GPCR_OUT_DIR", ROOT / "figures"))
OUTDIR.mkdir(parents=True, exist_ok=True)

# 5:2 landscape, >=127x50 mm; 15x6 in at 300 dpi.
fig = plt.figure(figsize=(15, 6), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 150)
ax.set_ylim(0, 60)
ax.axis("off")

C_BLUE = "#0F4D92"
C_RED = "#B64342"
C_GREEN = "#1e7d46"
C_GRAY = "#4a5568"
C_LIGHT = "#eef2f7"
C_AMBER = "#b7791f"

def box(x, y, w, h, text, fc=C_LIGHT, ec=C_GRAY, fs=12.0, tc=C_GRAY, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                linewidth=1.8, edgecolor=ec, facecolor=fc))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.30)

def arrow(x1, y1, x2, y2, color=C_GRAY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=22, linewidth=2.2, color=color))

# Title band
ax.text(75, 57.2, "Is a high GPCR rank driven by disease biology or by prior knowledge volume?",
        ha="center", va="center", fontsize=16, color="#111827", fontweight="bold")

# ---- Zone A: inputs (left) ----
ax.text(16, 10.9, "Input", ha="center", fontsize=12.5, color="#111827", fontweight="bold")
box(3, 44, 26, 9, "GPCR target score\n0.5·disease + 0.5·tractability", fc="#f7fafc", ec=C_GRAY, fs=11.0, bold=True)
box(3, 28, 26, 10, "Disease biology\nassociation", fc="#e8f5ec", ec=C_GREEN, tc=C_GREEN, fs=12.3, bold=True)
box(3, 13, 26, 10, "Knowledge volume\nligands · structures · literature", fc="#eaf1fb", ec=C_BLUE, tc=C_BLUE, fs=10.6, bold=True)
arrow(16, 38, 16, 44, C_GREEN)
arrow(16, 23, 16, 28, C_BLUE)

# ---- Zone B: decomposition ----
ax.text(47, 12.5, "1 · Decomposition", ha="center", fontsize=12.5, color="#111827", fontweight="bold")
box(32, 44, 30, 9, "Tractability is rebuilt from its\n4 volume inputs", fc=C_LIGHT, ec=C_GRAY, fs=12.0)
ax.text(47, 51.1, "R² = 0.98", ha="center", fontsize=13.0, color=C_RED, fontweight="bold")
box(32, 28, 30, 10, "Original K shares those inputs\n→ correlation is definitional", fc="#fdf2f2", ec=C_RED, fs=11.4)
ax.text(47, 35.9, "r = 0.92–0.94", ha="center", fontsize=13.0, color=C_RED, fontweight="bold")

# ---- Zone C: sensitivity ----
ax.text(83, 12.5, "2 · Sensitivity", ha="center", fontsize=12.5, color="#111827", fontweight="bold")
box(68, 44, 30, 9, "Volume index excluding direct\ntractability inputs", fc=C_LIGHT, ec=C_GRAY, fs=12.0)
ax.text(83, 51.1, "r = 0.66–0.74", ha="center", fontsize=13.0, color=C_AMBER, fontweight="bold")
box(68, 28, 30, 10, "Structure + literature only\n(still attention proxies)", fc=C_LIGHT, ec=C_GRAY, fs=12.0)
ax.text(83, 35.9, "r = 0.42–0.50", ha="center", fontsize=13.0, color=C_AMBER, fontweight="bold")

# ---- Zone D: independent label ----
ax.text(119, 12.5, "3 · Independent label", ha="center", fontsize=12.5, color="#111827", fontweight="bold")
box(104, 44, 30, 9, "ChEMBL clinical maturity\n(cross-fitted residual)", fc="#fdf2f2", ec=C_RED, fs=12.0)
ax.text(119, 51.1, "AUROC ≈ 0.47–0.55", ha="center", fontsize=13.0, color=C_RED, fontweight="bold")
box(104, 28, 30, 10, "P2RY1: high rank but inconsistent,\nunderpowered islet evidence", fc="#fdf2f2", ec=C_RED, fs=11.2)
ax.text(119, 35.9, "cautionary case", ha="center", fontsize=11.2, color=C_RED)

# Flow arrows between zones
arrow(29.6, 32, 31.5, 32)
arrow(62.5, 32, 67.5, 32)
arrow(98.5, 32, 103.5, 32)

# Bottom banner
box(6, 1.5, 138, 7.5, "High rank ≠ validated target — report knowledge-volume coupling as an explicit score decomposition,\nsensitivity analysis and independent-label check",
    fc="#111827", ec="#111827", tc="white", bold=True, fs=12.3)

# Save without bbox_inches="tight" to preserve the exact 15x6 in (5:2) canvas.
for ext, kw in [("png", dict(dpi=300)), ("tif", dict(dpi=300)), ("pdf", {})]:
    fig.savefig(OUTDIR / f"Graphical_Abstract.{ext}", facecolor="white", **kw)
print("saved graphical abstract")
