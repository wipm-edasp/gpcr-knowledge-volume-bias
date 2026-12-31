#!/usr/bin/env python3
"""Generate Figure 9: P2RY1 chemical space versus approved T2D-target GPCR drugs.

Panels:
  A  t-SNE of ECFP4 fingerprints (Tanimoto distance) for ChEMBL P2RY1 ligands
     and approved GPCR drugs annotated to the 221 T2D benchmark targets
  B  Nearest-neighbour Tanimoto similarity between the two sets
  C  Within-set nearest-neighbour similarity (analog-series concentration)
  D  Potency (pChEMBL) profile of P2RY1 ligands

Inputs (cached under figures/assets/chemspace/):
  p2ry1_chembl4315_activities.json  ChEMBL target CHEMBL4315 activities
  t2d_approved_drugs_smiles.json    PubChem SMILES keyed by InChIKey
  chemspace_table.json, sim_matrix.npy, tsne_embedding.npy

Outputs: Figure9_p2ry1_chemspace.{png,pdf,svg,tif}
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
D = Path(os.environ.get("GPCR_DATA_DIR", ROOT / "data"))
OUTDIR = Path(os.environ.get("GPCR_OUT_DIR", ROOT / "figures"))
CSDIR = Path(os.environ.get("GPCR_CHEMSPACE_DIR", OUTDIR / "assets" / "chemspace"))
CSDIR.mkdir(parents=True, exist_ok=True)

P2RY1_CHEMBL_TARGET = "CHEMBL4315"

C_BLUE = "#0F4D92"
C_RED = "#B64342"
C_TEAL = "#42949E"
C_VIOLET = "#9A4D8E"
C_GREEN = "#4E9F4E"
C_GREY = "#767676"
C_LGREY = "#CFCECE"
C_ORANGE = "#B36B00"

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
# Data acquisition / caching
# ---------------------------------------------------------------------
def fetch_p2ry1_activities():
    path = CSDIR / "p2ry1_chembl4315_activities.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import requests
    acts = []
    for off in (0, 1000, 2000):
        r = requests.get("https://www.ebi.ac.uk/chembl/api/data/activity.json",
                         params={"target_chembl_id": P2RY1_CHEMBL_TARGET,
                                 "limit": 1000, "offset": off}, timeout=180)
        r.raise_for_status()
        acts.extend(r.json().get("activities", []))
        time.sleep(1)
    path.write_text(json.dumps(acts, ensure_ascii=False), encoding="utf-8")
    return acts


def fetch_t2d_drug_smiles(mech_t2d):
    path = CSDIR / "t2d_approved_drugs_smiles.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import requests
    keys = mech_t2d["inchikey"].dropna().drop_duplicates().tolist()
    out = {}
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/"
           "property/InChIKey,IsomericSMILES,SMILES/JSON")
    for i in range(0, len(keys), 90):
        chunk = keys[i:i + 90]
        r = requests.post(url, data={"inchikey": ",".join(chunk)}, timeout=120)
        if r.status_code == 200:
            for p in r.json().get("PropertyTable", {}).get("Properties", []):
                ik = p.get("InChIKey")
                smi = p.get("SMILES") or p.get("ConnectivitySMILES")
                if ik and smi:
                    out[ik] = smi
        time.sleep(0.4)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def clean_mol(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    return m


def build_chemspace():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from sklearn.manifold import TSNE

    table_path = CSDIR / "chemspace_table.json"
    sim_path = CSDIR / "sim_matrix.npy"
    emb_path = CSDIR / "tsne_embedding.npy"

    # inputs
    acts = fetch_p2ry1_activities()
    acts_df = pd.DataFrame(acts)
    acts_df["pchembl"] = pd.to_numeric(acts_df["pchembl_value"], errors="coerce")
    best_pchembl = acts_df.groupby("molecule_chembl_id")["pchembl"].max().to_dict()
    p2 = acts_df.drop_duplicates("molecule_chembl_id")

    t2d = pd.read_csv(D / "t2d_debias_ranking.csv")
    mech = pd.read_csv(D / "inputs" / "chembl_mechanisms_gpcr.csv")
    m = mech.merge(t2d[["uniprot", "ot_symbol"]], on="uniprot", how="inner")
    ap = m[m["max_phase"] == 4].drop_duplicates("inchikey")
    drug_names = {}
    for r in ap.itertuples():
        if isinstance(r.drug, str):
            drug_names.setdefault(r.inchikey, r.drug)
    drug_smiles = fetch_t2d_drug_smiles(ap)

    names, smis, grp, pvals, mws, has = [], [], [], [], [], []
    # P2RY1 ligands
    for r in p2.itertuples():
        mol = clean_mol(r.canonical_smiles)
        if mol is None:
            continue
        names.append(r.molecule_chembl_id)
        smis.append(Chem.MolToSmiles(mol))
        grp.append("P2RY1")
        pvals.append(best_pchembl.get(r.molecule_chembl_id, np.nan))
        mws.append(Descriptors.MolWt(mol))
        has.append(mol.GetNumHeavyAtoms())
    # T2D approved drugs
    seen = set()
    for ik, smi in drug_smiles.items():
        mol = clean_mol(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol)
        names.append(ik)
        smis.append(can)
        grp.append("T2Ddrug")
        pvals.append(np.nan)
        mws.append(Descriptors.MolWt(mol))
        has.append(mol.GetNumHeavyAtoms())

    table = {
        "names": names, "smiles": smis, "grp": grp,
        "pchembl": [None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in pvals],
        "mw": [float(v) for v in mws],
        "heavy_atoms": [int(v) for v in has],
        "t2d_drug_names": drug_names,
    }
    table_path.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")

    n = len(smis)
    if sim_path.exists():
        sim = np.load(sim_path)
        if sim.shape == (n, n):
            pass
        else:
            sim = None
    else:
        sim = None
    if sim is None:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        mols = [Chem.MolFromSmiles(s) for s in smis]
        fps = [gen.GetFingerprint(m) for m in mols]
        sim = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            sim[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        np.save(sim_path, sim)

    if emb_path.exists():
        emb = np.load(emb_path)
        if emb.shape != (n, 2):
            emb = None
    else:
        emb = None
    if emb is None:
        dist = (1.0 - sim).astype(np.float64)
        np.fill_diagonal(dist, 0.0)
        tsne = TSNE(n_components=2, metric="precomputed", perplexity=30,
                    random_state=42, init="random", learning_rate="auto",
                    max_iter=1000)
        emb = tsne.fit_transform(dist)
        np.save(emb_path, emb)
    return table, sim, emb


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------
def make_fig9():
    table, sim, emb = build_chemspace()
    names = np.array(table["names"])
    smis = np.array(table["smiles"])
    grp = np.array(table["grp"])
    pchem = np.array([np.nan if v is None else v for v in table["pchembl"]], float)
    ha = np.array(table["heavy_atoms"], int)
    drug_names = table.get("t2d_drug_names", {})

    isP = grp == "P2RY1"
    isD = ~isP
    cross = sim[np.ix_(isP, isD)]
    max_p2d = cross.max(axis=1)
    max_d2p = cross.max(axis=0)
    nnP = sim[np.ix_(isP, isP)].copy()
    np.fill_diagonal(nnP, 0)
    nnP = nnP.max(axis=1)
    nnD = sim[np.ix_(isD, isD)].copy()
    np.fill_diagonal(nnD, 0)
    nnD = nnD.max(axis=1)

    # shared molecule: diquafosol appears in both sets
    shared_smis = set(smis[isP]) & set(smis[isD])
    shared_idx_P = np.where(isP & np.isin(smis, list(shared_smis)))[0]
    shared_idx_D = np.where(isD & np.isin(smis, list(shared_smis)))[0]

    fig = plt.figure(figsize=(7.1, 5.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.0],
                          hspace=0.44, wspace=0.34,
                          left=0.065, right=0.985, top=0.96, bottom=0.085)

    # ---------------- Panel A: t-SNE ----------------
    ax = fig.add_subplot(gs[0, 0])
    bg_txt = dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.25)
    ax.scatter(emb[isP, 0], emb[isP, 1], s=5.5, c=C_VIOLET, alpha=0.35,
               linewidths=0, zorder=2)
    # drop the T2D duplicate of the shared molecule from the scatter
    d_plot = isD.copy()
    d_plot[shared_idx_D] = False
    ax.scatter(emb[d_plot, 0], emb[d_plot, 1], s=10, c=C_BLUE, alpha=0.80,
               linewidths=0, zorder=3)
    # highlighted P2RY1 PDB ligands
    pdb_lig = {"CHEMBL435402": ("2MeSADP", (6, 6)),
               "CHEMBL444278": ("MRS2500", (8, -5)),
               "CHEMBL2333770": ("BPTU", (8, -9))}
    for cid, (lab, off) in pdb_lig.items():
        idx = np.where(names == cid)[0]
        if len(idx):
            i = idx[0]
            ax.scatter(emb[i, 0], emb[i, 1], marker="*", s=62, facecolor=C_ORANGE,
                       edgecolor="white", linewidth=0.6, zorder=7)
            ax.annotate(lab, (emb[i, 0], emb[i, 1]), xytext=off,
                        textcoords="offset points", fontsize=5.4,
                        color=C_ORANGE, fontweight="bold", zorder=10,
                        bbox=bg_txt,
                        arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=0.55))
    # diquafosol (shared)
    if len(shared_idx_P):
        i = shared_idx_P[0]
        ax.scatter(emb[i, 0], emb[i, 1], marker="*", s=72, facecolor="#E0B000",
                   edgecolor="#333333", linewidth=0.65, zorder=8)
        ax.annotate("diquafosol (shared)", (emb[i, 0], emb[i, 1]),
                    xytext=(8, 5), textcoords="offset points", fontsize=5.3,
                    color="#333333", fontweight="bold", zorder=10, bbox=bg_txt,
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.55))
    # a few annotated T2D drugs
    drug_ann = {
        "NDAUXUAQIAJITI-UHFFFAOYSA-N": ("albuterol", (-46, -6)),
        "GJSURZIOUXUGAL-UHFFFAOYSA-N": ("clonidine", (8, -10)),
        "UZHSEJADLWPNLE-GRGSLBFTSA-N": ("naloxone", (8, 4)),
    }
    for ik, (lab, off) in drug_ann.items():
        idx = np.where(names == ik)[0]
        if len(idx):
            i = idx[0]
            ax.scatter(emb[i, 0], emb[i, 1], s=20, marker="o", facecolor="white",
                       edgecolor=C_BLUE, linewidth=0.85, zorder=7)
            ax.annotate(lab, (emb[i, 0], emb[i, 1]), xytext=off,
                        textcoords="offset points", fontsize=5.3, color=C_BLUE,
                        zorder=10, bbox=bg_txt,
                        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.55))
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_VIOLET,
               alpha=0.6, markersize=4.5, label=f"P2RY1 ligands (n = {int(isP.sum())})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE,
               markersize=4.5, label=f"Approved GPCR drugs, T2D targets (n = {int(isD.sum())})"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_ORANGE,
               markeredgecolor="white", markersize=6.5, label="P2RY1 PDB ligands"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#E0B000",
               markeredgecolor="#333333", markersize=6.5, label="Shared (diquafosol)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.30),
              ncol=2, frameon=False, fontsize=5.4, handletextpad=0.35,
              columnspacing=0.8, labelspacing=0.25, borderaxespad=0.0)
    ax.axis("off")
    ax.set_title("ECFP4 chemical space (t-SNE, Tanimoto distance)", fontsize=8, pad=4)
    panel_label(ax, "A", x=-0.02, y=1.01)

    # ---------------- Panel B: cross-set NN similarity ----------------
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0.10, 1.0, 46)
    ax.hist(max_p2d, bins=bins, density=True, histtype="stepfilled",
            color=C_VIOLET, alpha=0.25, edgecolor="none", zorder=2)
    ax.hist(max_p2d, bins=bins, density=True, histtype="step",
            color=C_VIOLET, lw=1.45, zorder=3,
            label="P2RY1 ligand \u2192 nearest approved T2D drug")
    ax.hist(max_d2p, bins=bins, density=True, histtype="step",
            color=C_BLUE, lw=1.45, zorder=3,
            label="Approved T2D drug \u2192 nearest P2RY1 ligand")
    ax.axvline(np.median(max_p2d), color=C_VIOLET, lw=0.85, ls=(0, (3, 2)), zorder=1)
    ax.axvline(np.median(max_d2p), color=C_BLUE, lw=0.85, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0.10, 1.02)
    ax.set_xlabel("Maximum Tanimoto similarity to the other set", fontsize=7.2)
    ax.set_ylabel("Density", fontsize=7.2)
    ax.set_title("P2RY1 ligands are chemically distinct from approved T2D drugs",
                 fontsize=7.8, pad=4)
    ax.legend(loc="upper right", frameon=False, fontsize=5.2,
              handlelength=1.4, handletextpad=0.4, labelspacing=0.25,
              borderaxespad=0.25)
    ax.text(0.98, 0.70,
            f"P2RY1 ligands: median {np.median(max_p2d):.2f}; "
            f"{100*(max_p2d>=0.4).mean():.0f}% \u2265 0.4\n"
            f"T2D drugs: median {np.median(max_d2p):.2f}; "
            f"{100*(max_d2p>=0.4).mean():.1f}% \u2265 0.4",
            transform=ax.transAxes, va="top", ha="right", fontsize=5.2,
            color="#333333", linespacing=1.3)
    panel_label(ax, "B", x=-0.15, y=1.07)

    # ---------------- Panel C: within-set NN similarity ----------------
    ax = fig.add_subplot(gs[1, 0])
    bins2 = np.linspace(0.15, 1.0, 44)
    ax.hist(nnP, bins=bins2, density=True, histtype="stepfilled",
            color=C_VIOLET, alpha=0.25, edgecolor="none", zorder=2)
    ax.hist(nnP, bins=bins2, density=True, histtype="step", color=C_VIOLET,
            lw=1.45, zorder=3, label=f"P2RY1 ligands (median {np.median(nnP):.2f})")
    ax.hist(nnD, bins=bins2, density=True, histtype="stepfilled",
            color=C_BLUE, alpha=0.15, edgecolor="none", zorder=2)
    ax.hist(nnD, bins=bins2, density=True, histtype="step", color=C_BLUE,
            lw=1.45, zorder=3,
            label=f"Approved T2D drugs (median {np.median(nnD):.2f})")
    ax.axvline(np.median(nnP), color=C_VIOLET, lw=0.85, ls=(0, (3, 2)), zorder=1)
    ax.axvline(np.median(nnD), color=C_BLUE, lw=0.85, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0.15, 1.02)
    ax.set_xlabel("Nearest-neighbour Tanimoto similarity within set", fontsize=7.2)
    ax.set_ylabel("Density", fontsize=7.2)
    ax.set_title("P2RY1 ligands form dense analog series", fontsize=7.8, pad=4)
    ax.legend(loc="upper left", frameon=False, fontsize=5.3, handlelength=1.4,
              handletextpad=0.4, labelspacing=0.25, borderaxespad=0.25)
    panel_label(ax, "C", x=-0.15, y=1.07)

    # ---------------- Panel D: potency profile ----------------
    ax = fig.add_subplot(gs[1, 1])
    pv = pchem[isP]
    pv = pv[np.isfinite(pv)]
    bins3 = np.linspace(4.0, 11.0, 29)
    ax.hist(pv, bins=bins3, color=C_TEAL, alpha=0.75, edgecolor="white",
            linewidth=0.55, zorder=3)
    ax.set_ylim(0, 180)
    ax.axvline(np.median(pv), color="#333333", lw=0.95, ls=(0, (3, 2)), zorder=4)
    ax.text(np.median(pv), 172, f"median {np.median(pv):.2f}",
            fontsize=5.4, color="#333333", va="top", ha="center")
    ypos_lbl = {"2MeSADP": 158, "MRS2500": 140, "BPTU": 122}
    for cid, lab in [("CHEMBL435402", "2MeSADP"),
                     ("CHEMBL444278", "MRS2500"),
                     ("CHEMBL2333770", "BPTU")]:
        idx = np.where((names == cid) & isP)[0]
        if len(idx):
            v = pchem[idx[0]]
            if np.isfinite(v):
                ax.axvline(v, color=C_ORANGE, lw=0.85, alpha=0.75, zorder=2)
                ax.text(v + 0.08, ypos_lbl[lab], lab, rotation=90,
                        fontsize=4.9, color=C_ORANGE, ha="right", va="center")
    ax.set_xlim(4.0, 11.0)
    ax.set_xlabel("pChEMBL (best value per ligand)", fontsize=7.2)
    ax.set_ylabel("Ligands (n)", fontsize=7.2)
    n_p = int(np.isfinite(pchem[isP]).sum())
    ax.set_title(f"Potency of P2RY1 ligands (n = {n_p} with pChEMBL)",
                 fontsize=7.8, pad=4)
    ax.text(0.03, 0.96,
            f"{int((pv >= 7).sum())} with pChEMBL \u2265 7\n"
            f"({100*(pv >= 7).mean():.0f}% of measured)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.4,
            color="#333333", linespacing=1.3)
    panel_label(ax, "D", x=-0.15, y=1.07)

    save_all(fig, "Figure9_p2ry1_chemspace", OUTDIR)


if __name__ == "__main__":
    make_fig9()
    print("saved Figure 9")
