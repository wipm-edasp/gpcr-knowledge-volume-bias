#!/usr/bin/env python3
"""Compare P2RY1 with seven T2D candidate/control GPCRs in three public islet scRNA-seq datasets."""
import csv
import gzip
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.environ.get("ISLET_DATA_DIR", os.path.join(ROOT, "data", "public_islet_raw"))
OUT = os.path.join(ROOT, "data")

GENES = {
    "P2RY1": ("5028", "ENSG00000169860"),
    "GPR6": ("2830", "ENSG00000146360"),
    "FFAR1": ("2864", "ENSG00000126266"),
    "GPR119": ("139760", "ENSG00000147262"),
    "SSTR5": ("6755", "ENSG00000162009"),
    "ADRA2A": ("150", "ENSG00000150594"),
    "GLP1R": ("2740", "ENSG00000112164"),
    "GIPR": ("2696", "ENSG00000010310"),
}


def parse_series_matrix(path):
    titles = None
    rows = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                rows.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])
    meta = []
    for i, title in enumerate(titles):
        d = {"title": title}
        for vals in rows:
            if i < len(vals) and ":" in vals[i]:
                k, val = vals[i].split(":", 1)
                d[k.strip()] = val.strip()
        meta.append(d)
    return meta


def norm_ct(x):
    x = str(x).strip().lower()
    return {"b": "beta", "a": "alpha", "d": "delta", "gamma/pp": "pp"}.get(x, x)


def norm_disease(x):
    x = str(x).strip().lower()
    if x in ("t2d", "type 2 diabetic", "type 2 diabetes"):
        return "T2D"
    if x in ("non-diabetic", "non diabetic", "control", "nd"):
        return "ND"
    if x in ("t1d", "type 1 diabetes", "type 1 diabetic"):
        return "T1D"
    return x


def collect_gse81608():
    meta = parse_series_matrix(os.path.join(D, "GSE81608_series_matrix.txt.gz"))
    for i, m in enumerate(meta):
        m.update(cell=f"Sample_{i+1}", donor=m.get("donor id", ""),
                 disease=norm_disease(m.get("condition", "")),
                 cell_type=norm_ct(m.get("cell subtype", "")))
    targets = {e: g for g, (e, _) in GENES.items()}
    vals = {}
    with gzip.open(os.path.join(D, "GSE81608_human_islets_rpkm.txt.gz"), "rt") as f:
        f.readline()
        for line in f:
            gid = line.split("\t", 1)[0]
            if gid in targets:
                arr = line.rstrip("\n").split("\t")[1:]
                vals[targets[gid]] = [float(x) if x not in ("", "NA") else np.nan for x in arr]
    out = []
    for g, arr in vals.items():
        for m, v in zip(meta, arr):
            out.append({"dataset": "GSE81608", "gene": g, "donor": m["donor"],
                        "disease": m["disease"], "cell_type": m["cell_type"], "expr": v})
    return pd.DataFrame(out)


def collect_gse86469():
    meta = parse_series_matrix(os.path.join(D, "GSE86469_series_matrix.txt.gz"))
    for m in meta:
        m.update(cell=m["title"], donor=m.get("islet unos id", ""),
                 disease=norm_disease(m.get("disease", "")),
                 cell_type=norm_ct(m.get("cell type", "")))
    df = pd.read_csv(os.path.join(D, "GSE86469_GEO.islet.single.cell.processed.data.RSEM.raw.expected.counts.csv.gz"), index_col=0)
    totals = df.sum(axis=0).astype(float).replace(0, np.nan)
    out = []
    for g, (_, ensg) in GENES.items():
        if ensg not in df.index:
            continue
        cpm = df.loc[ensg].astype(float) / totals * 1e6
        mp = cpm.to_dict()
        for m in meta:
            out.append({"dataset": "GSE86469", "gene": g, "donor": m["donor"],
                        "disease": m["disease"], "cell_type": m["cell_type"], "expr": float(mp.get(m["cell"], np.nan))})
    return pd.DataFrame(out)


def collect_gse83139():
    meta = []
    for fn in ["GSE83139-GPL11154_series_matrix.txt.gz", "GSE83139-GPL16791_series_matrix.txt.gz"]:
        meta.extend(parse_series_matrix(os.path.join(D, fn)))
    for m in meta:
        parts = m["title"].split()
        cid = parts[-1] if parts else ""
        donor = parts[0] if parts else ""
        if "HP-15085" in donor:
            donor = "HP-15085"
        m.update(cell="reads." + cid, donor=donor,
                 disease=norm_disease(m.get("health", "")),
                 cell_type=norm_ct(m.get("curated-cell-type", "")))
        if donor in ("ICRH76", "ICRH80"):
            m["disease"] = "child"
    path = os.path.join(D, "GSE83139_tbx-v-f-norm-ntv-cpms.csv.gz")
    sums = {g: None for g in GENES}
    header = None
    with gzip.open(path, "rt", errors="replace") as f:
        header = next(csv.reader(f, delimiter="\t"))
        gi = header.index("gene")
        for row in csv.reader(f, delimiter="\t"):
            if len(row) <= gi:
                continue
            g = row[gi]
            if g in sums:
                if sums[g] is None:
                    sums[g] = np.zeros(len(header), dtype=float)
                for j in range(gi + 1, len(header)):
                    try:
                        sums[g][j] += float(row[j])
                    except ValueError:
                        pass
    out = []
    for g, arr in sums.items():
        if arr is None:
            continue
        mp = {header[j]: float(arr[j]) for j in range(gi + 1, len(header))}
        for m in meta:
            out.append({"dataset": "GSE83139", "gene": g, "donor": m["donor"],
                        "disease": m["disease"], "cell_type": m["cell_type"], "expr": mp.get(m["cell"], np.nan)})
    return pd.DataFrame(out)


def main():
    df = pd.concat([collect_gse81608(), collect_gse86469(), collect_gse83139()], ignore_index=True)
    df = df[df.disease.isin(["ND", "T2D"])].copy()
    df.to_csv(os.path.join(OUT, "public_islet_shortlist_cells.csv"), index=False)

    rows = []
    for (ds, gene), sub in df.groupby(["dataset", "gene"]):
        beta = sub[sub.cell_type == "beta"]
        nd = beta[beta.disease == "ND"].groupby("donor")["expr"].mean()
        t2 = beta[beta.disease == "T2D"].groupby("donor")["expr"].mean()
        if len(nd) >= 2 and len(t2) >= 2:
            p = float(mannwhitneyu(nd.values, t2.values, alternative="two-sided").pvalue)
            lfc = float(np.log2((t2.mean() + 1) / (nd.mean() + 1)))
        else:
            p, lfc = None, None
        rows.append({
            "dataset": ds, "gene": gene,
            "n_nd_donors": len(nd), "n_t2d_donors": len(t2),
            "nd_donor_mean_beta": round(float(nd.mean()), 4) if len(nd) else None,
            "t2d_donor_mean_beta": round(float(t2.mean()), 4) if len(t2) else None,
            "log2FC_t2d_vs_nd_plus1": round(lfc, 4) if lfc is not None else None,
            "mannwhitney_p": p,
            "beta_detection_nd": round(float((beta[beta.disease == "ND"].expr > 0).mean()), 4),
            "beta_detection_t2d": round(float((beta[beta.disease == "T2D"].expr > 0).mean()), 4),
            "alpha_mean": round(float(sub[sub.cell_type == "alpha"].expr.mean()), 4),
            "all_beta_mean": round(float(beta.expr.mean()), 4),
        })
    res = pd.DataFrame(rows).sort_values(["dataset", "gene"])
    res.to_csv(os.path.join(OUT, "public_islet_shortlist_summary.csv"), index=False)
    with open(os.path.join(OUT, "public_islet_shortlist_summary.json"), "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(res.to_string(index=False))
    print("WROTE", os.path.join(OUT, "public_islet_shortlist_summary.csv"))


if __name__ == "__main__":
    main()