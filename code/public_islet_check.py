#!/usr/bin/env python3
"""Check P2RY1 expression in three public human islet scRNA-seq datasets.

Datasets (T2D vs non-diabetic):
  - GSE81608 (Xin et al., SMART-seq, RPKM; Entrez row 5028 = P2RY1)
  - GSE86469 (Lawlor et al., RSEM expected counts; ENSG00000169860)
  - GSE83139 (Wang et al., C1; normalized CPM; gene symbol P2RY1)

Cell-level values are summarised at donor level for beta cells, because
cells from one donor are not independent.  The small donor numbers (3-12)
mean the Mann-Whitney p-values are descriptive, not definitive.
"""
import csv
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.environ.get("ISLET_DATA_DIR", os.path.join(ROOT, "data", "public_islet_raw"))
OUT = os.path.join(ROOT, "data")

GSE81608_ENTREZ = "5028"          # P2RY1
GSE86469_ENSG = "ENSG00000169860"  # P2RY1


def parse_series_matrix(path):
    """Return list of dicts, one per GEO sample, from a series matrix."""
    titles = None
    rows = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                rows.append(vals)
    if titles is None:
        raise RuntimeError(f"no Sample_title in {path}")
    meta = []
    for i, title in enumerate(titles):
        d = {"title": title}
        for vals in rows:
            if i >= len(vals):
                continue
            v = vals[i]
            if ":" in v:
                k, val = v.split(":", 1)
                d[k.strip()] = val.strip()
        meta.append(d)
    return meta


def norm_ct(x):
    x = str(x).strip().lower()
    if x in ("beta", "b"):
        return "beta"
    if x in ("alpha", "a"):
        return "alpha"
    if x in ("delta", "d"):
        return "delta"
    if x in ("pp", "gamma/pp", "pp/gamma"):
        return "pp"
    return x or "other"


def norm_disease(x):
    x = str(x).strip().lower()
    if x in ("t2d", "type 2 diabetic", "type 2 diabetes"):
        return "T2D"
    if x in ("non-diabetic", "non diabetic", "control", "nd"):
        return "ND"
    if x in ("t1d", "type 1 diabetes", "type 1 diabetic"):
        return "T1D"
    return x


def read_gse81608():
    meta = parse_series_matrix(os.path.join(D, "GSE81608_series_matrix.txt.gz"))
    # sample columns are Sample_1 ... Sample_1600
    for i, m in enumerate(meta):
        m["cell"] = f"Sample_{i + 1}"
        m["donor"] = m.get("donor id", "")
        m["disease"] = norm_disease(m.get("condition", ""))
        m["cell_type"] = norm_ct(m.get("cell subtype", ""))

    path = os.path.join(D, "GSE81608_human_islets_rpkm.txt.gz")
    expr = None
    header = None
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.startswith(GSE81608_ENTREZ + "\t"):
                vals = line.rstrip("\n").split("\t")
                expr = [float(x) if x not in ("", "NA", "NaN") else np.nan for x in vals[1:]]
                break
    if expr is None:
        raise RuntimeError("P2RY1 row not found in GSE81608")
    if len(expr) != len(meta):
        raise RuntimeError(f"GSE81608 length mismatch: expr={len(expr)} meta={len(meta)}")
    for m, v in zip(meta, expr):
        m["expr"] = v
    return "GSE81608", meta


def read_gse86469():
    meta = parse_series_matrix(os.path.join(D, "GSE86469_series_matrix.txt.gz"))
    for m in meta:
        m["cell"] = m["title"]
        m["donor"] = m.get("islet unos id", "")
        m["disease"] = norm_disease(m.get("disease", ""))
        m["cell_type"] = norm_ct(m.get("cell type", ""))

    path = os.path.join(D, "GSE86469_GEO.islet.single.cell.processed.data.RSEM.raw.expected.counts.csv.gz")
    df = pd.read_csv(path, index_col=0)
    if GSE86469_ENSG not in df.index:
        raise RuntimeError("P2RY1 row not found in GSE86469")
    row = df.loc[GSE86469_ENSG].astype(float)
    totals = df.sum(axis=0).astype(float)
    cpm = row / totals.replace(0, np.nan) * 1e6
    # GSE86469 column names match titles; align explicitly.
    expr_map = cpm.to_dict()
    for m in meta:
        m["expr"] = float(expr_map.get(m["cell"], np.nan))
    return "GSE86469", meta


def read_gse83139():
    meta = []
    for fn in ["GSE83139-GPL11154_series_matrix.txt.gz", "GSE83139-GPL16791_series_matrix.txt.gz"]:
        meta.extend(parse_series_matrix(os.path.join(D, fn)))
    for m in meta:
        # title is "AAJF122 12730"; expression column is "reads.12730"
        parts = m["title"].split()
        m["cell_id"] = parts[-1]
        m["cell"] = "reads." + m["cell_id"]
        donor = parts[0] if parts else ""
        if "HP-15085" in donor:
            donor = "HP-15085"  # fresh and 8-day culture are the same donor
        m["donor"] = donor
        m["disease"] = norm_disease(m.get("health", ""))
        if donor in ("ICRH76", "ICRH80"):
            m["disease"] = "child"  # paediatric non-diabetic donors; exclude from adult T2D comparison
        m["cell_type"] = norm_ct(m.get("curated-cell-type", ""))

    path = os.path.join(D, "GSE83139_tbx-v-f-norm-ntv-cpms.csv.gz")
    # Stream the transcript-level CPM matrix and sum P2RY1 transcripts.
    sum_by_cell = None
    header = None
    with gzip.open(path, "rt", errors="replace") as f:
        header = next(csv.reader(f, delimiter="\t"))
        gene_i = header.index("gene")
        ncol = len(header)
        sum_by_cell = np.zeros(ncol, dtype=float)
        found = 0
        for row in csv.reader(f, delimiter="\t"):
            if len(row) <= gene_i:
                continue
            if row[gene_i] == "P2RY1":
                found += 1
                for j in range(gene_i + 1, ncol):
                    try:
                        sum_by_cell[j] += float(row[j])
                    except ValueError:
                        pass
    if found == 0:
        raise RuntimeError("P2RY1 row not found in GSE83139")
    col_to_val = {header[j]: float(sum_by_cell[j]) for j in range(gene_i + 1, ncol)}
    for m in meta:
        m["expr"] = col_to_val.get(m["cell"], np.nan)
    return "GSE83139", meta


def summarize_dataset(name, meta):
    df = pd.DataFrame(meta)
    df["expr"] = pd.to_numeric(df["expr"], errors="coerce")
    df = df[df["expr"].notna()].copy()
    adf = df[df["disease"].isin(["ND", "T2D"])].copy()
    # Keep beta cells and all endocrine cells for summaries.
    out = {"dataset": name, "n_cells_total": int(len(df)),
           "n_cells_included_adult_nd_t2d": int(len(adf)), "groups": {}}
    for grp in ["ND", "T2D"]:
        g = df[(df.disease == grp) & (df.cell_type == "beta")]
        donors = g.groupby("donor")["expr"].mean()
        out["groups"][grp] = {
            "n_beta_cells": int(len(g)),
            "n_donors": int(len(donors)),
            "beta_mean_cpm": round(float(g.expr.mean()), 4) if len(g) else None,
            "beta_median_cpm": round(float(g.expr.median()), 4) if len(g) else None,
            "beta_detection_rate": round(float((g.expr > 0).mean()), 4) if len(g) else None,
            "donor_beta_means": {str(k): round(float(v), 4) for k, v in donors.items()},
        }
    nd = df[(df.disease == "ND") & (df.cell_type == "beta")].groupby("donor")["expr"].mean()
    t2 = df[(df.disease == "T2D") & (df.cell_type == "beta")].groupby("donor")["expr"].mean()
    if len(nd) >= 2 and len(t2) >= 2:
        p = float(mannwhitneyu(nd.values, t2.values, alternative="two-sided").pvalue)
        lfc = float(np.log2((t2.mean() + 1.0) / (nd.mean() + 1.0)))
    else:
        p, lfc = None, None
    out["beta_donor_comparison"] = {
        "ND_mean_of_donor_means": round(float(nd.mean()), 4) if len(nd) else None,
        "T2D_mean_of_donor_means": round(float(t2.mean()), 4) if len(t2) else None,
        "log2FC_T2D_vs_ND_plus1": round(lfc, 4) if lfc is not None else None,
        "mannwhitney_p": p,
        "note": "donor-level mean; small donor n, p descriptive only",
    }
    # cell-type mean expression (all diseases), beta vs other endocrine
    ct = {}
    for ctname in ["alpha", "beta", "delta", "pp"]:
        g = adf[adf.cell_type == ctname]
        if len(g):
            ct[ctname] = {
                "n_cells": int(len(g)),
                "mean_cpm": round(float(g.expr.mean()), 4),
                "median_cpm": round(float(g.expr.median()), 4),
                "detection_rate": round(float((g.expr > 0).mean()), 4),
            }
    out["cell_type_expression"] = ct
    return df, out


def main():
    frames = []
    summaries = []
    for fn in [read_gse81608, read_gse86469, read_gse83139]:
        name, meta = fn()
        df, s = summarize_dataset(name, meta)
        # cell table columns
        keep = ["cell", "donor", "disease", "cell_type", "expr"]
        df = df.copy()
        df["dataset"] = name
        frames.append(df[keep + ["dataset"]])
        summaries.append(s)
        print(json.dumps(s, indent=2, ensure_ascii=False), flush=True)

    all_cells = pd.concat(frames, ignore_index=True)
    all_cells = all_cells[all_cells.disease.isin(["ND", "T2D"])]
    all_cells.to_csv(os.path.join(OUT, "p2ry1_public_islet_cells.csv"), index=False)

    summary = {
        "gene": "P2RY1",
        "datasets": summaries,
        "caveats": [
            "Public datasets use different platforms/normalisation (RPKM, RSEM-CPM, CPM); compare within dataset only.",
            "Donor numbers are small (GSE83139: 3 ND vs 2 T2D), so Mann-Whitney p-values are descriptive.",
            "No disease/Genotype perturbation is performed; this is expression association, not functional validation.",
        ],
    }
    path = os.path.join(OUT, "p2ry1_public_islet_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("WROTE", path)
    print("WROTE", os.path.join(OUT, "p2ry1_public_islet_cells.csv"))


if __name__ == "__main__":
    main()