#!/usr/bin/env python3
"""De-biased T2D GPCR target prioritization benchmark.

Question: is P2RY1's high balanced rank driven by ligand/structure/literature
volume, and does a knowledge-volume-adjusted score still recover known T2D
clinical targets?

Inputs (remote 91):
  m7/benchmark_targets_MONDO_0005148.csv  (221 T2D targets + clinical flags)
  m8/results/external_target_evidence.csv (PDB counts etc.)
Outputs:
  m9_discovery/t2d_debias_ranking.csv
  m9_discovery/t2d_debias_summary.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INPUT = os.path.join(ROOT, "data", "inputs")
OUT = os.path.join(ROOT, "data")


def auroc(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n1 = int(y.sum())
    if n1 == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / n1)


def recall_at_k(y, score, k):
    y = np.asarray(y, int)
    n1 = int(y.sum())
    if n1 == 0:
        return None
    order = np.argsort(-np.asarray(score, float), kind="mergesort")[:k]
    return float(y[order].sum() / n1)


def eval_scores(df, pos_col, score_cols):
    y = df[pos_col].astype(bool).to_numpy()
    out = {"n": int(len(df)), "n_pos": int(y.sum())}
    for c in score_cols:
        sc = df[c].astype(float).to_numpy()
        out[c] = {
            "auroc": auroc(y, sc),
            "ap": ap(y, sc),
            "recall@10": recall_at_k(y, sc, 10),
            "recall@20": recall_at_k(y, sc, 20),
            "precision@10": float(y[np.argsort(-sc)[:10]].mean()),
        }
    return out


def residualize(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return resid, beta


def main():
    df = pd.read_csv(os.path.join(INPUT, "benchmark_targets_MONDO_0005148.csv"))
    ev = pd.read_csv(os.path.join(INPUT, "external_target_evidence.csv"))
    ev = ev.drop_duplicates("display_symbol", keep="first")
    df = df.merge(
        ev[["display_symbol", "sc_t2d", "n_pdb", "has_structure", "n_ligand_pdb"]],
        left_on="ot_symbol", right_on="display_symbol", how="left",
    )
    for c in ["n_ligands", "n_potent_ligands", "lit_n", "n_pdb"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0)

    # Knowledge-volume covariates: how much ligand/structure/literature attention a target has received.
    X = np.column_stack([
        np.log1p(df["n_ligands"].astype(float)),
        np.log1p(df["n_potent_ligands"].astype(float)),
        np.log1p(df["lit_n"].astype(float)),
        np.log1p(df["n_pdb"].astype(float)),
    ])
    df["resid_bio"], beta_bio = residualize(df["bio_score"].astype(float).to_numpy(), X)
    df["resid_balanced"], beta_bal = residualize(df["balanced_score_50"].astype(float).to_numpy(), X)
    # A biological-evidence score that excludes dt_literature (which can itself be attention-driven).
    bio_cols = ["dt_genetic_association", "dt_somatic_mutation", "dt_animal_model",
                "dt_rna_expression", "dt_affected_pathway"]
    df["bio_no_lit"] = df[bio_cols].max(axis=1)
    df["resid_bio_no_lit"], beta_no_lit = residualize(df["bio_no_lit"].astype(float).to_numpy(), X)
    # A second, more aggressive adjustment: also remove tractability (which embeds ligand/chem/lit).
    X2 = np.column_stack([X, df["tractability_score"].astype(float).to_numpy()])
    df["resid_disease"], beta_dis = residualize(df["disease_score"].astype(float).to_numpy(), X2)

    # Percentile scores already in the table.
    df["bio_balanced_50"] = 0.5 * df["bio_score"].rank(pct=True) + 0.5 * df["tractability_pct"].astype(float)
    df["genetic_balanced_50"] = 0.5 * df["genetic_score"].rank(pct=True) + 0.5 * df["tractability_pct"].astype(float)

    score_cols = [
        "disease_score", "balanced_score_50", "bio_score", "bio_no_lit", "genetic_score",
        "tractability_score", "bio_balanced_50", "genetic_balanced_50",
        "resid_bio", "resid_balanced", "resid_bio_no_lit", "resid_disease",
    ]
    for c in score_cols:
        df["rank_" + c] = df[c].rank(ascending=False, method="min").astype(int)
        df["pct_" + c] = df[c].rank(pct=True, method="average")

    # Spearman correlation of knowledge volume with score/rank.
    knowledge = np.log1p(df["n_ligands"]) + np.log1p(df["n_potent_ligands"]) + np.log1p(df["lit_n"]) + np.log1p(df["n_pdb"])
    corr = {}
    for c in ["disease_score", "balanced_score_50", "bio_score", "genetic_score", "tractability_score"]:
        r, p = spearmanr(knowledge, df[c])
        corr[c] = {"spearman_r": round(float(r), 4), "p": float(p)}

    # P2RY1 comparison.
    p = df[df["ot_symbol"] == "P2RY1"].iloc[0]
    p2ry1 = {
        "rank_disease": int(p["disease_rank"]),
        "rank_balanced": int(p["balanced_rank_50"]),
        "rank_bio": int(p["rank_bio_score"]),
        "rank_bio_no_lit": int(p["rank_bio_no_lit"]),
        "rank_genetic": int(p["rank_genetic_score"]),
        "rank_tractability": int(p["tractability_rank"]),
        "rank_resid_bio": int(p["rank_resid_bio"]),
        "rank_resid_bio_no_lit": int(p["rank_resid_bio_no_lit"]),
        "rank_resid_balanced": int(p["rank_resid_balanced"]),
        "rank_resid_disease": int(p["rank_resid_disease"]),
        "pct_resid_bio": round(float(p["pct_resid_bio"]), 4),
        "pct_resid_balanced": round(float(p["pct_resid_balanced"]), 4),
        "n_ligands": int(p["n_ligands"]),
        "n_potent_ligands": int(p["n_potent_ligands"]),
        "lit_n": int(p["lit_n"]),
        "n_pdb": int(p["n_pdb"]) if pd.notna(p["n_pdb"]) else 0,
        "sc_t2d": float(p["sc_t2d"]) if pd.notna(p["sc_t2d"]) else None,
    }
    # Same-ligand-count strata: where does P2RY1 sit among targets with a comparable ligand count?
    df["lig_bin"] = pd.qcut(df["n_ligands"].rank(method="first"), 5, labels=False, duplicates="drop")
    p = df[df["ot_symbol"] == "P2RY1"].iloc[0]
    same_bin = df[df["lig_bin"] == p["lig_bin"]]
    p2ry1["lig_bin_quintile"] = int(p["lig_bin"])
    p2ry1["n_targets_same_lig_bin"] = int(len(same_bin))
    p2ry1["pct_bio_within_lig_bin"] = round(float((same_bin["bio_score"] < p["bio_score"]).mean() * 100), 1)
    p2ry1["pct_balanced_within_lig_bin"] = round(float((same_bin["balanced_score_50"] < p["balanced_score_50"]).mean() * 100), 1)

    # Clinical target recovery (descriptive; disease_score/balanced contain clinical datatype -> circular).
    pos_defs = ["is_approved", "is_late", "is_clinical"]
    metrics = {}
    for pos in pos_defs:
        metrics[pos] = eval_scores(df, pos, score_cols)

    summary = {
        "n_targets": int(len(df)),
        "positives": {k: int(df[k].sum()) for k in pos_defs},
        "knowledge_volume_correlation": corr,
        "p2ry1": p2ry1,
        "metrics": metrics,
        "residual_models": {
            "resid_bio": "bio_score ~ 1 + log1p(n_ligands) + log1p(n_potent_ligands) + log1p(lit_n) + log1p(n_pdb)",
            "resid_balanced": "balanced_score_50 ~ same covariates",
            "resid_disease": "disease_score ~ same covariates + tractability_score",
        },
        "note": "disease_score and balanced_score_50 include clinical evidence; their AUROC for clinical positives is partly circular. resid_* remove knowledge-volume proxies but are exploratory.",
    }

    df.to_csv(os.path.join(OUT, "t2d_debias_ranking.csv"), index=False)
    with open(os.path.join(OUT, "t2d_debias_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("WROTE", os.path.join(OUT, "t2d_debias_ranking.csv"))
    print("WROTE", os.path.join(OUT, "t2d_debias_summary.json"))


if __name__ == "__main__":
    main()