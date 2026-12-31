#!/usr/bin/env python3
"""Cross-disease de-biasing benchmark for GPCR target prioritization.

Diseases: IPF (EFO_0000768), Asthma (MONDO_0004979), T2D (MONDO_0005148).
For each disease, the same knowledge-volume residualisation is applied and
clinical-target recovery is evaluated.  disease_score / balanced_score_50
include clinical evidence, so their AUROC for clinical positives is partly
circular and is reported only for reference.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INPUT = os.path.join(ROOT, "data", "inputs")
OUT = os.path.join(ROOT, "data")
DISEASES = {
    "IPF": "EFO_0000768",
    "Asthma": "MONDO_0004979",
    "T2D": "MONDO_0005148",
}


def auroc(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(y, score):
    y = np.asarray(y, int); score = np.asarray(score, float)
    n1 = int(y.sum())
    if n1 == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / n1)


def recall_at_k(y, score, k):
    y = np.asarray(y, int); n1 = int(y.sum())
    if n1 == 0:
        return None
    order = np.argsort(-np.asarray(score, float), kind="mergesort")[:k]
    return float(y[order].sum() / n1)


def residualize(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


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
            "precision@10": float(y[np.argsort(-sc)[:10]].mean()) if len(y) >= 10 else None,
        }
    return out


def analyze(disease, efo):
    df = pd.read_csv(os.path.join(INPUT, f"benchmark_targets_{efo}.csv"))
    ev = pd.read_csv(os.path.join(INPUT, "external_target_evidence.csv"))
    ev = ev.drop_duplicates("display_symbol", keep="first")
    df = df.merge(ev[["display_symbol", "n_pdb"]], left_on="ot_symbol", right_on="display_symbol", how="left")
    for c in ["n_ligands", "n_potent_ligands", "lit_n", "n_pdb"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0)

    X = np.column_stack([
        np.log1p(df["n_ligands"].astype(float)),
        np.log1p(df["n_potent_ligands"].astype(float)),
        np.log1p(df["lit_n"].astype(float)),
        np.log1p(df["n_pdb"].astype(float)),
    ])
    df["resid_bio"] = residualize(df["bio_score"].astype(float).to_numpy(), X)
    df["resid_balanced"] = residualize(df["balanced_score_50"].astype(float).to_numpy(), X)
    bio_cols = ["dt_genetic_association", "dt_somatic_mutation", "dt_animal_model",
                "dt_rna_expression", "dt_affected_pathway"]
    df["bio_no_lit"] = df[bio_cols].max(axis=1)
    df["resid_bio_no_lit"] = residualize(df["bio_no_lit"].astype(float).to_numpy(), X)
    X2 = np.column_stack([X, df["tractability_score"].astype(float).to_numpy()])
    df["resid_disease"] = residualize(df["disease_score"].astype(float).to_numpy(), X2)
    df["bio_balanced_50"] = 0.5 * df["bio_score"].rank(pct=True) + 0.5 * df["tractability_pct"].astype(float)
    df["genetic_balanced_50"] = 0.5 * df["genetic_score"].rank(pct=True) + 0.5 * df["tractability_pct"].astype(float)

    score_cols = ["disease_score", "balanced_score_50", "bio_score", "bio_no_lit", "genetic_score",
                  "tractability_score", "bio_balanced_50", "genetic_balanced_50",
                  "resid_bio", "resid_balanced", "resid_bio_no_lit", "resid_disease"]
    for c in score_cols:
        df["rank_" + c] = df[c].rank(ascending=False, method="min").astype(int)

    knowledge = np.log1p(df["n_ligands"]) + np.log1p(df["n_potent_ligands"]) + np.log1p(df["lit_n"]) + np.log1p(df["n_pdb"])
    corr = {}
    for c in ["disease_score", "balanced_score_50", "bio_score", "genetic_score", "tractability_score"]:
        r, p = spearmanr(knowledge, df[c])
        corr[c] = {"spearman_r": round(float(r), 4), "p": float(p)}

    pos_defs = [x for x in ["is_approved", "is_late", "is_clinical"] if x in df.columns]
    metrics = {pos: eval_scores(df, pos, score_cols) for pos in pos_defs if df[pos].sum() > 0}
    out = {
        "disease": disease, "efo": efo, "n_targets": int(len(df)),
        "positives": {k: int(df[k].sum()) for k in pos_defs},
        "knowledge_volume_correlation": corr,
        "metrics": metrics,
    }
    df.to_csv(os.path.join(OUT, f"cross_disease_debias_ranking_{disease}.csv"), index=False)
    return out, df


def main():
    all_out = {}
    summary_rows = []
    for disease, efo in DISEASES.items():
        out, df = analyze(disease, efo)
        all_out[disease] = out
        for pos, met in out["metrics"].items():
            for score in ["balanced_score_50", "tractability_score", "bio_balanced_50",
                          "genetic_balanced_50", "resid_balanced", "resid_bio_no_lit"]:
                summary_rows.append({
                    "disease": disease, "positive": pos, "score": score,
                    "n_pos": met["n_pos"], "auroc": met[score]["auroc"],
                    "ap": met[score]["ap"], "recall@10": met[score]["recall@10"],
                })
    summary = {
        "diseases": all_out,
        "cross_disease_pattern": {
            "balanced_vs_knowledge_r": {d: all_out[d]["knowledge_volume_correlation"]["balanced_score_50"]["spearman_r"] for d in DISEASES},
            "tractability_vs_knowledge_r": {d: all_out[d]["knowledge_volume_correlation"]["tractability_score"]["spearman_r"] for d in DISEASES},
            "note": "If balanced/tractability correlate strongly with knowledge volume in all three diseases, attention bias is cross-disease rather than T2D-specific.",
        },
    }
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT, "cross_disease_debias_metrics.csv"), index=False)
    with open(os.path.join(OUT, "cross_disease_debias_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary["cross_disease_pattern"], indent=2))
    for d in DISEASES:
        print("\n", d, all_out[d]["positives"])
        for pos in all_out[d]["metrics"]:
            print(" ", pos, {k: round(v["auroc"], 3) for k, v in all_out[d]["metrics"][pos].items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()