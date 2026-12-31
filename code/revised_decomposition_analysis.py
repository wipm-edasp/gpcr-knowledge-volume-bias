#!/usr/bin/env python3
"""Revision analysis for the GPCR knowledge-volume manuscript.

This script replaces the in-sample interpretation of the original benchmark with:
  1) an explicit decomposition audit showing that the original K shares three of
     four inputs with the tractability score;
  2) sensitivity indexes built from components not used in tractability;
  3) repeated cross-fitted residualization (non-mechanical, out-of-fold);
  4) a secondary clinical label from ChEMBL mechanism max_phase, independent of
     the Open Targets clinical flag but target-level rather than disease-specific;
  5) bootstrap confidence intervals for the headline correlations and AUROCs.

Rules:
  - original K = log1p(n_ligands) + log1p(n_potent_ligands) + log1p(lit_n) + log1p(n_pdb)
  - non-overlapping K = z(log1p(n_pdb)) + z(dt_literature) + z(log1p(n_activity_rows))
  - external-only K = z(log1p(n_pdb)) + z(dt_literature)
  - ChEMBL label: max_phase >= 4 (approved), >= 3 (late), >= 1 (any mechanism)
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
SCORES = [
    "disease_score",
    "balanced_score_50",
    "bio_score",
    "genetic_score",
    "tractability_score",
    "bio_no_lit",
]
BIO_COLS = [
    "dt_genetic_association",
    "dt_somatic_mutation",
    "dt_animal_model",
    "dt_rna_expression",
    "dt_affected_pathway",
]
SEED = 20261228


def auroc(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ols_r2(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else None


def zscore(x):
    x = pd.to_numeric(x, errors="coerce").fillna(0).astype(float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def oof_residual(X, y, k=5, seeds=(42, 43, 44, 45, 46, 47, 48, 49, 50, 51)):
    """Repeated K-fold out-of-fold residuals, averaged over repeats."""
    preds = np.zeros(len(y), dtype=float)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        folds = np.array_split(idx, k)
        oof = np.zeros(len(y), dtype=float)
        for i in range(k):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(k) if j != i])
            Xt = np.column_stack([np.ones(len(tr)), X[tr]])
            beta, *_ = np.linalg.lstsq(Xt, y[tr], rcond=None)
            Xe = np.column_stack([np.ones(len(te)), X[te]])
            oof[te] = y[te] - Xe @ beta
        preds += oof / len(seeds)
    return preds


def oof_residual_repeats(X, y, k=5, seeds=(42, 43, 44, 45, 46, 47, 48, 49, 50, 51)):
    """Repeated K-fold out-of-fold residuals, one vector per repeat (not averaged)."""
    repeat_resids = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        folds = np.array_split(idx, k)
        oof = np.zeros(len(y), dtype=float)
        for i in range(k):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(k) if j != i])
            Xt = np.column_stack([np.ones(len(tr)), X[tr]])
            beta, *_ = np.linalg.lstsq(Xt, y[tr], rcond=None)
            Xe = np.column_stack([np.ones(len(te)), X[te]])
            oof[te] = y[te] - Xe @ beta
        repeat_resids.append(oof)
    return repeat_resids


def in_sample_residual(X, y):
    """Ordinary-least-squares residuals fitted on the full sample."""
    Xb = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return y - Xb @ beta


def per_repeat_auroc(y, repeat_resids):
    vals = [auroc(y, r) for r in repeat_resids]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {
        "mean": round(float(np.mean(vals)), 4),
        "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "n_repeats": int(len(vals)),
    }


def bootstrap_spearman(x, y, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue
        r, _ = spearmanr(x[idx], y[idx])
        vals.append(r)
    return {
        "r": round(float(spearmanr(x, y)[0]), 4),
        "p": float(spearmanr(x, y)[1]),
        "ci_low": round(float(np.percentile(vals, 2.5)), 4),
        "ci_high": round(float(np.percentile(vals, 97.5)), 4),
    }


def bootstrap_auroc(y, score, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    point = auroc(y, score)
    vals = []
    for _ in range(n_boot):
        ip = rng.choice(pos, len(pos), replace=True)
        ineg = rng.choice(neg, len(neg), replace=True)
        idx = np.concatenate([ip, ineg])
        vals.append(auroc(y[idx], score[idx]))
    return {
        "auroc": round(float(point), 4),
        "ci_low": round(float(np.percentile(vals, 2.5)), 4),
        "ci_high": round(float(np.percentile(vals, 97.5)), 4),
    }


def main():
    ev = pd.read_csv(os.path.join(INPUT, "external_target_evidence.csv"))
    ev = ev.drop_duplicates("display_symbol", keep="first")
    chem = pd.read_csv(os.path.join(INPUT, "chembl_mechanisms_gpcr.csv"))
    chem["max_phase"] = pd.to_numeric(chem["max_phase"], errors="coerce")
    chmax = chem.groupby("uniprot")["max_phase"].max().rename("chembl_max_phase")
    ch_n = chem.groupby("uniprot")["max_phase"].count().rename("chembl_n_mechanisms")

    summary = {"definitions": {
        "K_original": "log1p(n_ligands)+log1p(n_potent_ligands)+log1p(lit_n)+log1p(n_pdb)",
        "K_no_tractability_inputs": "z(log1p(n_pdb))+z(dt_literature)+z(log1p(n_activity_rows))",
        "K_pdb_otlit": "z(log1p(n_pdb))+z(dt_literature)",
        "tractability": "0.35*pct(lit_grounded)+0.30*pct(n_potent_ligands)+0.20*pct(n_ligands)+0.15*pct(lit_new_pair)",
        "labels": {
            "OT_any_clinical": "is_clinical from Open Targets target-ranking tables",
            "ChEMBL_approved": "target-level max phase >= 4 among ChEMBL GPCR mechanisms (any indication)",
            "ChEMBL_late": "target-level max phase >= 3 among ChEMBL GPCR mechanisms (any indication)",
            "ChEMBL_any": "target-level max phase >= 1 among ChEMBL GPCR mechanisms (any indication)",
        },
        "note": "K_no_tractability_inputs and K_pdb_otlit are sensitivity indexes outside the tractability formula; they are not independent of research attention. External here means outside the tractability formula, not independent of attention.",
    }, "diseases": {}}

    for disease, efo in DISEASES.items():
        df = pd.read_csv(os.path.join(INPUT, f"benchmark_targets_{efo}.csv"))
        df = df.merge(ev[["display_symbol", "n_pdb"]], left_on="ot_symbol",
                      right_on="display_symbol", how="left")
        df = df.drop_duplicates("ot_symbol").reset_index(drop=True)
        df["n_pdb"] = pd.to_numeric(df["n_pdb"], errors="coerce").fillna(0)
        df = df.merge(chmax, on="uniprot", how="left").merge(ch_n, on="uniprot", how="left")
        df["chembl_n_mechanisms"] = df["chembl_n_mechanisms"].fillna(0).astype(int)
        df["chembl_max_phase"] = pd.to_numeric(df["chembl_max_phase"], errors="coerce")
        df["bio_no_lit"] = df[BIO_COLS].max(axis=1)

        K = (np.log1p(df["n_ligands"]) + np.log1p(df["n_potent_ligands"])
             + np.log1p(df["lit_n"]) + np.log1p(df["n_pdb"]))
        z_pdb = zscore(np.log1p(df["n_pdb"]))
        z_otlit = zscore(df["dt_literature"])
        z_act = zscore(np.log1p(df["n_activity_rows"]))
        K_no_tr = z_pdb + z_otlit + z_act
        K_pdb_otlit = z_pdb + z_otlit

        X_orig = np.column_stack([
            np.log1p(df["n_ligands"].astype(float)),
            np.log1p(df["n_potent_ligands"].astype(float)),
            np.log1p(df["lit_n"].astype(float)),
            np.log1p(df["n_pdb"].astype(float)),
        ])

        corrs = {}
        for kname, kvals in [("K_original", K), ("K_no_tractability_inputs", K_no_tr), ("K_pdb_otlit", K_pdb_otlit)]:
            corrs[kname] = {}
            for score in SCORES:
                corrs[kname][score] = bootstrap_spearman(
                    kvals.to_numpy(float), df[score].astype(float).to_numpy())

        r2 = {}
        for kname, kvals in [("K_original", K), ("K_no_tractability_inputs", K_no_tr), ("K_pdb_otlit", K_pdb_otlit)]:
            Xk = np.column_stack([pd.to_numeric(kvals, errors="coerce").fillna(0).to_numpy(float)])
            r2[kname] = {}
            for score in ["tractability_score", "balanced_score_50", "disease_score", "genetic_score"]:
                r2[kname][score] = round(float(ols_r2(Xk, df[score].astype(float).to_numpy())), 4)

        # Component-wise correlations for the sensitivity indexes.
        comp_corr = {}
        for cname, cvals in [("z_log1p_n_pdb", z_pdb), ("z_ot_literature", z_otlit),
                             ("z_log1p_n_activity_rows", z_act)]:
            comp_corr[cname] = {}
            for score in ["tractability_score", "balanced_score_50"]:
                comp_corr[cname][score] = bootstrap_spearman(
                    cvals.to_numpy(float), df[score].astype(float).to_numpy())

        # Weight perturbation for equal-weight sensitivity constructs.
        def weighted(vals, weights):
            return sum(w * v for w, v in zip(weights, vals))

        weight_sens = {}
        for kname, parts in [
            ("K_no_tractability_inputs", [z_pdb, z_otlit, z_act]),
            ("K_pdb_otlit", [z_pdb, z_otlit]),
        ]:
            base_w = [1.0] * len(parts)
            pert = []
            for i in range(len(parts)):
                w = list(base_w)
                w[i] = 2.0
                pert.append(w)
            out = {}
            for score in ["tractability_score", "balanced_score_50"]:
                yv = df[score].astype(float).to_numpy()
                base_r = float(spearmanr(weighted(parts, base_w), yv)[0])
                vals = [float(spearmanr(weighted(parts, w), yv)[0]) for w in pert]
                out[score] = {
                    "base_r": round(base_r, 4),
                    "perturbed_r": [round(v, 4) for v in vals],
                    "min_r": round(min([base_r] + vals), 4),
                    "max_r": round(max([base_r] + vals), 4),
                    "max_abs_change": round(max(abs(v - base_r) for v in vals), 4),
                }
            weight_sens[kname] = out

        # Cross-fitted residuals on the original four-term K.
        oof = {}
        for score in ["balanced_score_50", "bio_no_lit", "disease_score", "tractability_score"]:
            yv = df[score].astype(float).to_numpy()
            oof[score] = oof_residual(X_orig, yv)

        # In-sample residuals (full-sample OLS) and per-repeat out-of-fold residuals.
        insample = {
            "balanced_score_50": in_sample_residual(X_orig, df["balanced_score_50"].astype(float).to_numpy()),
            "bio_no_lit": in_sample_residual(X_orig, df["bio_no_lit"].astype(float).to_numpy()),
        }
        repeat_resids = {
            "balanced_score_50": oof_residual_repeats(X_orig, df["balanced_score_50"].astype(float).to_numpy()),
            "bio_no_lit": oof_residual_repeats(X_orig, df["bio_no_lit"].astype(float).to_numpy()),
        }

        labels = {
            "OT_any_clinical": (df["is_clinical"].astype(int).to_numpy(), "disease-specific Open Targets any-clinical flag"),
            "ChEMBL_approved": ((df["chembl_max_phase"].fillna(0) >= 4).astype(int).to_numpy(), "any-indication ChEMBL max phase >= 4"),
            "ChEMBL_late": ((df["chembl_max_phase"].fillna(0) >= 3).astype(int).to_numpy(), "any-indication ChEMBL max phase >= 3"),
            "ChEMBL_any": ((df["chembl_max_phase"].fillna(0) >= 1).astype(int).to_numpy(), "any-indication ChEMBL max phase >= 1"),
        }
        clf = {}
        for label, (y, desc) in labels.items():
            y = np.asarray(y, int)
            if y.sum() == 0:
                clf[label] = {"n_pos": 0, "note": "no positives"}
                continue
            out = {"n_pos": int(y.sum()), "description": desc}
            for score in ["disease_score", "balanced_score_50", "tractability_score", "bio_score", "bio_no_lit", "genetic_score"]:
                out[score] = bootstrap_auroc(y, df[score].astype(float).to_numpy())
            out["oof_balanced"] = bootstrap_auroc(y, oof["balanced_score_50"])
            out["oof_bio_no_lit"] = bootstrap_auroc(y, oof["bio_no_lit"])
            out["oof_disease"] = bootstrap_auroc(y, oof["disease_score"])
            out["in_sample_balanced"] = bootstrap_auroc(y, insample["balanced_score_50"])
            out["in_sample_bio_no_lit"] = bootstrap_auroc(y, insample["bio_no_lit"])
            clf[label] = out

        # Mapped-only ChEMBL sensitivity: restrict to targets with >=1 ChEMBL mechanism.
        mapped = df["chembl_max_phase"].notna().to_numpy()
        clf_mapped = {}
        if mapped.sum() > 0:
            dfm = df.loc[mapped].reset_index(drop=True)
            Xm = X_orig[mapped]
            oof_m = {
                "balanced_score_50": oof_residual(Xm, dfm["balanced_score_50"].astype(float).to_numpy()),
                "bio_no_lit": oof_residual(Xm, dfm["bio_no_lit"].astype(float).to_numpy()),
            }
            for label, thresh in [("ChEMBL_approved_mapped", 4), ("ChEMBL_late_mapped", 3)]:
                ym = (dfm["chembl_max_phase"] >= thresh).astype(int).to_numpy()
                if ym.sum() == 0 or ym.sum() == len(ym):
                    clf_mapped[label] = {"n_mapped": int(mapped.sum()), "n_pos": int(ym.sum()),
                                         "note": "no variation in mapped subset"}
                    continue
                outm = {"n_mapped": int(mapped.sum()), "n_pos": int(ym.sum()),
                        "description": f"mapped-only ChEMBL max phase >= {thresh} (any indication)"}
                for score in ["balanced_score_50", "tractability_score", "bio_no_lit"]:
                    outm[score] = bootstrap_auroc(ym, dfm[score].astype(float).to_numpy())
                outm["oof_balanced"] = bootstrap_auroc(ym, oof_m["balanced_score_50"])
                outm["oof_bio_no_lit"] = bootstrap_auroc(ym, oof_m["bio_no_lit"])
                clf_mapped[label] = outm

        # Across-repeat stability of the cross-fitted AUROCs (per-repeat residuals).
        repeat_stability = {}
        for label, (y, _desc) in labels.items():
            y = np.asarray(y, int)
            if y.sum() == 0 or y.sum() == len(y):
                repeat_stability[label] = {"note": "no variation in label"}
                continue
            repeat_stability[label] = {
                "balanced_score_50": per_repeat_auroc(y, repeat_resids["balanced_score_50"]),
                "bio_no_lit": per_repeat_auroc(y, repeat_resids["bio_no_lit"]),
            }

        # Exact algebraic decomposition diagnostics.
        # tractability uses percentile ranks of four KB counts; show how much of
        # tractability is reproduced by those four raw inputs and by K.
        X_tr_inputs = np.column_stack([
            np.log1p(df["lit_grounded"].astype(float)),
            np.log1p(df["n_potent_ligands"].astype(float)),
            np.log1p(df["n_ligands"].astype(float)),
            np.log1p(df["lit_new_pair"].astype(float)),
        ])
        decomp = {
            "r2_tractability_from_its_four_raw_inputs": round(float(ols_r2(X_tr_inputs, df["tractability_score"].astype(float).to_numpy())), 4),
            "r2_balanced_from_tractability_plus_disease": round(float(ols_r2(
                np.column_stack([df["tractability_pct"].astype(float), df["disease_pct"].astype(float)]),
                df["balanced_score_50"].astype(float).to_numpy())), 4),
            "note": "balanced_score_50 = 0.5*disease_pct + 0.5*tractability_pct by definition.",
        }

        summary["diseases"][disease] = {
            "n_targets": int(len(df)),
            "positives": {k: int(v) for k, v in {
                "is_approved": df["is_approved"].sum(),
                "is_late": df["is_late"].sum(),
                "is_clinical": df["is_clinical"].sum(),
                "chembl_mapped": df["chembl_max_phase"].notna().sum(),
                "chembl_approved": (df["chembl_max_phase"].fillna(0) >= 4).sum(),
                "chembl_late": (df["chembl_max_phase"].fillna(0) >= 3).sum(),
                "chembl_any": (df["chembl_max_phase"].fillna(0) >= 1).sum(),
            }.items()},
            "spearman": corrs,
            "r2": r2,
            "component_correlations": comp_corr,
            "weight_sensitivity": weight_sens,
            "decomposition": decomp,
            "clinical_labels": clf,
            "clinical_labels_mapped": clf_mapped,
            "cross_fit_repeat_stability": repeat_stability,
        }

    path = os.path.join(OUT, "revised_decomposition_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("wrote", path)
    for d, v in summary["diseases"].items():
        print("\n==", d, "n=", v["n_targets"])
        print("  K_original vs tractability:", v["spearman"]["K_original"]["tractability_score"])
        print("  K_no_tractability_inputs vs tractability:", v["spearman"]["K_no_tractability_inputs"]["tractability_score"])
        print("  K_pdb_otlit vs tractability:", v["spearman"]["K_pdb_otlit"]["tractability_score"])
        print("  component correlations:", {k: {s: round(x[s]["r"], 3) for s in x} for k, x in v["component_correlations"].items()})
        print("  weight sensitivity:", v["weight_sensitivity"])
        print("  r2 K_orig tract/bal:", v["r2"]["K_original"]["tractability_score"], v["r2"]["K_original"]["balanced_score_50"])
        print("  decomposition:", v["decomposition"])
        for lab in ["OT_any_clinical", "ChEMBL_approved", "ChEMBL_late"]:
            if lab in v["clinical_labels"] and "oof_balanced" in v["clinical_labels"][lab]:
                c = v["clinical_labels"][lab]
                print(f"  {lab}: npos={c['n_pos']} bal={c['balanced_score_50']['auroc']:.3f} "
                      f"oof_bal={c['oof_balanced']['auroc']:.3f} oof_bio={c['oof_bio_no_lit']['auroc']:.3f}")


if __name__ == "__main__":
    main()