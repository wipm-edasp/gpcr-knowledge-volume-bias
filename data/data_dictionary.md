# Data dictionary — GPCR knowledge-volume bias package

This file documents every data file shipped in `data/` so a reviewer can locate the source of every number in the manuscript and Supplementary Information.

## Result files (in `data/`)

| File | Contents | Backs |
|---|---|---|
| `revised_decomposition_summary.json` | Decomposition audit, Spearman correlations (K_original / K_no_tractability_inputs / K_pdb_otlit × six scores), R², component correlations, weight perturbation, cross-fitted and in-sample residualized AUROCs, per-repeat cross-fitting stability, ChEMBL labels (all-target and mapped-only). | Table 2; §3.2–3.4; Table 3 residualized rows; Tables S2, S4 |
| `cross_disease_debias_summary.json` | Original cross-disease benchmark summary (quadrant occupancy, per-disease rank summaries). | §3.1 (54–61% low-evidence quadrant) |
| `cross_disease_debias_metrics.csv` | In-sample benchmark metrics: columns `disease, positive, score, n_pos, auroc, ap, recall@10`. `resid_balanced` and `resid_bio_no_lit` rows are the full-sample OLS residualized AUROCs. | Table S3; Table 3 in-sample residualized rows; §3.3 |
| `cross_disease_debias_ranking_IPF.csv` / `_Asthma.csv` / `_T2D.csv` | Per-target rankings and scores used for rank-change and top-k retention figures. | §3.3; Figure 6 |
| `t2d_debias_ranking.csv` | T2D target table with all scores, knowledge-volume components and residualized scores. | §3.3, §3.5; Table S7 |
| `t2d_debias_summary.json` | T2D de-biasing summary. | §3.3 |
| `public_islet_shortlist_summary.csv` | Eight-gene shortlist donor-level results: columns `dataset, gene, n_nd_donors, n_t2d_donors, nd_donor_mean_beta, t2d_donor_mean_beta, log2FC_t2d_vs_nd_plus1, mannwhitney_p, beta_detection_nd, beta_detection_t2d, alpha_mean, all_beta_mean`. | Table S6; §3.6 |
| `p2ry1_public_islet_summary.json` | P2RY1 donor-level reanalysis across the three public islet datasets (`gene`, `datasets`, `caveats`). | Table S5, Table 4; §3.5 |

## Script inputs (in `data/inputs/`)

These are the inputs required by `code/revised_decomposition_analysis.py` and the benchmark scripts.

| File | Columns used |
|---|---|
| `benchmark_targets_EFO_0000768.csv` (IPF) | `ot_symbol`, `uniprot`, `disease_score`, `balanced_score_50`, `bio_score`, `genetic_score`, `tractability_score`, `tractability_pct`, `disease_pct`, `bio_no_lit`, `dt_genetic_association`, `dt_somatic_mutation`, `dt_animal_model`, `dt_rna_expression`, `dt_affected_pathway`, `dt_literature`, `is_approved`, `is_late`, `is_clinical`, `n_ligands`, `n_potent_ligands`, `n_activity_rows`, `lit_n`, `lit_grounded`, `lit_new_pair` |
| `benchmark_targets_MONDO_0004979.csv` (asthma) | same as above |
| `benchmark_targets_MONDO_0005148.csv` (T2D) | same as above |
| `external_target_evidence.csv` | `display_symbol`, `n_pdb` (GPCRdb experimental structures per target) |
| `chembl_mechanisms_gpcr.csv` | `uniprot`, `max_phase` (maximum ChEMBL mechanism phase per target; used for the clinical-maturity label) |

## Key definitions

- `K_original = log1p(n_ligands) + log1p(n_potent_ligands) + log1p(lit_n) + log1p(n_pdb)`
- `K_no_tractability_inputs = z(log1p(n_pdb)) + z(dt_literature) + z(log1p(n_activity_rows))`
- `K_pdb_otlit = z(log1p(n_pdb)) + z(dt_literature)`
- `tractability = 0.35·pct(lit_grounded) + 0.30·pct(n_potent_ligands) + 0.20·pct(n_ligands) + 0.15·pct(lit_new_pair)`
- `balanced_score_50 = 0.5·pct(disease_score) + 0.5·pct(tractability_score)`
- ChEMBL clinical-maturity label: `max_phase ≥ 4` (approved), `≥ 3` (late), `≥ 1` (any mechanism), any indication.

## Notes

- `lit_n` (total literature records per target) differs from `lit_grounded` (verified or verified-no-parameter literature records): across the database these are 16,044 and 13,237 records, respectively. `lit_n` enters `K_original`; `lit_grounded` enters tractability.
- In-sample residualized AUROCs (full-sample OLS) agree closely with cross-fitted out-of-fold AUROCs (within 0.007) because a 4-parameter OLS on n = 83–221 has negligible in-sample optimism; both are reported in `revised_decomposition_summary.json`.
- Raw GPCR-LigandKB v1.1.0 database and derived benchmark tables are available from the corresponding author; the full 467 MB SQLite database is not redistributed in this package.
