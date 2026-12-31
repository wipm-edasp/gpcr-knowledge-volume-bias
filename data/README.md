# Derived data files

| File | Description |
|---|---|
| `cross_disease_debias_summary.json` | Summary of knowledge-volume correlations and clinical-target recovery across IPF, asthma and T2D. |
| `cross_disease_debias_metrics.csv` | Long-form AUROC/AP/recall@k/precision@10 metrics for each disease, score and positive definition. |
| `cross_disease_debias_ranking_IPF.csv` | Target-level scores, knowledge-volume components and ranks for IPF. |
| `cross_disease_debias_ranking_Asthma.csv` | Target-level scores, knowledge-volume components and ranks for asthma. |
| `cross_disease_debias_ranking_T2D.csv` | Target-level scores, knowledge-volume components and ranks for T2D. |
| `t2d_debias_summary.json` | T2D-specific summary, including P2RY1 ranks across scoring schemes. |
| `t2d_debias_ranking.csv` | T2D target ranking table including residualized scores. |
| `public_islet_shortlist_summary.csv` | Eight-gene shortlist across GSE81608, GSE86469 and GSE83139. |
| `p2ry1_public_islet_summary.json` | Donor-level P2RY1 expression and test details for the three islet datasets. |

Clinical status flags (`is_approved`, `is_late`, `is_clinical`) are used as retrospective labels. `disease_score` and `balanced_score_50` include clinical evidence and are reported as reference scores; the manuscript explicitly notes the resulting circularity for clinical-target AUROC.