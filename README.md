# Decomposing knowledge-volume coupling in GPCR target prioritization

Minimal code and data package for:

**Decomposing knowledge-volume coupling in GPCR target prioritization: a cross-disease sensitivity analysis and a cautionary P2RY1 case**

Public repository: https://github.com/wipm-edasp/gpcr-knowledge-volume-bias

This repository contains the analysis and figure scripts plus derived data needed to reproduce the main results. Manuscript-building scripts, cached figure assets, the web database application and rendered figure files are intentionally omitted; they remain in the submission package or project archive.

## Contents

```text
.
├── README.md
├── requirements.txt
├── code/
│   ├── revised_decomposition_analysis.py
│   ├── cross_disease_debias_benchmark.py
│   ├── t2d_debias_benchmark.py
│   ├── public_islet_check.py
│   ├── public_islet_shortlist.py
│   ├── make_jcim_figs.py
│   ├── make_input_overlap_fig.py
│   ├── make_chemspace_fig.py
│   ├── make_struct_mol_figs.py
│   ├── render_p2ry1_structures.py
│   └── make_graphical_abstract.py
└── data/
    ├── README.md
    ├── data_dictionary.md
    ├── revised_decomposition_summary.json
    ├── cross_disease_debias_summary.json
    ├── cross_disease_debias_metrics.csv
    ├── cross_disease_debias_ranking_IPF.csv
    ├── cross_disease_debias_ranking_Asthma.csv
    ├── cross_disease_debias_ranking_T2D.csv
    ├── t2d_debias_summary.json
    ├── t2d_debias_ranking.csv
    ├── p2ry1_public_islet_summary.json
    ├── public_islet_shortlist_summary.csv
    └── inputs/
        ├── benchmark_targets_EFO_0000768.csv
        ├── benchmark_targets_MONDO_0004979.csv
        ├── benchmark_targets_MONDO_0005148.csv
        ├── chembl_mechanisms_gpcr.csv
        └── external_target_evidence.csv
```

## What each script does

- `code/revised_decomposition_analysis.py`: score decomposition, tractability reconstruction, sensitivity indexes, cross-fitted residualization and independent ChEMBL-label analyses.
- `code/cross_disease_debias_benchmark.py`: cross-disease benchmark across IPF, asthma and T2D.
- `code/t2d_debias_benchmark.py`: T2D-specific benchmark, rank changes and P2RY1 rank summaries.
- `code/public_islet_check.py`: donor-level P2RY1 analysis in GSE81608, GSE86469 and GSE83139.
- `code/public_islet_shortlist.py`: exploratory eight-gene shortlist analysis.
- `code/make_jcim_figs.py`, `make_input_overlap_fig.py`, `make_chemspace_fig.py`, `make_struct_mol_figs.py`, `render_p2ry1_structures.py` and `make_graphical_abstract.py`: final figure-generation scripts. Some require external/cached structural or chemical assets (for example PDB structures, ligand records or a PyMOL environment) that are not redistributed here.

## Data

- `data/inputs/` contains the target-level input tables required for the decomposition and benchmark analyses:
  - IPF: `EFO_0000768` (83 targets)
  - asthma: `MONDO_0004979` (177 targets)
  - T2D: `MONDO_0005148` (221 targets)
  - ChEMBL mechanism records and external target evidence.
- Summary result files are in `data/`; see `data/README.md` and `data/data_dictionary.md`.
- Public human islet scRNA-seq matrices (GSE81608, GSE86469, GSE83139) are not redistributed here; download them from NCBI GEO under the accessions listed in the manuscript and Supplementary Information.

## Reproducing

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The decomposition and benchmark scripts resolve paths relative to the repository root and read from `data/inputs/`; their outputs are written back to `data/`. The two public-islet scripts expect the downloaded GEO matrices in `data/public_islet_raw/` by default; set the environment variable `ISLET_DATA_DIR` to use another directory. Raw GEO matrices are not redistributed here.

## Scope note

GPCR-LigandKB v1.1.0 is an in-house database whose companion manuscript is in preparation. The full SQLite snapshot is not included. The frozen target-level tables required for the analyses in this paper are provided in `data/inputs/` or are available from the corresponding author; public deposition is in progress.
