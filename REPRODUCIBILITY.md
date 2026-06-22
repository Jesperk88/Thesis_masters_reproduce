# Reproducibility Guide

## Scope

This repository supports two reproduction levels:

1. Behavioral SQ1/SQ2 outputs from raw Qilin data: descriptive statistics,
   two-proportion z-tests, position tests, PBM examination curves, and thesis
   Figures 2-4.
2. Model-result reproduction from processed parquet files, precomputed
   embeddings, and model checkpoints: logistic-regression and PAL metrics,
   thesis Figure 5, and Appendix Table 7 learned examination probabilities.

Embedding generation is deliberately disabled in the default workflow.

## Environment

Create the environment:

```bash
conda env create -f environment.yml
conda activate thesis-repro
```

or with `pyenv`/`venv`:

```bash
pyenv install 3.10.14
pyenv local 3.10.14
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Required Artifacts

The following files must exist for model evaluation:

```text
data/train_merged_text.parquet
data/test_merged_text.parquet
data/dqa_merged_text.parquet
data/embeddings_map.pkl
standard_pal_best.pth or models/standard_pal_best.pth
dqa_pal_best.pth or models/dqa_pal_best.pth
lr_standard.pkl or models/lr_standard.pkl
lr_dqa.pkl or models/lr_dqa.pkl
```

The parquet files can be rebuilt from HuggingFace:

```bash
python src/build_processed_data.py
```

The recommended examiner path is to supply all four files as an external
artifact bundle and verify them with `data/manifest.sha256`. The parquet files
can be rebuilt, but `data/embeddings_map.pkl` should be supplied as a
precomputed artifact. Do not run `src/text_embeddings.py` for examination
reproduction.

## Commands

Check that required artifacts are present:

```bash
python run_all.py --mode check
```

Reproduce behavioral statistics and thesis Figures 2-4 from Qilin:

```bash
python run_all.py --mode behavioral
```

Reproduce model metrics, thesis Figure 5, and Appendix Table 7 from existing artifacts:

```bash
python run_all.py --mode evaluate
```

Run the full no-embedding workflow:

```bash
python run_all.py
```

Equivalent Make targets:

```bash
make check
make reproduce
```

## Determinism

The scripts now centralize seeds through `src/reproducibility.py`.
Python, NumPy, PyTorch CPU, CUDA, and MPS seeds are set where applicable.
PyTorch deterministic algorithms are enabled with warnings. Remaining
nondeterminism may come from Apple MPS kernels, BLAS/OpenMP scheduling,
HuggingFace dataset revisions, and any retraining done on different hardware.

## Expected Reported Values

The submitted thesis PDF used for verification was successfully extracted with
`pdftotext`.

The final thesis reports:

- Standard baseline impressions: `1,029,300`
- DQA-present impressions: `27,656`
- Standard baseline CTR: `21.0229%`
- DQA-present CTR: `20.7261%`
- Overall z-statistic: `1.1958`
- Overall p-value: `0.2318`
- Position tests significant at positions 1, 2, 3, 4, 5, and 10.
- Table 2 semantic LR/PAL performance:
  - Logistic Regression, Standard: ROC-AUC `0.5963`, LogLoss `0.5186`
  - Dual-Tower PAL, Standard: ROC-AUC `0.6626`, LogLoss `0.4875`
  - Logistic Regression, DQA-present: ROC-AUC `0.6085`, LogLoss `0.4925`
  - DQA-Aware PAL, DQA-present: ROC-AUC `0.6458`, LogLoss `0.4808`
- Table 7 learned examination probabilities match
  `Table_7_learned_examination_probabilities.csv` to four decimals.

The current evaluator produces the final semantic LR/PAL table from the
root/model artifacts and writes the exact run log to
`results/model_evaluation.log`.

Exploratory notebooks and archived XPA/PAL experiments were excluded from the
clean GitHub repository. They are development provenance rather than the
canonical reproduction path for the submitted results.
