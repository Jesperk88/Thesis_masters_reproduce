# Model Artifacts

This directory contains the checked-in final thesis model artifacts used by
`python run_all.py --mode evaluate`:

- `standard_pal_best.pth`
- `dqa_pal_best.pth`
- `lr_standard.pkl`
- `lr_dqa.pkl`

New training runs also write checkpoints and logistic-regression models here.

To retrain with precomputed embeddings:

```bash
make train-baselines
make train-pal
```

These commands do not generate embeddings.
