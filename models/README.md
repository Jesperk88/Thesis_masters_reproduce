# Model Artifacts

New training runs write checkpoints and logistic-regression models here.

For backwards compatibility, the evaluator also accepts the legacy root-level
files already present in the repository:

- `standard_pal_best.pth`
- `dqa_pal_best.pth`
- `lr_standard.pkl`
- `lr_dqa.pkl`

To retrain with precomputed embeddings:

```bash
make train-baselines
make train-pal
```

These commands do not generate embeddings.
