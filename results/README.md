# Results Directory

`run_all.py` writes reproducibility logs, manifests, and regenerated CSV tables
to this directory.

Expected generated files include:

- `artifact_manifest.json`
- `behavioral_reproduction.log`
- `model_evaluation.log`
- `sq1_overall_ctr.csv`
- `sq1_overall_ztest.csv`
- `sq1_position_tests.csv`
- `sq1_layout_ctr.csv`
- `sq2_pbm_parameters.csv`

Typical commands:

```bash
python run_all.py --mode check
python run_all.py --mode evaluate
python run_all.py --mode all
```

The workflow never calls `src/text_embeddings.py`.
