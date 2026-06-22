# Results Directory

`run_all.py` writes reproducibility logs, manifests, and regenerated CSV tables
to this directory.

Expected generated files include:

- `artifact_manifest.json`
- `behavioral_reproduction.log`
- `model_evaluation.log`
- `table_1_empirical_ctr_examination_proxy.csv`
- `table_3_ctr_position_tests.csv`
- `table_4_normalised_ctr_examination_proxy.csv`
- `table_7_learned_examination_probabilities.csv`
- `table_7_learned_examination_probabilities.tex`
- `sq1_overall_ctr.csv`
- `sq1_overall_ztest.csv`
- `sq1_layout_ctr.csv`

The logs print the thesis table labels, including `Table 1`, `Table 2`,
`Appendix Table 3`, `Appendix Table 4`, and `Appendix Table 7`.

Typical commands:

```bash
python run_all.py --mode check
python run_all.py --mode evaluate
python run_all.py --mode all
```

The workflow never calls `src/text_embeddings.py`.
