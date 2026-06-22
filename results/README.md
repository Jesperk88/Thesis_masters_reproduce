# Results Directory

`run_all.py` writes reproducibility logs, manifests, and regenerated CSV tables
to this directory.

Typical commands:

```bash
python run_all.py --mode check
python run_all.py --mode evaluate
python run_all.py --mode all
```

The workflow never calls `src/text_embeddings.py`.
