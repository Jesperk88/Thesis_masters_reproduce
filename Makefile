.PHONY: check reproduce behavioral evaluate build-data train-baselines train-pal

check:
	python run_all.py --mode check

reproduce:
	python run_all.py --mode all

behavioral:
	python run_all.py --mode behavioral

evaluate:
	python run_all.py --mode evaluate

build-data:
	python src/build_processed_data.py

train-baselines:
	PYTHONPATH=src python src/baseline_semantic.py

train-pal:
	PYTHONPATH=src python src/train_standard.py
	PYTHONPATH=src python src/train_dqa.py
