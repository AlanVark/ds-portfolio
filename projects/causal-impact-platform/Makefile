.PHONY: install test lint security demo sample montecarlo hillstrom data docker api

install:
	pip install -e ".[dev]"
test:
	pytest --cov=causal_impact --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
data:
	python scripts/download_data.py hillstrom
demo:
	causal-impact demo --out artifacts/runs
sample: data
	causal-impact demo --dirty 6 --hillstrom data/raw/hillstrom.csv --out artifacts/sample_run
montecarlo:
	causal-impact montecarlo --reps 200
hillstrom: data
	causal-impact hillstrom --data data/raw/hillstrom.csv --out artifacts/hillstrom
docker:
	docker build -t causal-impact . && docker run --rm causal-impact
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
