.PHONY: install test lint security data run demo score docker api

install:
	pip install -e ".[dev]"
test:
	pytest --cov=churn_engine --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
data:
	python scripts/download_data.py
run:
	churn-engine run --data data/raw/online_retail_II.csv.gz --hillstrom data/raw/hillstrom.csv --out artifacts/runs
demo:
	churn-engine demo --out artifacts/runs
score:
	churn-engine score --data data/raw/online_retail_II.csv.gz --run-dir artifacts/runs/$$(cat artifacts/runs/LATEST) --out artifacts/scored.csv
docker:
	docker build -t churn-engine . && docker run --rm churn-engine
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
