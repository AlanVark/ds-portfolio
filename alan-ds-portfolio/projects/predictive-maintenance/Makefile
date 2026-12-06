.PHONY: install data test lint security demo run validate api docker

install:
	pip install -e ".[dev]"
data:
	python scripts/download_data.py
test:
	pytest --cov=reliability --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
demo:
	reliability demo --out artifacts/runs
run:
	reliability run --data data/raw --out artifacts/runs
validate:
	reliability validate --data data/raw
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
docker:
	docker build -t predictive-maintenance . && docker run --rm predictive-maintenance
