.PHONY: install test lint security plan select demo analyze simulate docker api

DATA ?= data/raw/hillstrom.csv

install:
	pip install -e ".[dev]"
test:
	pytest --cov=exptoolkit --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
plan:
	exptoolkit plan --out reports/preregistration.md
select:
	exptoolkit select
data:
	python scripts/download_data.py
analyze:
	exptoolkit analyze --data $(DATA) --out artifacts/runs
demo:
	exptoolkit demo --out artifacts/runs
simulate:
	exptoolkit simulate --out artifacts/validation
docker:
	docker build -t exptoolkit . && docker run --rm exptoolkit
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
