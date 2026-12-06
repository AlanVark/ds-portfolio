.PHONY: install test lint security data demo plan benchmark docker api

install:
	pip install -e ".[dev]"
test:
	pytest --cov=fleet_opt --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
data:
	python scripts/download_data.py
demo:
	fleet-opt demo --out artifacts/runs
plan:
	fleet-opt plan --vehicles configs/inputs/vehicle_types.csv --zones configs/inputs/zones.csv
benchmark:
	fleet-opt benchmark --data data/raw/solomon
docker:
	docker build -t fleet-opt . && docker run --rm fleet-opt
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
