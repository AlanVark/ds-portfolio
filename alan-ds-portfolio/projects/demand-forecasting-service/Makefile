.PHONY: install test lint security snapshot demo run api docker

install:
	pip install -e ".[dev]"
test:
	pytest --cov=demand_forecast --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
snapshot:
	demand-forecast snapshot --out data/snapshots/synthetic
demo:
	demand-forecast demo --out artifacts/runs
run:
	demand-forecast run --data data/raw/m5 --out artifacts/runs
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
docker:
	docker build -t demand-forecast . && docker run --rm demand-forecast
