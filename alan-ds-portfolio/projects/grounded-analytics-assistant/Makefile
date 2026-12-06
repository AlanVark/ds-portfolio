.PHONY: install test lint security data demo run gates docker api

install:
	pip install -e ".[dev]"
test:
	pytest --cov=grounded_assistant --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
data:
	grounded-assistant generate-data --out data/synthetic
demo:
	grounded-assistant demo --out artifacts/runs
run:
	grounded-assistant run --data data/synthetic --out artifacts/runs
gates:
	grounded-assistant gates --run artifacts/runs/$$(cat artifacts/runs/LATEST)
docker:
	docker build -t grounded-assistant . && docker run --rm grounded-assistant
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
