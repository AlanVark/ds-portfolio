.PHONY: install test lint security demo run calibrate docker api

install:
	pip install -e ".[dev]"
test:
	pytest --cov=kpi_diagnostics --cov-report=term-missing
lint:
	ruff check .
security:
	bandit -q -r src app && pip-audit
demo:
	kpi-diagnostics demo --out artifacts/runs
run:
	kpi-diagnostics simulate --out data/synthetic && kpi-diagnostics run --data data/synthetic --out artifacts/runs
calibrate:
	kpi-diagnostics calibrate --seeds 5
docker:
	docker build -t kpi-diagnostics . && docker run --rm kpi-diagnostics
api:
	RUNS_DIR=artifacts/runs uvicorn app.api:app --reload
