FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RUNS_DIR=/app/artifacts/runs
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

COPY configs ./configs
COPY data/labels ./data/labels
COPY app ./app
RUN useradd --create-home runner && mkdir -p artifacts/runs && chown -R runner artifacts
USER runner

# Default: reproduce the evaluation run. For the read-only service:
#   docker run -p 8000:8000 --entrypoint uvicorn grounded-assistant app.api:app --host 0.0.0.0 --port 8000
ENTRYPOINT ["grounded-assistant"]
CMD ["demo", "--out", "artifacts/runs"]
