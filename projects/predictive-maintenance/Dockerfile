FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RUNS_DIR=/app/artifacts/runs
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

COPY configs ./configs
COPY app ./app
COPY scripts ./scripts
RUN useradd --create-home runner && mkdir -p artifacts/runs data/raw && chown -R runner artifacts data
USER runner

# Default: synthetic end-to-end demo (no downloads). For real data mount data/raw and use `run`.
ENTRYPOINT ["reliability"]
CMD ["demo", "--out", "artifacts/runs"]
