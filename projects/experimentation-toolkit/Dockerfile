FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RUNS_DIR=/app/artifacts/runs
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

COPY configs ./configs
COPY app ./app
RUN useradd --create-home runner && mkdir -p artifacts/runs artifacts/validation reports data/raw \
    && chown -R runner artifacts reports data
USER runner

ENTRYPOINT ["exptoolkit"]
CMD ["demo", "--out", "artifacts/runs"]
