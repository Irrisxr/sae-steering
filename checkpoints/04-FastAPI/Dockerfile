FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/huggingface

WORKDIR /app/checkpoints/04-FastAPI
COPY checkpoints/04-FastAPI/requirements.txt checkpoints/04-FastAPI/requirements-inference.txt ./
ARG INSTALL_INFERENCE=0
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_INFERENCE" = 1 ]; then \
        python -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 \
        && python -m pip install --no-cache-dir -r requirements-inference.txt; \
    fi

RUN mkdir -p /data && chown 10001:10001 /data
COPY checkpoints/04-FastAPI/*.py checkpoints/04-FastAPI/alembic.ini ./
COPY checkpoints/04-FastAPI/migrations/ ./migrations/
COPY checkpoints/03-steering/data/splits.csv ../03-steering/data/
COPY checkpoints/03-steering/results/05_confirm_dev_tones/steering_confirm_selection.json ../03-steering/results/05_confirm_dev_tones/
COPY checkpoints/03-steering/results/06_compare_test_tones/test_answers.csv checkpoints/03-steering/results/06_compare_test_tones/steering_test_manifest.json ../03-steering/results/06_compare_test_tones/
COPY checkpoints/03-steering/update/results/run_01/config.json checkpoints/03-steering/update/results/run_01/versions.json checkpoints/03-steering/update/results/run_01/test_answers.csv checkpoints/03-steering/update/results/run_01/test_votes.csv ../03-steering/update/results/run_01/

USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec python -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1"]
