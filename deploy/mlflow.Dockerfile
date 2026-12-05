# MLflow tracking server for the experiment log (docker-compose service "mlflow", profile server).
# Built locally on the same base as the app image: pulling ghcr.io/mlflow/mlflow is very slow there.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN pip install "mlflow==2.22.0"
