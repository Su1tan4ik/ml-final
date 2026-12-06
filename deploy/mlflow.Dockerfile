# MLflow tracking server for the experiment log (docker-compose service "mlflow", profile server).
# Built locally on the same base as the app image: pulling ghcr.io/mlflow/mlflow is very slow there.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
# mlflow 2.22 imports FallbackAsyncAdaptedQueuePool, removed in SQLAlchemy 2.1
RUN pip install "mlflow==2.22.0" "sqlalchemy>=2.0,<2.1"
