# V2 image: API (uvicorn) and collector (scrape -> forecast -> daily retrain).
# Code only; data/ and models_v2/ are bind-mounted (see docker-compose.yml, profile "server").
# The base is pinned: when the tag moved on Docker Hub (December 2026), the cached libraries were lost, and a rebuild for a
# code change went to download them all again, 21 of them in newer versions (requirements-v2.txt has only lower bounds).
# New libraries are a step of their own: docs/DEPLOY_V2.md, part 4.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 IN_DOCKER=1 PYTHON=python TZ=UTC
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-v2.txt .
RUN pip install -r requirements-v2.txt
COPY scraper/config.py scraper/
COPY db/schema_003.sql db/
COPY scripts/v2/ scripts/v2/
COPY scripts/rail/ scripts/rail/
RUN useradd -m app && mkdir -p data models_v2 && chown -R app /app
USER app
WORKDIR /app/scripts/v2
EXPOSE 8002
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8002"]
