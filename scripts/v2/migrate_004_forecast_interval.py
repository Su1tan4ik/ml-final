"""Migration 004 (2026-12-02): 90% prediction interval columns in `forecast` (new DBs get them from
db/schema.sql). Adding nullable columns without a default is instant in PostgreSQL.

    docker compose exec collector python migrate_004_forecast_interval.py
"""
from db import connect

with connect() as conn:
    conn.execute("ALTER TABLE forecast ADD COLUMN IF NOT EXISTS score_lo real, ADD COLUMN IF NOT EXISTS score_hi real")
    print("forecast.score_lo / score_hi: ok")
