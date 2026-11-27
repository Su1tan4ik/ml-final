"""Migration 003 (2026-11-26): tables for the 3-week forecast, forecast evaluation, manual 2GIS
checks and road closures (db/schema_003.sql, idempotent). Also used by the tests on a fresh DB.

    docker compose exec collector python migrate_003_long.py
"""
from common import ROOT
from db import connect

SQL = ROOT / "db" / "schema_003.sql"      # copied into the image by deploy/v2.Dockerfile

with connect() as conn:
    conn.execute(SQL.read_text())
    print("schema 003: ok")
