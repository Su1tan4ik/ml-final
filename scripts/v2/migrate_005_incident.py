"""Migration 005 (2026-12-02): table `incident` for unusual jams (incidents.py); new DBs get it from
db/schema.sql.

    docker compose exec collector python migrate_005_incident.py
"""
from db import connect

DDL = """
CREATE TABLE IF NOT EXISTS incident (
    id        serial PRIMARY KEY,
    ts        timestamptz NOT NULL,           -- snapshot where it was seen
    edge_ids  integer[] NOT NULL,
    length_m  real,
    street    text,
    lat       double precision,
    lon       double precision,
    obs       real,                           -- mean observed score of the episode
    forecast  real,                           -- mean forecast made 30 min before
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ts, edge_ids)
);
CREATE INDEX IF NOT EXISTS incident_ts ON incident (ts);
"""

if __name__ == "__main__":
    with connect() as conn:
        conn.execute(DDL)
        print("incident: ok")
