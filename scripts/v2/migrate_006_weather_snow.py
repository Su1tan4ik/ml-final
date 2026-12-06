"""Migration 006 (2026-12-05): snowfall per slot in weather_obs (cm, Open-Meteo); new DBs get it from
db/schema.sql. Then refill the history: python weather.py --backfill --refresh

    docker compose exec collector python migrate_006_weather_snow.py
"""
from db import connect

with connect() as conn:
    conn.execute("ALTER TABLE weather_obs ADD COLUMN IF NOT EXISTS snow_1h real")
    print("weather_obs.snow_1h: ok")
