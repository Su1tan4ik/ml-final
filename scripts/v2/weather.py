"""
Weather for the half-hour slots: Open-Meteo hourly data (no key) as the main source, the same for
history (backfill) and live scraping, so the model trains and forecasts on one definition of
"weather". OpenWeatherMap (OWM_API_KEY) is the fallback when Open-Meteo does not answer.

Slot values from hourly data (Open-Meteo: temperature etc. are instantaneous at the hour,
precipitation is the sum over the PRECEDING hour):
  * slot HH:00 — values at HH:00, precipitation of the hour ending at HH:00
  * slot HH:30 — mean of HH:00 and HH+1:00, precipitation of the hour ending at HH+1:00

    python weather.py --backfill            # fill weather_obs for all traffic slots without weather
    python weather.py --backfill --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from city import CENTRE

LAT, LON = CENTRE                  # city centre (city.py; Almaty by default)
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
OWM_URL = "https://api.openweathermap.org/data/2.5/weather"
HOURLY = ["temperature_2m", "precipitation", "snowfall", "relative_humidity_2m", "wind_speed_10m",
          "visibility", "weather_code"]
WMO = {0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
       51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
       66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
       80: "rain showers", 81: "rain showers", 82: "violent rain showers", 85: "snow showers", 86: "snow showers",
       95: "thunderstorm", 96: "thunderstorm, hail", 99: "thunderstorm, hail"}


def fetch_hourly(past_days: int, forecast_days: int = 1) -> dict[datetime, dict]:
    """Open-Meteo hourly values {UTC hour: {...}} (past_days <= 92)."""
    q = urllib.parse.urlencode({"latitude": LAT, "longitude": LON, "hourly": ",".join(HOURLY),
                                "wind_speed_unit": "ms", "timezone": "UTC",
                                "past_days": max(0, min(92, past_days)), "forecast_days": forecast_days})
    with urllib.request.urlopen(f"{OPEN_METEO}?{q}", timeout=20) as r:
        h = json.load(r)["hourly"]
    out = {}
    for i, t in enumerate(h["time"]):
        out[datetime.fromisoformat(t).replace(tzinfo=timezone.utc)] = {k: h[k][i] for k in HOURLY}
    return out


def _mean(a, b):
    return None if a is None or b is None else (a + b) / 2


def slot_weather(hourly: dict[datetime, dict], slot: datetime) -> dict | None:
    """weather_obs row for one half-hour slot from hourly data (see module docstring)."""
    if slot.minute == 0:
        cur, prec = hourly.get(slot), hourly.get(slot)
        if cur is None:
            return None
        vals = {k: cur[k] for k in HOURLY}
    else:
        a, b = hourly.get(slot - timedelta(minutes=30)), hourly.get(slot + timedelta(minutes=30))
        if a is None or b is None:
            return None
        vals = {k: _mean(a[k], b[k]) for k in HOURLY}
        vals["weather_code"] = b["weather_code"]
        prec = b
    return {"temp_c": vals["temperature_2m"], "humidity": vals["relative_humidity_2m"],
            "wind_ms": vals["wind_speed_10m"], "precip_1h": prec["precipitation"],
            "snow_1h": prec.get("snowfall"),        # cm of fresh snow in that hour (Open-Meteo)
            "visibility": vals["visibility"],
            "description": f"open-meteo: {WMO.get(vals['weather_code'], vals['weather_code'])}"
                           + (f", snow {prec['snowfall']} cm" if prec.get("snowfall") else "")}


def owm_now() -> dict | None:
    key = os.getenv("OWM_API_KEY")
    if not key:
        return None
    q = urllib.parse.urlencode({"q": "Almaty,KZ", "appid": key, "units": "metric"})
    with urllib.request.urlopen(f"{OWM_URL}?{q}", timeout=10) as r:
        d = json.load(r)
    precip = d.get("rain", {}).get("1h", 0) + d.get("snow", {}).get("1h", 0)
    return {"temp_c": d["main"].get("temp"), "humidity": d["main"].get("humidity"),
            "wind_ms": d.get("wind", {}).get("speed"), "precip_1h": precip, "visibility": d.get("visibility"),
            "snow_1h": d.get("snow", {}).get("1h", 0) / 10,   # OWM gives mm of snow, stored in cm
            "description": "owm: " + str((d.get("weather") or [{}])[0].get("description"))}


def weather_for_slot(slot: datetime) -> dict | None:
    """Live: Open-Meteo for this slot, OWM if Open-Meteo fails; None if both fail."""
    try:
        w = slot_weather(fetch_hourly(past_days=1), slot)
        if w is not None:
            return w
    except Exception as e:  # noqa: BLE001
        print("open-meteo failed:", e)
    try:
        return owm_now()
    except Exception as e:  # noqa: BLE001
        print("owm failed:", e)
        return None


def backfill(dry_run: bool = False, refresh: bool = False) -> int:
    from db import connect
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        # slots already holding Open-Meteo data are kept; empty slots and OWM rows (another source)
        # are (re)filled, so history and live use one definition of weather
        have = set() if refresh else {r[0] for r in conn.execute(
            "SELECT ts FROM weather_obs WHERE ts BETWEEN %s AND %s AND description LIKE 'open-meteo%%'", (lo, hi))}
    days = (datetime.now(timezone.utc) - lo).days + 2
    hourly = fetch_hourly(past_days=days)
    rows, t = [], lo
    while t <= hi:
        if t not in have:
            w = slot_weather(hourly, t)
            if w is not None:
                rows.append({"ts": t, **w})
        t += timedelta(minutes=30)
    print(f"slots {lo:%m-%d %H:%M}..{hi:%m-%d %H:%M} UTC: {len(have)} with Open-Meteo weather, {len(rows)} to fill"
          + (f"; precip > 0 in {sum(1 for r in rows if (r['precip_1h'] or 0) > 0)}" if rows else ""))
    if rows and not dry_run:
        with connect() as conn, conn.cursor() as cur:
            cur.executemany("""INSERT INTO weather_obs (ts, temp_c, humidity, wind_ms, precip_1h, snow_1h, visibility, description)
                               VALUES (%(ts)s, %(temp_c)s, %(humidity)s, %(wind_ms)s, %(precip_1h)s, %(snow_1h)s, %(visibility)s,
                                       %(description)s)
                               ON CONFLICT (ts) DO UPDATE SET temp_c = EXCLUDED.temp_c, humidity = EXCLUDED.humidity,
                                 wind_ms = EXCLUDED.wind_ms, precip_1h = EXCLUDED.precip_1h, snow_1h = EXCLUDED.snow_1h,
                                 visibility = EXCLUDED.visibility, description = EXCLUDED.description""", rows)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="rewrite every slot (e.g. after adding a column)")
    a = ap.parse_args()
    if a.backfill:
        backfill(a.dry_run, a.refresh)
    else:
        s = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        print(weather_for_slot(s - timedelta(minutes=s.minute % 30)))
