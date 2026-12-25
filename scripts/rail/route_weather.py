"""
Weather risk along a truck route for the days of a trip: Open-Meteo hourly forecast (up to 16 days ahead, free,
no key; data CC BY 4.0, "Weather data by Open-Meteo.com") at points every ~100 km of the route.

What counts as a risk on a day (our thresholds, checked against closures of 24-25.12.2026):
  high    метель: gusts >= 15 m/s with >= 5 cm of new snow, or gusts >= 18 m/s over snow cover (позёмок);
  medium  гололёд (freezing rain or drizzle, rain at 0 C or below), густой туман (visibility < 500 m for 12+ hours,
          first 4 days only: the Dostyk road was closed in such a forecast; night patches do not count),
          низовая метель (gusts >= 14 m/s for 3+ hours over >= 5 cm of snow cover),
          снегопад (>= 10 cm a day), шквал (gusts >= 25 m/s), сильный мороз (<= -30 C: diesel gels, winter grade).
The model grid is ~10 km: a local blizzard on a mountain pass (Кайнар – Кенен, closed 25.12.2026) is not in
it — for the next days the operator's closures and Kazhydromet warnings (road_status.py) see that.

    python route_weather.py 43.24 76.95 51.13 71.43 --days 5
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np

API = "https://api.open-meteo.com/v1/forecast"
SOURCE = "https://open-meteo.com/"
HORIZON_DAYS = 15                       # today + 15 = the 16-day forecast
STEP_KM = 100
MAX_POINTS = 18
UA = {"User-Agent": "Mozilla/5.0 (compatible; freight-planner/1.0)"}
ALMATY = timezone(timedelta(hours=5))
ICE_CODES = {56, 57, 66, 67}            # WMO: freezing drizzle / freezing rain
TTL_S = 3 * 3600
LEVEL_RU = {2: "высокий", 1: "средний", 0: ""}
_cache: dict = {}


def points(path: dict, step_km: float = STEP_KM) -> list[dict]:
    """Points of the route every step_km (at most MAX_POINTS), with km from the start and the nearest city."""
    from places import cities
    cum = path["cum_km"]
    total = float(cum[-1])
    n = min(MAX_POINTS, max(2, int(total // step_km) + 2))
    out = []
    cs = [c for c in cities() if c["population"] >= 5000]
    for k in np.linspace(0, total, n):
        i = int(np.searchsorted(cum, k))
        i = min(i, len(cum) - 1)
        la, lo = float(path["lat"][i]), float(path["lon"][i])
        near = min(cs, key=lambda c: _km(la, lo, c["lat"], c["lon"]), default=None)
        d = _km(la, lo, near["lat"], near["lon"]) if near else 1e9
        out.append({"lat": round(la, 3), "lon": round(lo, 3), "km": round(k),
                    "place": (f"у {near['name']}" if d < 15 else f"{near['name']} — {d:.0f} км") if near and d < 120 else f"{k:.0f}-й км"})
    return out


def _km(a, b, c, d) -> float:
    p, q = math.radians(a), math.radians(c)
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def fetch(pts: list[dict], first: date, last: date) -> list[dict]:
    """Daily forecast at the points for first..last (one request; cached 3 h)."""
    key = (tuple((p["lat"], p["lon"]) for p in pts), first, last)
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < TTL_S:
        return hit[1]
    q = {"latitude": ",".join(str(p["lat"]) for p in pts), "longitude": ",".join(str(p["lon"]) for p in pts),
         "hourly": "weather_code,snowfall,rain,wind_gusts_10m,temperature_2m,snow_depth,visibility",
         "wind_speed_unit": "ms", "timezone": "Asia/Almaty", "start_date": first.isoformat(), "end_date": last.isoformat()}
    r = urllib.request.urlopen(urllib.request.Request(f"{API}?{urllib.parse.urlencode(q)}", headers=UA), timeout=20)
    d = json.loads(r.read())
    out = d if isinstance(d, list) else [d]
    if len(_cache) >= 200:
        _cache.clear()
    _cache[key] = (time.monotonic(), out)
    return out


FOG_DAYS = 4                            # visibility has no skill further ahead


def risk(h: dict, ahead: int = 0) -> tuple[int, str]:
    """(level, what) for one point and day; h = the day's hourly values of each variable, ahead = days from now."""
    v = {k: [x for x in xs if x is not None] for k, xs in h.items()}
    mx = lambda k: max(v.get(k) or [0.0])   # noqa: E731
    mn = lambda k, d: min(v.get(k) or [d])  # noqa: E731
    snow, rain, gust = sum(v.get("snowfall") or []), sum(v.get("rain") or []), mx("wind_gusts_10m")
    tmin, cover, vis = mn("temperature_2m", 0.0), 100 * mx("snow_depth"), mn("visibility", 1e5)
    fog_h = sum(x < 500 for x in v.get("visibility") or [])
    blow_h = sum(x >= 14 for x in v.get("wind_gusts_10m") or [])
    codes = set(v.get("weather_code") or [])
    if (gust >= 15 and snow >= 5) or (gust >= 18 and cover >= 5):
        return 2, f"метель: порывы {gust:.0f} м/с" + (f", новый снег {snow:.0f} см" if snow >= 1 else " по снегу")
    if codes & ICE_CODES or (rain >= 1 and tmin <= 0):
        return 1, "гололёд: дождь при температуре около нуля"
    if fog_h >= 12 and ahead <= FOG_DAYS:
        return 1, f"густой туман {fog_h} ч: видимость до {max(50, round(vis, -1)):.0f} м"
    if blow_h >= 3 and cover >= 5:
        return 1, f"низовая метель {blow_h} ч: порывы {gust:.0f} м/с по снегу"
    if snow >= 10:
        return 1, f"снегопад: {snow:.0f} см за сутки"
    if gust >= 25:
        return 1, f"шквал: порывы {gust:.0f} м/с"
    if tmin <= -30:
        return 1, f"сильный мороз: до {tmin:.0f} °C (нужен зимний дизель)"
    return 0, ""


def route_risk(path: dict, first: date, last: date) -> dict:
    """Risk for each day of the trip: the level and the places with the worst weather."""
    today = datetime.now(ALMATY).date()
    first, last = max(first, today), min(last, today + timedelta(days=HORIZON_DAYS))
    if first > last:
        return {"available": False, "reason": f"прогноз погоды есть только на {HORIZON_DAYS + 1} дней вперёд", "days": [], "source": SOURCE}
    pts = points(path)
    try:
        data = fetch(pts, first, last)
    except Exception as e:                       # the weather refines the plan: no forecast -> say so
        return {"available": False, "reason": f"прогноз погоды не загрузился ({type(e).__name__})", "days": [], "source": SOURCE}
    days = []
    for i in range((last - first).days + 1):
        d = first + timedelta(days=i)
        ev = []
        for p, w in zip(pts, data):
            x = w.get("hourly", {})
            js = [j for j, t in enumerate(x.get("time") or []) if t[:10] == d.isoformat()]
            if not js:
                continue
            lvl, what = risk({k: [xs[j] for j in js] for k, xs in x.items() if k != "time"}, (d - today).days)
            if lvl:
                ev.append({"km": p["km"], "place": p["place"], "lat": p["lat"], "lon": p["lon"], "level": lvl, "what": what})
        top = max((e["level"] for e in ev), default=0)
        days.append({"date": d.isoformat(), "level": top, "level_ru": LEVEL_RU[top], "events": sorted(ev, key=lambda e: -e["level"])[:6]})
    return {"available": True, "days": days, "points": len(pts), "source": SOURCE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coords", nargs=4, type=float)
    ap.add_argument("--days", type=int, default=3)
    a = ap.parse_args()
    from roads import roads
    p = roads().path(*a.coords)
    t = datetime.now(ALMATY).date()
    r = route_risk(p, t, t + timedelta(days=a.days))
    print(r["days"] and f"{r['points']} точек" or r.get("reason"))
    for d in r["days"]:
        print(f"  {d['date']} {d['level_ru'] or 'спокойно'}: " + "; ".join(f"{e['place']} ({e['what']})" for e in d["events"][:4]))


if __name__ == "__main__":
    main()
