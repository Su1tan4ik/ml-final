"""
V2 API + map (MapLibre). Run from scripts/v2:
    ../../venv/bin/uvicorn api:app --port 8002
Endpoints:
  GET /                      map page (web/index.html)
  GET /api/slots             available time slots (latest first)
  GET /api/traffic?ts=&h=   GeoJSON of (edge, direction) scores for a slot (default latest);
                             h>0 = model forecast h*30 min ahead made at that slot
  GET /api/route?a_lat&a_lon&b_lat&b_lon[&ts][&h][&at]
                             shortest-by-length vs fastest-with-traffic routes (pgRouting Dijkstra);
                             roads under an active closure are avoided
  at=<datetime>              /api/traffic and /api/route: a future hour (3-week forecast, forecast_long)
                             or a past one (what was observed then)
  at=<past>&src=h1|h2|h4|long  /api/traffic: the forecast that had been made for that past moment
                             (30/60/120 min before, or the 3-week forecast from an earlier day), with the
                             observed score and the error per segment + a city-wide summary
  GET /api/closures, POST /api/closures/{id}/status    road closures (closures.py)
  GET /api/eval              accuracy of stored forecasts vs what happened (forecast_long.py)
  GET /api/compare?street&at one street at one hour: observed vs every forecast made for it
  GET/POST /api/manual_checks                          manual comparison with 2GIS
  GET /api/cities            cities on the map: collection span, whether forecasts exist, their models
  ?city=<id>                 any endpoint: that city's database (city.CITIES; default Almaty)
  ?model=own                 any endpoint: the city's own model (its forecasts in schema "own", its
                             report in models_v2/own) instead of the default one (db.MODELS)
  GET /api/model_compare     the city's two models on the same forecasts (compare_models.py)
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from city import CITIES, CITY as DEFAULT_CITY
from common import ROOT
from db import MODELS as MODEL_SCHEMAS, connect, current_city, current_model, reset_city, reset_model, use_city, use_model
from closures import ROUTING_MIN_CONF
from features_v2 import GOOD_SLOT_SHARE, good_slots_sql

WEB = Path(__file__).resolve().parent / "web"
MODELS = Path(os.environ.get("MODELS_DIR", ROOT / "models_v2"))
STATS_DAYS = 7                # dashboard aggregates use the last N days
CONGESTED = 5.5
LOCAL = "interval '5 hours'"  # Almaty = UTC+5 (same convention as features_v2)
@asynccontextmanager
async def _lifespan(_app):
    """Build the country map in the background at start (~3 s), so that its first viewer does not wait."""
    def warm():
        try:
            roads_network()
        except Exception as e:                       # no road graph on this machine: the tab says so itself
            print(f"country map not prepared: {type(e).__name__}: {e}"[:200], flush=True)
    threading.Thread(target=warm, daemon=True).start()
    yield


app = FastAPI(title="Kazakhstan city traffic V2", lifespan=_lifespan)


class CityMiddleware:
    """?city=<id> on any request -> connect() opens that city's database for the whole request
    (a context variable; FastAPI runs sync endpoints in worker threads with a copy of the context).
    Pure ASGI, so the endpoint runs in the same context the variable was set in.
    ?model=own the same way: that model's forecast tables (db.use_model) and model folder."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from urllib.parse import parse_qs
        q = parse_qs(scope.get("query_string", b"").decode())
        city = (q.get("city") or [None])[0]
        model = (q.get("model") or [None])[0] or None          # "" = the default model
        bad = (f"unknown city {city!r}; known: {', '.join(CITIES)}" if city is not None and city not in CITIES else
               f"unknown model {model!r}; known: {', '.join(MODEL_SCHEMAS)}" if model is not None and model not in MODEL_SCHEMAS
               else None)
        if bad:
            await send({"type": "http.response.start", "status": 400,
                        "headers": [(b"content-type", b"application/json")]})
            return await send({"type": "http.response.body", "body": json.dumps({"detail": bad}).encode()})
        token, mtoken = use_city(city), use_model(model)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_model(mtoken)
            reset_city(token)


app.add_middleware(CityMiddleware)


def _slot(cur, ts: datetime | None, h: int = 0):
    """Default slot: the latest observation (h=0) or, for a forecast (h>0), the latest
    slot that already HAS a forecast. predict_v2 runs a few minutes after the scrape (longer
    after a retrain), so the newest observed slot may not be forecast yet; if predict fails,
    the map keeps the previous forecast instead of going empty."""
    if ts is None and h > 0:
        cur.execute("SELECT max(made_at) FROM forecast")
        ts = cur.fetchone()[0]
    if ts is None:
        cur.execute("SELECT max(ts) FROM traffic_obs")
        ts = cur.fetchone()[0]
    return ts


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/slots")
def slots(limit: int = Query(96, le=2000)):
    with connect() as c:
        rows = c.execute("""SELECT r.ts, r.tiles_ok, r.tiles_total, r.rows_written, r.note
                            FROM scrape_run r WHERE r.finished_at IS NOT NULL
                            ORDER BY r.ts DESC LIMIT %s""", (limit,)).fetchall()
    return [{"ts": r[0].isoformat(), "tiles_ok": r[1], "tiles_total": r[2], "rows": r[3], "note": r[4]}
            for r in rows]


def _scores_sql(ts: datetime, h: int) -> str:
    """Subquery (edge_id, dir, score): observations (h=0) or forecast made at ts for ts+h*30min.
    Values are server-side (ts from DB, h validated int) — not user strings."""
    if h == 0:
        return (f"SELECT edge_id, dir, score, NULL::real AS lo, NULL::real AS hi, NULL::real AS p "
                f"FROM traffic_obs WHERE ts = '{ts.isoformat()}'")
    # p = p_congested: P(score >= 5.5 at the target); calibrated live (14-15.12: 0.35 -> 0.35-0.38 observed)
    return (f"SELECT edge_id, dir, score, score_lo AS lo, score_hi AS hi, p_congested AS p FROM forecast WHERE made_at = '{ts.isoformat()}' "
            f"AND target_ts = '{ts.isoformat()}'::timestamptz + interval '{30 * int(h)} minutes'")


@app.get("/api/horizons")
def horizons():
    with connect() as c:
        ts = c.execute("SELECT max(made_at) FROM forecast").fetchone()[0]
        if ts is None:
            return {"made_at": None, "horizons": [0]}
        hs = c.execute("SELECT DISTINCT (extract(epoch FROM target_ts - made_at) / 1800)::int "
                       "FROM forecast WHERE made_at = %s ORDER BY 1", (ts,)).fetchall()
    return {"made_at": ts.isoformat(), "horizons": [0] + [r[0] for r in hs]}


def _at_source(cur, at: datetime):
    """Scores for an arbitrary moment `at`: the observed slot if it is in the past; the latest
    model forecast for that half-hour if `at` is within the model horizons (short-term up to 2 h,
    "today" models 3-10 h ahead, in hourly steps from runs every 30 min, so a target may come from
    the run 30 min earlier); otherwise the latest 3-week forecast (hourly). Returns (subquery,
    description) or raises 404."""
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    cur.execute("SELECT max(ts) FROM traffic_obs")
    last = cur.fetchone()[0]
    if last and at <= last + timedelta(minutes=29):
        cur.execute("SELECT max(ts) FROM traffic_obs WHERE ts <= %s AND ts > %s - interval '1 hour'", (at, at))
        slot = cur.fetchone()[0]
        if slot is None:
            raise HTTPException(404, "no observation near this time")
        return _scores_sql(slot, 0), {"kind": "observed", "ts": slot.isoformat()}
    cur.execute("SELECT max(made_at) FROM forecast")
    made = cur.fetchone()[0]
    if made is not None:
        slot = at.astimezone(timezone.utc).replace(second=0, microsecond=0)
        slot -= timedelta(minutes=slot.minute % 30)
        cur.execute("SELECT max(made_at) FROM forecast WHERE target_ts = %s AND made_at > %s - interval '1 hour'",
                    (slot, made))
        fmade = cur.fetchone()[0]
        if fmade is not None:            # within the model horizons: the model, not the 3-week profile
            return (f"SELECT edge_id, dir, score, score_lo AS lo, score_hi AS hi, p_congested AS p FROM forecast "
                    f"WHERE made_at = '{fmade.isoformat()}' AND target_ts = '{slot.isoformat()}'",
                    {"kind": "short_forecast", "ts": slot.isoformat(), "made_at": fmade.isoformat(),
                     "h": int((slot - fmade) // timedelta(minutes=30))})
    cur.execute("SELECT made_on, start_ts, hours FROM forecast_long_run ORDER BY made_on DESC LIMIT 1")
    run = cur.fetchone()
    if not run:
        raise HTTPException(404, "no 3-week forecast yet (forecast_long.py)")
    made_on, start, hours = run
    k = int((at - start) // timedelta(hours=1)) + 1
    if not 1 <= k <= hours:
        raise HTTPException(404, f"outside the forecast range ({start:%Y-%m-%d %H:%M} UTC + {hours} h)")
    hour = start + timedelta(hours=k - 1)
    return (f"SELECT edge_id, dir, score[{k}] / 100.0 AS score, NULL::real AS lo, NULL::real AS hi, NULL::real AS p "
            f"FROM forecast_long WHERE made_on = '{made_on}'",
            {"kind": "long_forecast", "ts": hour.isoformat(), "made_on": str(made_on)})


LEVELS = "ARRAY[2.5, 4.5, 6.5, 8.5]::float8[]"   # colour boundaries, same as _level() and the map


def _compare_map(cur, at: datetime, src: str) -> dict:
    """A past moment for the whole city: the forecast that had been made for it next to what
    Yandex showed then. src: h1/h2/h4 = short-term forecast made 30/60/120 min before (what the
    map served: model or "as now", whichever won its last test); long = 3-week forecast from the
    latest daily run made on an EARLIER day. Features carry score (forecast), obs and err."""
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    cur.execute("SELECT max(ts) FROM traffic_obs WHERE ts <= %s AND ts > %s - interval '1 hour'", (at, at))
    slot = cur.fetchone()[0]
    if slot is None:
        raise HTTPException(404, "no observation near this time")
    if src == "long":
        cur.execute("""SELECT made_on, made_at, start_ts, hours, coalesce(method, '') FROM forecast_long_run
                       WHERE made_on < (%(t)s::timestamptz + """ + LOCAL + """)::date
                         AND %(t)s::timestamptz >= start_ts AND %(t)s::timestamptz < start_ts + hours * interval '1 hour'
                       ORDER BY made_on DESC LIMIT 1""", {"t": slot})
        run = cur.fetchone()
        if not run:
            raise HTTPException(404, "no 3-week forecast made before this day")
        made_on, made_at, start, hours, method = run
        k = int((slot - start) // timedelta(hours=1)) + 1
        fsql = f"SELECT edge_id, dir, score[{k}] / 100.0 AS score FROM forecast_long WHERE made_on = '{made_on}'"
        desc = {"kind": "long_forecast", "made_on": str(made_on), "backfill": method.startswith("backfill"),
                "days_ahead": round((slot - made_at).total_seconds() / 86400, 1)}
    else:
        h = int(src[1:])
        made = slot - timedelta(minutes=30 * h)
        fsql = (f"SELECT edge_id, dir, score FROM forecast "
                f"WHERE made_at = '{made.isoformat()}' AND target_ts = '{slot.isoformat()}'")
        desc = {"kind": "short_forecast", "h": h, "made_at": made.isoformat()}
    desc["ts"] = slot.isoformat()
    cur.execute(f"""
        WITH f AS ({fsql}),
             o AS (SELECT edge_id, dir, score FROM traffic_obs WHERE ts = %(slot)s),
             j AS (SELECT f.edge_id, f.dir, f.score::float8 AS score, o.score::float8 AS obs
                   FROM f LEFT JOIN o USING (edge_id, dir))
        SELECT json_build_object('type','FeatureCollection','ts',%(ts)s::text,'h',0,'source',%(desc)s::json,
          'summary', (SELECT json_build_object(
                'n', count(*),
                'mae', round(avg(abs(score - obs))::numeric, 3),
                'bias', round(avg(score - obs)::numeric, 3),
                'same_level', round(avg((width_bucket(score, {LEVELS}) = width_bucket(obs, {LEVELS}))::int)::numeric, 3),
                'red_forecast', round(avg((score >= 6.5)::int)::numeric, 3),
                'red_observed', round(avg((obs >= 6.5)::int)::numeric, 3))
              FROM j WHERE obs IS NOT NULL),
          'features', coalesce(json_agg(json_build_object(
             'type','Feature',
             'geometry', ST_AsGeoJSON(CASE WHEN j.dir = -1 THEN ST_Reverse(e.geom) ELSE e.geom END, 6)::json,
             'properties', json_build_object('edge_id', e.edge_id, 'dir', j.dir,
                           'score', round(j.score::numeric, 2), 'obs', round(j.obs::numeric, 2),
                           'err', round((j.score - j.obs)::numeric, 2), 'closed', z.edge_id IS NOT NULL,
                           'name', e.name, 'highway', e.highway))), '[]'::json))
        FROM j JOIN road_edge e USING (edge_id) LEFT JOIN ({_closed_sql(slot)}) z ON z.edge_id = e.edge_id""",
        {"slot": slot, "ts": desc["ts"], "desc": json.dumps(desc)})
    return cur.fetchone()[0]


@app.get("/api/traffic")
def traffic(ts: datetime | None = None, h: int = Query(0, ge=0, le=24), at: datetime | None = None,
            src: str = Query("obs", pattern="^(obs|h1|h2|h3|h4|long)$")):
    with connect() as c, c.cursor() as cur:
        if at is not None and src != "obs":
            return _compare_map(cur, at, src)
        if at is not None:
            src, desc = _at_source(cur, at)
            # forecasts: segments under an announced full closure at that hour are flagged (grey on the map)
            closed = _closed_sql(datetime.fromisoformat(desc["ts"]) if desc["kind"] != "observed" else None)
            cur.execute("""
                SELECT json_build_object('type','FeatureCollection','ts',%s::text,'h',0,'source',%s::json,'features',
                       coalesce(json_agg(json_build_object(
                         'type','Feature',
                         'geometry', ST_AsGeoJSON(CASE WHEN o.dir = -1 THEN ST_Reverse(e.geom) ELSE e.geom END, 6)::json,
                         'properties', json_build_object('edge_id', e.edge_id, 'dir', o.dir,
                                       'score', round(o.score::numeric, 2), 'closed', z.edge_id IS NOT NULL,
                                       'lo', round(o.lo::numeric, 2), 'hi', round(o.hi::numeric, 2), 'p', round(o.p::numeric, 2),
                                       'name', e.name, 'highway', e.highway))), '[]'::json))
                FROM (""" + src + """) o JOIN road_edge e USING (edge_id)
                LEFT JOIN (""" + closed + """) z ON z.edge_id = e.edge_id""", (desc["ts"], json.dumps(desc)))
            return cur.fetchone()[0]
        ts = _slot(cur, ts, h)
        if ts is None:
            return {"type": "FeatureCollection", "features": [], "ts": None}
        src = _scores_sql(ts, h)
        closed = _closed_sql(ts + timedelta(minutes=30 * h) if h > 0 else None)   # forecasts only
        # dir -1 geometry is reversed so the map can always draw the line to the RIGHT of travel
        cur.execute("""
            SELECT json_build_object('type','FeatureCollection','ts',%s::text,'h',%s,'features',
                   coalesce(json_agg(json_build_object(
                     'type','Feature',
                     'geometry', ST_AsGeoJSON(CASE WHEN o.dir = -1 THEN ST_Reverse(e.geom) ELSE e.geom END, 6)::json,
                     'properties', json_build_object('edge_id', e.edge_id, 'dir', o.dir,
                                   'score', round(o.score::numeric, 2), 'closed', z.edge_id IS NOT NULL,
                                   'lo', round(o.lo::numeric, 2), 'hi', round(o.hi::numeric, 2), 'p', round(o.p::numeric, 2),
                                   'name', e.name, 'highway', e.highway))), '[]'::json))
            FROM (""" + src + """) o JOIN road_edge e USING (edge_id)
            LEFT JOIN (""" + closed + """) z ON z.edge_id = e.edge_id""", (ts, h))
        return cur.fetchone()[0]


ROUTE_EDGES_SQL = """
SELECT e.edge_id AS id, e.source, e.target,
  CASE WHEN z.edge_id IS NOT NULL THEN -1
       WHEN '{mode}' = 'length' THEN e.cost
       ELSE e.length_m / (free_speed_ms(e.highway) * congestion_factor(coalesce(f.score, b.score))) END AS cost,
  CASE WHEN e.reverse_cost < 0 OR z.edge_id IS NOT NULL THEN -1
       WHEN '{mode}' = 'length' THEN e.reverse_cost
       ELSE e.length_m / (free_speed_ms(e.highway) * congestion_factor(coalesce(r.score, b.score))) END AS reverse_cost
FROM road_edge e
LEFT JOIN ({src}) f ON f.edge_id = e.edge_id AND f.dir = 1
LEFT JOIN ({src}) r ON r.edge_id = e.edge_id AND r.dir = -1
LEFT JOIN ({src}) b ON b.edge_id = e.edge_id AND b.dir = 0
LEFT JOIN ({closed}) z ON z.edge_id = e.edge_id
"""


def _active_closures_where(t: datetime) -> str:
    """SQL condition: closure active at UTC time t (Almaty date within [starts_on, ends_on]; daily
    window, possibly over midnight; a night window that started the evening before also counts)."""
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    loc = t.astimezone(timezone(timedelta(hours=5)))
    d, tm, prev = loc.date().isoformat(), loc.time().strftime("%H:%M"), (loc.date() - timedelta(days=1)).isoformat()
    return f"""status <> 'rejected' AND (
        (time_from IS NULL AND '{d}' BETWEEN starts_on AND coalesce(ends_on, starts_on))
     OR (time_from IS NOT NULL AND time_from < time_to AND '{tm}' >= time_from AND '{tm}' < time_to
         AND '{d}' BETWEEN starts_on AND coalesce(ends_on, starts_on))
     OR (time_from IS NOT NULL AND time_from >= time_to AND '{tm}' >= time_from
         AND '{d}' BETWEEN starts_on AND coalesce(ends_on, starts_on))
     OR (time_from IS NOT NULL AND time_from >= time_to AND '{tm}' < time_to
         AND '{prev}' BETWEEN starts_on AND coalesce(ends_on, starts_on)))"""


def _closed_sql(t: datetime | None) -> str:
    """Edges to avoid at time t: active full closures that are confirmed or confident enough."""
    if t is None:
        return "SELECT 0 AS edge_id WHERE false"
    return (f"SELECT DISTINCT unnest(edge_ids) AS edge_id FROM road_closure WHERE kind = 'full' "
            f"AND (status = 'confirmed' OR confidence >= {ROUTING_MIN_CONF}) AND {_active_closures_where(t)}")

NEAREST_SQL = """SELECT node_id FROM road_node
                 WHERE node_id IN (SELECT source FROM road_edge UNION SELECT target FROM road_edge)
                 ORDER BY geom <-> ST_SetSRID(ST_MakePoint(%s, %s), 4326) LIMIT 1"""


def _route(cur, a, b, ts, mode, h=0, src=None, when=None):
    if src is None:
        src = _scores_sql(ts, h) if ts else ("SELECT 0 AS edge_id, 0 AS dir, 1.5::real AS score, NULL::real AS lo, "
                                             "NULL::real AS hi, NULL::real AS p WHERE false")
    edges_sql = ROUTE_EDGES_SQL.format(mode=mode, src=src, closed=_closed_sql(when))
    cur.execute("""
        WITH p AS (SELECT * FROM pgr_dijkstra(%s, %s::bigint, %s::bigint, directed => true)),
        seg AS (
          SELECT p.seq, e.length_m, e.highway,
                 -- travel time with traffic on the direction actually used
                 e.length_m / (free_speed_ms(e.highway) * congestion_factor(coalesce(
                     CASE WHEN p.node = e.source THEN f.score ELSE r.score END, bb.score))) AS t_s,
                 e.length_m / free_speed_ms(e.highway) AS t_free,
                 -- the same path if every segment came out at the low / high end of its 90% interval
                 e.length_m / (free_speed_ms(e.highway) * congestion_factor(coalesce(
                     CASE WHEN p.node = e.source THEN coalesce(f.lo, f.score) ELSE coalesce(r.lo, r.score) END,
                     coalesce(bb.lo, bb.score)))) AS t_lo,
                 e.length_m / (free_speed_ms(e.highway) * congestion_factor(coalesce(
                     CASE WHEN p.node = e.source THEN coalesce(f.hi, f.score) ELSE coalesce(r.hi, r.score) END,
                     coalesce(bb.hi, bb.score)))) AS t_hi,
                 CASE WHEN p.node = e.source THEN e.geom ELSE ST_Reverse(e.geom) END AS g
          FROM p JOIN road_edge e ON e.edge_id = p.edge
          LEFT JOIN (""" + src + """) f  ON f.edge_id = e.edge_id AND f.dir = 1
          LEFT JOIN (""" + src + """) r  ON r.edge_id = e.edge_id AND r.dir = -1
          LEFT JOIN (""" + src + """) bb ON bb.edge_id = e.edge_id AND bb.dir = 0)
        SELECT ST_AsGeoJSON(ST_LineMerge(ST_Collect(g ORDER BY seq)), 6), sum(length_m), sum(t_s), sum(t_free), count(*),
               sum(t_lo), sum(t_hi)
        FROM seg""", (edges_sql, a, b))
    g, length, t, t_free, n, t_lo, t_hi = cur.fetchone()
    if not g:
        return None
    return {"geometry": json.loads(g), "length_km": round(length / 1000, 2),
            "time_min": round(t / 60, 1), "time_free_min": round(t_free / 60, 1), "edges": n,
            "time_min_lo": round(t_lo / 60, 1), "time_min_hi": round(t_hi / 60, 1)}


@app.get("/api/route")
def route(a_lat: float, a_lon: float, b_lat: float, b_lon: float, ts: datetime | None = None,
          h: int = Query(0, ge=0, le=24), at: datetime | None = None):
    with connect() as c, c.cursor() as cur:
        cur.execute(NEAREST_SQL, (a_lon, a_lat)); a = cur.fetchone()[0]
        cur.execute(NEAREST_SQL, (b_lon, b_lat)); b = cur.fetchone()[0]
        if at is not None:
            src, desc = _at_source(cur, at)
            when = datetime.fromisoformat(desc["ts"])
            out = {"ts": desc["ts"], "h": 0, "source": desc,
                   "shortest": _route(cur, a, b, None, "length", src=src, when=when),
                   "fastest": _route(cur, a, b, None, "time", src=src, when=when)}
        else:
            ts = _slot(cur, ts, h)
            when = ts + timedelta(minutes=30 * h) if ts else None
            out = {"ts": ts.isoformat() if ts else None, "h": h,
                   "shortest": _route(cur, a, b, ts, "length", h, when=when),
                   "fastest": _route(cur, a, b, ts, "time", h, when=when)}
        if when is not None:
            cur.execute(f"SELECT count(*) FROM ({_closed_sql(when)}) z")
            out["closed_edges"] = cur.fetchone()[0]
    if not out["shortest"]:
        raise HTTPException(404, "no route between these points")
    return out


@app.get("/api/departure")
def departure(a_lat: float, a_lon: float, b_lat: float, b_lon: float):
    """When to leave: the fastest route A -> B for leaving now and in 30 / 60 / 90 / 120 min, each
    on the latest model forecast for that moment (the whole trip uses the forecast for the departure
    time — fine for trips within about one forecast step). best = the departure with the least time."""
    with connect() as c, c.cursor() as cur:
        cur.execute(NEAREST_SQL, (a_lon, a_lat)); a = cur.fetchone()[0]
        cur.execute(NEAREST_SQL, (b_lon, b_lat)); b = cur.fetchone()[0]
        made = _slot(cur, None, 1)
        if made is None:
            raise HTTPException(404, "no forecast yet")
        cur.execute("SELECT DISTINCT (extract(epoch FROM target_ts - made_at) / 1800)::int FROM forecast "
                    "WHERE made_at = %s ORDER BY 1", (made,))
        hs = [0] + [r[0] for r in cur.fetchall()]
        options = []
        for h in hs:
            when = made + timedelta(minutes=30 * h)
            r = _route(cur, a, b, made, "time", h, when=when)
            if r:
                options.append({"h": h, "depart": when.isoformat(), "time_min": r["time_min"],
                                "time_min_lo": r["time_min_lo"], "time_min_hi": r["time_min_hi"],
                                "length_km": r["length_km"], "source": "observed" if h == 0 else "forecast"})
    if not options:
        raise HTTPException(404, "no route between these points")
    best = min(options, key=lambda o: o["time_min"])
    return {"made_at": made.isoformat(), "options": options, "best": best,
            "saving_min": round(options[0]["time_min"] - best["time_min"], 1)}


@app.get("/api/incidents")
def incidents(at: datetime | None = None, hours: float = Query(2, gt=0, le=72)):
    """Unusual jams seen in the `hours` before `at` (default: now) — points for the map + list."""
    at = at or datetime.now(timezone.utc)
    with connect() as c:
        if c.execute("SELECT to_regclass('incident')").fetchone()[0] is None:
            return {"type": "FeatureCollection", "features": [], "items": []}
    items = _q("""SELECT id, ts, street, length_m, obs, forecast, lat, lon, cardinality(edge_ids) AS edges
                  FROM incident WHERE ts <= %s AND ts > %s - make_interval(secs => %s)
                  ORDER BY ts DESC, length_m DESC""", (at, at, hours * 3600))
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [i["lon"], i["lat"]]},
              "properties": {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in i.items()
                             if k not in ("lat", "lon")}} for i in items]
    return {"type": "FeatureCollection", "features": feats, "items": items}


# ---------------------------------------------------------------- dashboard tabs
_cache: dict = {}
_lock = threading.Lock()


def _cached(key: str, fn):
    """Recompute only when a new scrape slot appears (aggregates over millions of rows)."""
    with connect() as c:
        ver = c.execute("SELECT max(ts) FROM scrape_run WHERE finished_at IS NOT NULL").fetchone()[0]
    key = f"{current_city()}:{key}"            # every city has its own aggregates
    hit = _cache.get(key)
    if hit and hit[0] == ver:
        return hit[1]
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == ver:
            return hit[1]
        val = fn()
        _cache[key] = (ver, val)
        return val


def _q(sql, params=None):
    with connect() as c, c.cursor() as cur:
        cur.execute(sql, params)          # params=None -> no %-placeholder parsing (LIKE 'x%')
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def _models_dir(city: str) -> Path | None:
    """Model folder of a city: MODELS for the API's own city, MODELS_DIR_<CITY> for another one (its
    collector's models_v2 mounted read-only, see docker-compose.yml), None when it is not mounted."""
    if city == DEFAULT_CITY:
        return MODELS
    d = os.environ.get(f"MODELS_DIR_{city.upper()}")
    return Path(d) if d else None


def _json_file(name, model: str | None = ""):
    """A file of the current city's model folder: its default model, or models_v2/<model> for ?model=
    (model="" = from the request; None = always the default model's folder, e.g. compare.json)."""
    d = _models_dir(current_city())
    model = current_model() if model == "" else model
    if d and model:
        d = d / model
    f = d / name if d else None
    try:
        return json.load(open(f)) if f and f.exists() else None
    except json.JSONDecodeError:                 # being rewritten this very moment: next request
        return None


# last STATS_DAYS days, only slots whose scrape fetched >= GOOD_SLOT_SHARE of tiles
# (a partial run misses the outskirts and would make city-wide averages jump)
WINDOW = (f"o.ts > (SELECT max(ts) FROM traffic_obs) - interval '{STATS_DAYS} days' "
          f"AND o.ts IN ({good_slots_sql(GOOD_SLOT_SHARE)})")
ROAD_CLASS = """CASE WHEN e.highway LIKE 'motorway%' OR e.highway LIKE 'trunk%' OR e.highway LIKE 'primary%' THEN 'магистрали'
                     WHEN e.highway LIKE 'secondary%' THEN 'районные'
                     WHEN e.highway LIKE 'tertiary%' OR e.highway = 'unclassified' THEN 'местные'
                     ELSE 'жилые улицы' END"""


@app.get("/api/summary")
def summary():
    def f():
        r = _q(f"""SELECT count(*) AS slots, min(ts) AS first, max(ts) AS last, sum(rows_written) AS obs,
                          round(sum(tiles_ok + tiles_empty)::numeric / nullif(sum(tiles_total), 0) * 100, 1) AS tile_ok_pct
                   FROM scrape_run WHERE finished_at IS NOT NULL""")[0]
        now = _q(f"""SELECT count(*) AS units, count(DISTINCT o.edge_id) AS edges,
                            round((SELECT sum(length_m) FROM road_edge WHERE edge_id IN
                                   (SELECT edge_id FROM traffic_obs WHERE ts = (SELECT max(ts) FROM traffic_obs)))::numeric / 1000) AS km,
                            round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 2) AS mean_score,
                            round((sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) * 100)::numeric, 1) AS congested_pct
                     FROM traffic_obs o JOIN road_edge e USING (edge_id)
                     WHERE o.ts = (SELECT max(ts) FROM traffic_obs)""")[0]
        g = _q("SELECT count(*) AS edges, round(sum(length_m)::numeric / 1000) AS km FROM road_edge")[0]
        w = _q("SELECT count(*) AS n FROM weather_obs")[0]
        rep = _json_file("report.json")
        return {"slots": r["slots"], "first": r["first"], "last": r["last"], "obs_total": r["obs"],
                "tile_ok_pct": r["tile_ok_pct"], "hours_covered": r["slots"] / 2,
                "graph": g, "now": now, "weather_obs": w["n"],
                "model_trained_at": rep and rep.get("trained_at"),
                "model_slots": rep and rep["data"].get("slots_with_data")}
    return _cached("summary", f)


@app.get("/api/timeline")
def timeline():
    """City-wide length-weighted score and congested share per slot (all classes + by class)."""
    def f():
        return _q(f"""SELECT o.ts, {ROAD_CLASS} AS cls,
                             round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 3) AS mean_score,
                             round((sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) * 100)::numeric, 2) AS congested_pct
                      FROM traffic_obs o JOIN road_edge e USING (edge_id) WHERE {WINDOW}
                      GROUP BY GROUPING SETS ((o.ts), (o.ts, cls)) ORDER BY o.ts""")
    return _cached("timeline", f)


@app.get("/api/hourly")
def hourly():
    """Almaty hour-of-day and day-of-week profiles over the last STATS_DAYS days."""
    def f():
        by_hour = _q(f"""SELECT extract(hour FROM o.ts + {LOCAL})::int AS hour,
                                round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 3) AS mean_score,
                                round((sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) * 100)::numeric, 2) AS congested_pct,
                                count(DISTINCT o.ts) AS slots
                         FROM traffic_obs o JOIN road_edge e USING (edge_id) WHERE {WINDOW}
                         GROUP BY 1 ORDER BY 1""")
        by_dow = _q(f"""SELECT extract(isodow FROM o.ts + {LOCAL})::int AS dow,
                               round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 3) AS mean_score,
                               round((sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) * 100)::numeric, 2) AS congested_pct,
                               count(DISTINCT o.ts) AS slots
                        FROM traffic_obs o JOIN road_edge e USING (edge_id) WHERE {WINDOW}
                        GROUP BY 1 ORDER BY 1""")
        return {"by_hour": by_hour, "by_dow": by_dow}
    return _cached("hourly", f)


@app.get("/api/hotspots")
def hotspots(limit: int = Query(20, le=100)):
    """Most congested named streets (length-weighted, >= 300 m observed) + score in the latest slot."""
    def f():
        return _q(f"""WITH s AS (
                        SELECT e.name, sum(e.length_m * o.score) / sum(e.length_m) AS mean_score,
                               sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) AS cong,
                               max(o.score) AS max_score, count(DISTINCT o.edge_id) AS edges,
                               sum(e.length_m) / count(DISTINCT o.ts) AS len_per_slot
                        FROM traffic_obs o JOIN road_edge e USING (edge_id)
                        WHERE {WINDOW} AND e.name IS NOT NULL GROUP BY e.name),
                      n AS (
                        SELECT e.name, sum(e.length_m * o.score) / sum(e.length_m) AS now_score
                        FROM traffic_obs o JOIN road_edge e USING (edge_id)
                        WHERE o.ts = (SELECT max(ts) FROM traffic_obs) AND e.name IS NOT NULL GROUP BY e.name)
                      SELECT s.name, round(s.mean_score::numeric, 2) AS mean_score,
                             round((s.cong * 100)::numeric, 1) AS congested_pct, round(s.max_score::numeric, 1) AS max_score,
                             s.edges, round((s.len_per_slot / 1000)::numeric, 2) AS km, round(n.now_score::numeric, 2) AS now_score
                      FROM s LEFT JOIN n USING (name) WHERE s.len_per_slot >= 300
                      ORDER BY s.mean_score DESC LIMIT 100""")
    return _cached("hotspots", f)[:limit]


@app.get("/api/cities")
def cities():
    """Cities the map can show: how long each has been collected and whether it has forecasts
    (a city that is only collecting shows observations only). A city without a database is left out."""
    out = []
    for cid, c in CITIES.items():
        try:
            with connect(cid) as conn:
                n, first, last = conn.execute(
                    "SELECT count(*), min(ts), max(ts) FROM scrape_run WHERE finished_at IS NOT NULL").fetchone()
                fc, lf, own_fc = conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM public.forecast), EXISTS (SELECT 1 FROM forecast_long_run), "
                    "to_regclass('own.forecast') IS NOT NULL").fetchone()
        except Exception:  # noqa: BLE001 — no database for this city on this server
            continue
        d = _models_dir(cid)
        try:
            meta = json.load(open(d / "meta.json")) if d and (d / "meta.json").exists() else {}
            cmp = json.load(open(d / "compare.json")) if d and (d / "compare.json").exists() else {}
        except json.JSONDecodeError:
            meta, cmp = {}, {}
        own = bool(own_fc and d and (d / "own" / "meta.json").exists())   # trained and has forecast
        out.append({"id": cid, "name": c["name"], "centre": list(c["centre"]), "bbox": list(c["bbox"]),
                    "slots": n, "since": first, "last": last, "forecast": bool(fc), "long_forecast": bool(lf),
                    # another city's models checked on this one (transfer_v2): which city they come from
                    "model_from": meta.get("transfer_from_city"),
                    # models to choose from on the map ("" = default, "own" = ?model=own) and the better one
                    "models": ([""] if fc else []) + (["own"] if own else []),
                    "default_model": "own" if cmp.get("default") == "own" and own else "",
                    "default": cid == DEFAULT_CITY})
    return out


# ---------------------------------------------------------------- rail freight (teacher's task, scripts/rail)
# Country-wide, not per city: the ?city= of the page is ignored. Network graphs are built once per process
# (~1 s) from data/rail/raw/ (OSM extract, see scripts/rail/network.py); the monthly forecast is read from
# data/rail/*.json written by scripts/rail/rail_monthly.py.
RAIL_DIR = ROOT / "scripts" / "rail"
RAIL_DATA = ROOT / "data" / "rail"


def _rail():
    import sys
    if str(RAIL_DIR) not in sys.path:
        sys.path.insert(0, str(RAIL_DIR))
    import calculator
    import network
    return network, calculator


@app.get("/api/rail/stations")
def rail_stations():
    network, _ = _rail()
    try:
        net = network.network()
    except FileNotFoundError:
        raise HTTPException(503, "сеть ЖД не загружена: scripts/rail/network.py fetch")
    return sorted(({"name": s.name, "lat": round(s.lat, 5), "lon": round(s.lon, 5)} for s in net.stations.values()),
                  key=lambda s: s["name"])


@app.get("/api/rail/calc")
def rail_calc(src: str, dst: str, tonnes: float = Query(65, gt=0, le=1_000_000),
              month: str = Query(None, pattern=r"^\d{4}-\d{2}$"), cargo: str = "general"):
    _, calculator = _rail()
    month = month or datetime.now(timezone(timedelta(hours=5))).strftime("%Y-%m")
    try:
        return calculator.options(src, dst, tonnes, month, cargo)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e).strip("'\""))


@app.get("/api/rail/laws")
def rail_laws(limit: int = Query(30, ge=1, le=200)):
    """Draft laws / orders on fuel, roads, freight and rail tariffs (scripts/rail/laws.py, daily)."""
    f = RAIL_DATA / "laws.json"
    if not f.exists():
        return {"drafts": [], "checked": None}
    d = json.loads(f.read_text())
    return {"drafts": d.get("drafts", [])[:limit],
            "checked": datetime.fromtimestamp(f.stat().st_mtime, timezone(timedelta(hours=5))).isoformat()}


@app.get("/api/rail/monthly")
def rail_monthly():
    import csv
    f = RAIL_DATA / "rail_monthly.csv"
    if not f.exists():
        raise HTTPException(503, "нет данных: scripts/rail/rail_monthly.py fetch")
    rows = [{"month": r["month"], "tonnes_kt": float(r["tonnes_kt"]) if r["tonnes_kt"] else None,
             "new_method": r["new_method"] == "1"} for r in csv.DictReader(open(f))]
    read = lambda n: json.loads((RAIL_DATA / n).read_text()) if (RAIL_DATA / n).exists() else None  # noqa: E731
    fc = next((t for t in read("forecast.json") or [] if t["target"] == "tonnes_kt"), None)
    bt = next((t for t in read("backtest.json") or [] if t["target"] == "tonnes_kt"), None)
    return {"history": rows[-72:], "forecast": fc, "backtest": bt}


# ---------------------------------------------------------------- freight planner: date, holidays, city traffic, laws
# The calculator (scripts/rail/calculator.py) plans a trip on a DATE; here it gets the city parts of a truck
# trip from our traffic data: the fastest route warehouse -> city exit (origin) and city entry -> warehouse
# (destination) on that city's graph, timed for every hour by the city's 3-week ML forecast (Almaty; holidays
# count as Sundays) or, for a city without one (Astana), by its observed weekday / Saturday / Sunday-or-holiday
# profile of the last 28 days. Cached 30 min per route; without traffic the calculator still answers.
FREIGHT_LEG_TTL = 1800
FREIGHT_CARGO = {"general", "grain", "coal", "metal", "oil", "food"}
_freight_legs_cache: dict = {}
_EMPTY_SCORES = "SELECT 0 AS edge_id, 0 AS dir, 1.5::real AS score WHERE false"


def _city_of(lat: float, lon: float) -> str | None:
    for cid, c in CITIES.items():
        la0, lo0, la1, lo1 = c["bbox"]
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return cid
    return None


def _leg_profile(rows) -> dict:
    """Mean minutes by (weekday / saturday / sunday-or-holiday, hour) from (local hour, minutes) rows."""
    import calculator
    acc: dict = {}
    for t, m in rows:
        acc.setdefault((calculator.daytype(t.date()), t.hour), []).append(m)
    return {k: [round(sum(acc[(k, h)]) / len(acc[(k, h)]), 1) if (k, h) in acc else None for h in range(24)]
            for k in ("weekday", "saturday", "sunday")}


def _city_leg(city: str, a: tuple, b: tuple) -> dict | None:
    import time
    key = (city, *(round(x, 4) for x in (*a, *b)))
    hit = _freight_legs_cache.get(key)
    if hit and time.monotonic() - hit[0] < FREIGHT_LEG_TTL:
        return hit[1]
    token = use_city(city)
    try:
        with connect() as c, c.cursor() as cur:
            cur.execute(NEAREST_SQL, (a[1], a[0])); na = cur.fetchone()[0]
            cur.execute(NEAREST_SQL, (b[1], b[0])); nb = cur.fetchone()[0]
            edges_sql = ROUTE_EDGES_SQL.format(mode="time", src=_EMPTY_SCORES, closed="SELECT 0 AS edge_id WHERE false")
            cur.execute("""SELECT e.edge_id, CASE WHEN p.node = e.source THEN 1 ELSE -1 END, e.length_m,
                                  free_speed_ms(e.highway)
                           FROM pgr_dijkstra(%s, %s::bigint, %s::bigint, directed => true) p
                           JOIN road_edge e ON e.edge_id = p.edge ORDER BY p.seq""", (edges_sql, na, nb))
            seg = cur.fetchall()
            if not seg:
                return None
            arrs = tuple(map(list, zip(*seg)))
            leg = {"city": city, "km": round(sum(arrs[2]) / 1000, 2),
                   "free_min": round(sum(l / v for l, v in zip(arrs[2], arrs[3])) / 60, 1)}
            cur.execute("SELECT made_on, start_ts, hours FROM forecast_long_run ORDER BY made_on DESC LIMIT 1"
                        if c.execute("SELECT to_regclass('forecast_long_run')").fetchone()[0] else "SELECT NULL WHERE false")
            run = cur.fetchone()
            if run:
                made_on, start, hours = run
                cur.execute("""WITH seg(edge_id, d, len, v) AS (
                                 SELECT * FROM unnest(%s::int[], %s::int[], %s::float8[], %s::float8[]))
                               SELECT k, sum(seg.len / (seg.v * congestion_factor(coalesce(f.score[k], b.score[k]) / 100.0))) / 60
                               FROM seg CROSS JOIN generate_series(1, %s) k
                               LEFT JOIN forecast_long f ON f.made_on = %s AND f.edge_id = seg.edge_id AND f.dir = seg.d
                               LEFT JOIN forecast_long b ON b.made_on = %s AND b.edge_id = seg.edge_id AND b.dir = 0
                               GROUP BY k ORDER BY k""", (*arrs, hours, made_on, made_on))
                minutes = [round(float(m), 1) for _, m in cur.fetchall()]
                t0 = (start.astimezone(timezone.utc) + timedelta(hours=5)).replace(tzinfo=None)
                leg.update({"start": t0.isoformat(), "hourly": minutes,
                            "profile": _leg_profile((t0 + timedelta(hours=k), m) for k, m in enumerate(minutes)),
                            "source": f"ML-прогноз на 3 недели от {made_on:%d.%m} (праздник = воскресенье)",
                            "profile_source": "типичная неделя из 3-недельного прогноза"})
            else:
                cur.execute("""WITH seg(edge_id, d, len, v) AS (
                                 SELECT * FROM unnest(%s::int[], %s::int[], %s::float8[], %s::float8[])),
                               o AS (SELECT edge_id, dir, date_trunc('hour', (ts AT TIME ZONE 'UTC') + interval '5 hours') AS lh,
                                            avg(score) AS score
                                     FROM traffic_obs WHERE ts > now() - interval '28 days' AND edge_id = ANY(%s)
                                     GROUP BY 1, 2, 3)
                               SELECT h.lh, sum(seg.len / (seg.v * congestion_factor(coalesce(f.score, b.score)))) / 60
                               FROM (SELECT DISTINCT lh FROM o) h CROSS JOIN seg
                               LEFT JOIN o f ON f.lh = h.lh AND f.edge_id = seg.edge_id AND f.dir = seg.d
                               LEFT JOIN o b ON b.lh = h.lh AND b.edge_id = seg.edge_id AND b.dir = 0
                               GROUP BY h.lh ORDER BY h.lh""", (*arrs, arrs[0]))
                rows = [(t, float(m)) for t, m in cur.fetchall()]
                if rows:
                    days_n = len({t.date() for t, _ in rows})
                    leg.update({"profile": _leg_profile(rows),
                                "source": f"профиль по наблюдениям за {days_n} дн. (будни / суббота / воскресенье и праздники)",
                                "profile_source": f"профиль по наблюдениям за {days_n} дн."})
    finally:
        reset_city(token)
    _freight_legs_cache[key] = (time.monotonic(), leg)
    return leg


def _freight_legs(g: dict, a_pt: tuple | None, b_pt: tuple | None) -> dict:
    """City legs of the road route: from the warehouse (or the station) to the last point of the route inside the
    origin city's box, and from the first point inside the destination city's box to the warehouse."""
    import numpy as np
    lat, lon = g["road"]["lat"], g["road"]["lon"]
    pa = a_pt or (g["sa"][1], g["sa"][2])
    pb = b_pt or (g["sb"][1], g["sb"][2])
    ca, cb = _city_of(*pa), _city_of(*pb)
    out = {}

    def box(cid):
        la0, lo0, la1, lo1 = CITIES[cid]["bbox"]
        return (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)

    if ca and ca == cb:
        return out                                   # a trip inside one city: no intercity part
    if ca:
        ins = box(ca)
        if ins[0]:
            i = int(np.argmin(ins)) - 1 if not ins.all() else len(lat) - 1
            leg = _city_leg(ca, pa, (float(lat[i]), float(lon[i])))
            if leg:
                out["origin"] = {**leg, "point": [float(pa[0]), float(pa[1])], "path_idx": i}
    if cb:
        ins = box(cb)
        if ins[-1]:
            rev = ins[::-1]
            j = len(lat) - int(np.argmin(rev)) if not rev.all() else 0
            leg = _city_leg(cb, (float(lat[j]), float(lon[j])), pb)
            if leg:
                out["dest"] = {**leg, "point": [float(pb[0]), float(pb[1])], "path_idx": j}
    return out


ROAD_STATUS_FRESH_H = 1.2             # the collector refreshes it hourly; older than this the API does it itself
_road_status_lock = threading.Lock()


def _road_status() -> dict | None:
    """Closed sections and storm warnings (scripts/rail/road_status.py): the collector's file; when it is stale,
    one request at a time refreshes it (a page never waits for it if an older file exists)."""
    _rail()
    import road_status
    st = road_status.load()
    if st and road_status.age_h(st) <= ROAD_STATUS_FRESH_H:
        return st

    def refresh():
        with _road_status_lock:
            try:
                cur = road_status.load()
                return cur if cur and road_status.age_h(cur) <= ROAD_STATUS_FRESH_H else road_status.run()
            except Exception as e:                    # the operator's map may be down: keep the last status
                print(f"road status: {type(e).__name__}: {e}"[:200], flush=True)
                return road_status.load()
    if st is None:
        return refresh()
    if not _road_status_lock.locked():
        threading.Thread(target=refresh, daemon=True).start()
    return st


def _road_info(calculator, g: dict, day, today) -> dict:
    """What the freight plan needs to know about the road: closures on the route now and the way round them
    ("around"; also "detour" if the cargo is loaded — `day` — while they are expected to hold), storm warnings
    for the first days, the weather risk for 5 days from loading."""
    import road_status
    import route_weather
    st = _road_status()
    soon, near = (day - today).days <= calculator.CLOSURE_DAYS, max(day, today)
    closures = road_status.route_closures(g["road"], st)
    around = calculator.detour(g, [c for c in st["closures"] if c["code"] in road_status.TRUCK_TYPES]) \
        if any(c["stops_truck"] for c in closures) else None
    path = (around if around and soon else g)["road"]
    return {"today": today.isoformat(), "checked": st["checked"] if st else None, "closures": closures,
            "around": around, "detour": around if soon else None,
            "storm": road_status.route_storm(path, st, near, near + timedelta(days=1)) if soon else [],
            "weather": route_weather.route_risk(path, day, day + timedelta(days=4))}


@app.get("/api/freight/places")
def freight_places():
    """What «откуда» and «куда» accept: the cities of Kazakhstan with their regions, and the rail stations."""
    network, _ = _rail()
    from places import cities
    try:
        stations = sorted(network.network().stations)
    except FileNotFoundError:
        stations = []
    return {"cities": [{k: c[k] for k in ("label", "region", "population", "lat", "lon")} for c in cities()],
            "stations": stations}


@app.get("/api/roads/status")
def roads_status():
    """Closed and restricted sections of the republican roads now, storm warnings by region, and how many
    closures the history holds (since when)."""
    import road_status
    st = _road_status()
    if not st:
        raise HTTPException(503, "карта закрытий КазАвтоЖола не ответила")
    hist = json.loads(road_status.HISTORY.read_text()) if road_status.HISTORY.exists() else {}
    first = min((h["first_seen"] for h in hist.values()), default=None)
    return {**st, "age_h": round(road_status.age_h(st), 1), "history": {"count": len(hist), "since": first}}


_roads_network_gz: dict = {}


@app.get("/api/roads/network")
def roads_network():
    """The country map: every road of republican significance (official register, OSM geometry), the toll
    sections, the railway; plus the register as rows and totals by region. Built once per process, gzipped."""
    import gzip
    from fastapi.responses import Response
    network, _ = _rail()
    import roads
    import toll
    if not _roads_network_gz:
        try:
            feats = roads.network_features()
        except FileNotFoundError:
            raise HTTPException(503, "граф дорог не собран: scripts/rail/roads.py build")
        try:
            rail = network.network_features()
        except FileNotFoundError:
            rail = []
        reg = roads.register()
        osm = {r["index"]: r["osm_km"] for r in roads.network_table()}
        by_region: dict = {}
        for r in reg.values():
            key = r["region"] or "основные (несколько областей)"
            x = by_region.setdefault(key, {"region": key, "roads": 0, "km": 0.0})
            x["roads"] += 1
            x["km"] = round(x["km"] + r["length_km"], 1)
        ss = toll.sections()
        body = {"roads": {"type": "FeatureCollection", "features": feats},
                "rail": {"type": "FeatureCollection", "features": rail},
                "tolls": {"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {k: t[k] for k in ("name", "km", "category", "since", "source")},
                     "geometry": {"type": "MultiLineString", "coordinates": [[[lo, la] for la, lo in x] for x in t["lines"]]}} for t in ss]},
                "register": [{"index": i, **r, "osm_km": osm.get(i, 0)} for i, r in reg.items()],
                "totals": {"roads": len(reg), "km": round(sum(r["length_km"] for r in reg.values()), 1), "in_osm": len(feats),
                           "tolls": len(ss), "toll_km": round(sum(t["km"] for t in ss)),
                           "by_region": sorted(by_region.values(), key=lambda x: -x["km"])}}
        _roads_network_gz["gz"] = gzip.compress(json.dumps(body, ensure_ascii=False).encode(), 6)
    return Response(_roads_network_gz["gz"], media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/freight/plan")
def freight_plan(src: str, dst: str, tonnes: float = Query(65, gt=0, le=1_000_000),
                 day: str | None = Query(None, alias="date", pattern=r"^\d{4}-\d{2}-\d{2}$"),
                 cargo: str = "general", work: str = "weekdays", scenario: bool = False,
                 hour: int | None = Query(None, ge=0, le=23),
                 a_lat: float | None = None, a_lon: float | None = None,
                 b_lat: float | None = None, b_lon: float | None = None,
                 days_ahead: int = Query(35, ge=7, le=60)):
    """A shipment on a date: every option with its timeline and cost (holidays, city traffic, laws in force),
    the same shipment on each of the next `days_ahead` days (when to ship) and its cost month by month with
    the jumps the laws make (timeline)."""
    from datetime import date as _date
    _, calculator = _rail()
    if cargo not in FREIGHT_CARGO or work not in calculator.WORK:
        raise HTTPException(400, f"cargo: {', '.join(sorted(FREIGHT_CARGO))}; work: {', '.join(calculator.WORK)}")
    today = datetime.now(timezone(timedelta(hours=5))).date()
    d = _date.fromisoformat(day) if day else today + timedelta(days=1)
    try:
        g = calculator.geometry(src, dst)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e).strip("'\""))
    except FileNotFoundError:
        raise HTTPException(503, "сеть ЖД / дороги не загружены: scripts/rail/network.py fetch, roads.py build")
    pa = (a_lat, a_lon) if a_lat is not None and a_lon is not None else None
    pb = (b_lat, b_lon) if b_lat is not None and b_lon is not None else None
    traffic_error = None
    try:                                             # an order for a day off is loaded on the next working day
        road = _road_info(calculator, g, calculator.next_open(d, work, scenario), today)
    except Exception as e:                           # the road status refines the plan; without it the plan still works
        road, traffic_error = {"today": today.isoformat()}, f"road: {type(e).__name__}: {e}"[:200]
    around = road.get("around")
    try:
        legs = _freight_legs(g, pa, pb)
        legs_around = _freight_legs(around, pa, pb) if around else None
    except Exception as e:                           # the city traffic refines it too
        legs, legs_around, traffic_error = {}, None, (traffic_error or "") + f" {type(e).__name__}: {e}"[:300]
    plan = calculator.plan(src, dst, tonnes, d, cargo, work, scenario, legs=legs_around if road.get("detour") else legs, hour=hour, road=road)
    plan["traffic_error"] = traffic_error
    return {"today": today.isoformat(), "plan": plan,
            "days": calculator.days(src, dst, tonnes, today + timedelta(days=1), days_ahead, cargo, work, scenario, legs,
                                    now=(around, legs_around, today + timedelta(days=calculator.CLOSURE_DAYS)) if around else None),
            "timeline": calculator.timeline(src, dst, tonnes, today, 18, cargo)}


@app.get("/api/freight/rules")
def freight_rules():
    """The register of laws, orders and decisions the freight calculator applies (data/rail/rules.json)."""
    _rail()
    import rules
    f = rules.RULES
    return {"rules": [rules.public(r) for r in rules.load()],
            "updated": datetime.fromtimestamp(f.stat().st_mtime, timezone(timedelta(hours=5))).isoformat() if f.exists() else None}


@app.get("/api/collection")
def collection():
    return _q("""SELECT ts, tiles_total, tiles_ok, tiles_empty, tiles_err, rows_written, note,
                        round(extract(epoch FROM finished_at - started_at)::numeric) AS seconds
                 FROM scrape_run ORDER BY ts DESC LIMIT 2000""")


@app.get("/api/health")
def health():
    """Pipeline health of the current city (health.py): fresh data and forecasts, nightly jobs ran,
    nothing stuck in the database. Cached 60 s — the page header polls it."""
    import time
    import health as H
    city = current_city()
    key = f"{city}:health"
    # another city's dumps lie in its own folder, mounted like its models; not mounted = the check is skipped
    dumps = H.BACKUPS if city == DEFAULT_CITY else os.environ.get(f"BACKUPS_DIR_{city.upper()}")
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    with connect() as c:
        val = H.summary(H.checks(c, _models_dir(city), backups=Path(dumps) if dumps else None))
    _cache[key] = (time.monotonic(), val)
    return val


@app.get("/api/report")
def report():
    return {"report": _json_file("report.json"), "meta": _json_file("meta.json"),
            "serving": _json_file("serving.json")}   # per horizon: model or naive forecast on the map


@app.get("/api/model_compare")
def model_compare():
    """The city's transferred and own models on the same forecasts (compare_models.py)."""
    r = _json_file("compare.json", model=None)
    if r is None:
        raise HTTPException(404, "no comparison yet (compare_models.py needs both models)")
    return r


@app.get("/api/recommendations")
def recommendations():
    r = _json_file("recommendations.json")
    if r is None:
        raise HTTPException(404, "recommendations.json not built yet (recommend_v2.py)")
    return r


@app.get("/api/edge")
def edge(edge_id: int, dir: int | None = None):
    """Street segment card: static info, observed history (last 7 days) and latest forecasts."""
    info = _q("""SELECT edge_id, name, highway, oneway, round(length_m::numeric) AS length_m, lanes, maxspeed
                 FROM road_edge WHERE edge_id = %s""", (edge_id,))
    if not info:
        raise HTTPException(404, "no such edge")
    d = "" if dir is None else "AND dir = %s"
    p = (edge_id,) if dir is None else (edge_id, dir)
    hist = _q(f"""SELECT ts, dir, round(score::numeric, 2) AS score FROM traffic_obs
                  WHERE edge_id = %s {d} AND ts > (SELECT max(ts) FROM traffic_obs) - interval '{STATS_DAYS} days'
                  ORDER BY ts""", p)
    fc = _q(f"""SELECT made_at, target_ts, dir, round(score::numeric, 2) AS score,
                       round(p_congested::numeric, 3) AS p_congested FROM forecast
                WHERE edge_id = %s {d} AND made_at = (SELECT max(made_at) FROM forecast)
                ORDER BY target_ts""", p)
    return {"edge": info[0], "history": hist, "forecast": fc}


@app.get("/api/street")
def street(name: str):
    """Whole street: length-weighted observed score per slot + latest model forecast per horizon."""
    hist = _q(f"""SELECT o.ts, round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 2) AS score,
                         round((sum(e.length_m * (o.score >= {CONGESTED})::int) / sum(e.length_m) * 100)::numeric, 1) AS congested_pct
                  FROM traffic_obs o JOIN road_edge e USING (edge_id)
                  WHERE e.name = %s AND o.ts > (SELECT max(ts) FROM traffic_obs) - interval '{STATS_DAYS} days'
                  GROUP BY o.ts ORDER BY o.ts""", (name,))
    if not hist:
        raise HTTPException(404, "no observations for this street")
    fc = _q("""SELECT f.made_at, f.target_ts, round((sum(e.length_m * f.score) / sum(e.length_m))::numeric, 2) AS score,
                      round(avg(f.p_congested)::numeric, 3) AS p_congested, count(*) AS units
               FROM forecast f JOIN road_edge e USING (edge_id)
               WHERE e.name = %s AND f.made_at = (SELECT max(made_at) FROM forecast)
               GROUP BY f.made_at, f.target_ts ORDER BY f.target_ts""", (name,))
    info = _q("""SELECT count(*) AS edges, round(sum(length_m)::numeric) AS length_m,
                        mode() WITHIN GROUP (ORDER BY highway) AS highway,
                        percentile_disc(0.5) WITHIN GROUP (ORDER BY lanes) AS lanes,
                        round(avg(ST_Y(ST_Centroid(geom)))::numeric, 6) AS lat,
                        round(avg(ST_X(ST_Centroid(geom)))::numeric, 6) AS lon
                 FROM road_edge WHERE name = %s""", (name,))[0]
    long = _q("""SELECT r.start_ts + (u.k - 1) * interval '1 hour' AS ts,
                        round((sum(e.length_m * u.s) / sum(e.length_m) / 100)::numeric, 2) AS score
                 FROM forecast_long f JOIN road_edge e USING (edge_id)
                 JOIN forecast_long_run r ON r.made_on = f.made_on
                 CROSS JOIN LATERAL unnest(f.score) WITH ORDINALITY AS u(s, k)
                 WHERE e.name = %s AND f.made_on = (SELECT max(made_on) FROM forecast_long_run)
                 GROUP BY r.start_ts, u.k ORDER BY u.k""", (name,))
    cl = _q("""SELECT id, street, from_street, to_street, starts_on, ends_on, time_from, time_to, kind,
                      round(confidence::numeric, 2) AS confidence, status, snippet
               FROM road_closure WHERE edge_ids && (SELECT array_agg(edge_id) FROM road_edge WHERE name = %s)
                 AND coalesce(ends_on, starts_on) >= current_date - 1 AND status <> 'rejected'
               ORDER BY starts_on""", (name,))
    return {"name": name, "info": info, "history": hist, "forecast": fc, "long": long, "closures": cl}


# ---------------------------------------------------------------- closures
@app.get("/api/closures")
def closures(at: datetime | None = None, days: int = Query(45, le=365)):
    """Closures parsed from the city's Telegram channel: list (recent + upcoming) and a GeoJSON of
    the ones active at `at` (default: now). `routing` = avoided by the route planner."""
    at = at or datetime.now(timezone.utc)
    items = _q(f"""SELECT c.id, c.street, c.from_street, c.to_street, c.starts_on, c.ends_on, c.time_from, c.time_to,
                          c.kind, round(c.confidence::numeric, 2) AS confidence, c.status, c.snippet,
                          cardinality(c.edge_ids) AS edges, p.url, p.posted_at,
                          ({_active_closures_where(at)}) AS active,
                          (c.kind = 'full' AND (c.status = 'confirmed' OR c.confidence >= {ROUTING_MIN_CONF})) AS routing
                   FROM road_closure c JOIN closure_post p USING (source, post_id)
                   WHERE coalesce(c.ends_on, c.starts_on) >= current_date - %s
                   ORDER BY c.starts_on DESC, c.id""", (days,))
    with connect() as c, c.cursor() as cur:
        cur.execute(f"""SELECT json_build_object('type','FeatureCollection','features', coalesce(json_agg(json_build_object(
                          'type','Feature','geometry', ST_AsGeoJSON(e.geom, 6)::json,
                          'properties', json_build_object('closure_id', z.id, 'street', z.street, 'kind', z.kind,
                                                          'confidence', z.confidence, 'status', z.status))), '[]'::json))
                        FROM (SELECT id, street, kind, confidence, status, unnest(edge_ids) AS edge_id FROM road_closure
                              WHERE {_active_closures_where(at)}) z JOIN road_edge e USING (edge_id)""")
        geo = cur.fetchone()[0]
    fetched = _q("SELECT max(fetched_at) AS t, count(*) AS posts FROM closure_post")[0]
    return {"at": at.isoformat(), "items": items, "active": geo, "fetched": fetched,
            "routing_min_confidence": ROUTING_MIN_CONF}


@app.post("/api/closures/{cid}/status")
def closure_status(cid: int, status: str = Query(..., pattern="^(auto|confirmed|rejected)$")):
    with connect() as c:
        n = c.execute("UPDATE road_closure SET status = %s WHERE id = %s", (status, cid)).rowcount
    if not n:
        raise HTTPException(404, "no such closure")
    return {"id": cid, "status": status}


# ---------------------------------------------------------------- forecast vs reality
REASON_TEXT = {"now": "что происходит сейчас и последние часы", "usual": "обычно в это время",
               "neighbours": "соседние участки", "time": "время суток и день недели", "road": "тип дороги",
               "weather": "погода", "closures": "перекрытие рядом"}


@app.get("/api/reason")
def reason(edge_id: int, dir: int, h: int = Query(1, ge=1, le=24)):
    """Why the latest forecast for this segment is what it is (predict_v2.reasons)."""
    with connect() as c:
        if c.execute("SELECT to_regclass('forecast_reason')").fetchone()[0] is None:
            return {"reasons": []}
        row = c.execute("SELECT made_at, reasons FROM forecast_reason WHERE edge_id = %s AND dir = %s AND h = %s "
                        "ORDER BY made_at DESC LIMIT 1", (edge_id, dir, h)).fetchone()
    if not row:
        return {"reasons": []}
    out = []
    for part in row[1].split("|"):
        k, _, v = part.partition(":")
        if k == "lift":
            out.append({"text": "участок красный сейчас и классификатор уверен в пробке" if v == "red_now"
                        else "классификатор пробок уверен в пробке", "points": None})
        else:
            out.append({"text": REASON_TEXT.get(k, k), "points": float(v)})
    return {"made_at": row[0].isoformat(), "h": h, "reasons": out}


@app.get("/api/live_quality")
def live_quality(days: int = Query(30, ge=1, le=120)):
    """Daily live quality of the model forecasts on all segments (monitoring.py, nightly); for the
    3-10 h horizons also the typical week (3-week forecast) on the same rows."""
    with connect() as c:
        if c.execute("SELECT to_regclass('live_quality')").fetchone()[0] is None:
            return {"daily": [], "summary": []}
    f1 = lambda p: (f"round((2.0 * sum({p}_tp) / nullif(2 * sum({p}_tp) + sum({p}_fp) + sum({p}_fn), 0))::numeric, 3)")
    daily = _q("""SELECT day, h, n, round(mae::numeric, 3) AS mae, round(mae_naive::numeric, 3) AS mae_naive,
                         round(mae_long::numeric, 3) AS mae_long,
                         round(cov_in::numeric / nullif(cov_n, 0), 3) AS coverage
                  FROM live_quality WHERE day >= current_date - %s ORDER BY day, h""", (days,))
    summary = _q(f"""SELECT h, sum(n) AS n, count(*) AS days,
                       round((sum(mae * n) / sum(n))::numeric, 3) AS mae, round((sum(mae_naive * n) / sum(n))::numeric, 3) AS mae_naive,
                       round((sum(mae_long * long_n) / nullif(sum(long_n), 0))::numeric, 3) AS mae_long,
                       {f1("jam")} AS f1_jam, {f1("cls")} AS f1_jam_classifier, {f1("naive_jam")} AS f1_jam_naive,
                       {f1("red")} AS f1_red, {f1("naive_red")} AS f1_red_naive,
                       round(sum(cov_in)::numeric / nullif(sum(cov_n), 0), 3) AS coverage,
                       round(sum(cov_jam_in)::numeric / nullif(sum(cov_jam_n), 0), 3) AS coverage_jammed_now
                     FROM live_quality WHERE day >= current_date - 7 GROUP BY h ORDER BY h""")
    return {"daily": daily, "summary": summary}


@app.get("/api/eval")
def evaluation():
    """Accuracy of stored forecasts against what Yandex showed later (forecast_long.py, nightly)."""
    agg = """sum(n) AS n, round((sum(mae * n) / sum(n))::numeric, 3) AS mae,
             round((sum(mae_base * n_base) / nullif(sum(n_base), 0))::numeric, 3) AS mae_base,
             round((sum(bias * n) / sum(n))::numeric, 3) AS bias,
             round(2 * sum(tp)::numeric / nullif(2 * sum(tp) + sum(fp) + sum(fn), 0), 3) AS f1,
             round(2 * sum(tp_base)::numeric / nullif(2 * sum(tp_base) + sum(fp_base) + sum(fn_base), 0), 3) AS f1_base,
             count(DISTINCT target_date) AS days"""
    return {
        "long_by_lead": _q(f"SELECT lead, {agg} FROM forecast_eval WHERE kind = 'long' GROUP BY lead ORDER BY lead"),
        "short_by_h": _q(f"SELECT lead AS h, {agg} FROM forecast_eval WHERE kind = 'short' GROUP BY lead ORDER BY lead"),
        "long_daily": _q(f"""SELECT target_date, CASE WHEN lead <= 1 THEN '1' WHEN lead <= 7 THEN '2-7'
                                  WHEN lead <= 14 THEN '8-14' ELSE '15-21' END AS lead_group, {agg}
                             FROM forecast_eval WHERE kind = 'long' GROUP BY 1, 2 ORDER BY 1, 2"""),
        "short_daily": _q(f"SELECT target_date, lead AS h, {agg} FROM forecast_eval WHERE kind = 'short' "
                          "GROUP BY 1, 2 ORDER BY 1, 2"),
        "runs": _q("""SELECT made_on, made_at, start_ts, hours, units, method LIKE 'backfill%%' AS backfill, seconds
                      FROM forecast_long_run ORDER BY made_on DESC LIMIT 60"""),
    }


def _level(score):
    """Score -> map colour level as in 2GIS/Yandex: 1 green .. 5 dark red (boundaries between
    the pixel class scores 1.5 / 3.5 / 5.5 / 7.5 / 9.5)."""
    if score is None:
        return None
    s = float(score)
    return 1 if s < 2.5 else 2 if s < 4.5 else 3 if s < 6.5 else 4 if s < 8.5 else 5


def _compare(name: str, at: datetime) -> dict:
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    hour = at.replace(minute=0, second=0, microsecond=0)
    obs = _q("""SELECT round((sum(e.length_m * o.score) / sum(e.length_m))::numeric, 2) AS score,
                       count(DISTINCT o.ts) AS slots, count(*) AS units
                FROM traffic_obs o JOIN road_edge e USING (edge_id)
                WHERE e.name = %s AND o.ts >= %s AND o.ts < %s + interval '1 hour'""", (name, hour, hour))[0]
    short = _q("""SELECT (extract(epoch FROM f.target_ts - f.made_at) / 1800)::int AS h, f.made_at, f.target_ts,
                         round((sum(e.length_m * f.score) / sum(e.length_m))::numeric, 2) AS score
                  FROM forecast f JOIN road_edge e USING (edge_id)
                  WHERE e.name = %s AND f.target_ts >= %s AND f.target_ts < %s + interval '1 hour'
                  GROUP BY 1, 2, 3 ORDER BY 1, 3""", (name, hour, hour))
    long = _q("""SELECT r.made_on, r.method LIKE 'backfill%%' AS backfill,
                        (%s::timestamptz - r.start_ts) AS ahead,
                        round((sum(e.length_m * f.score[(extract(epoch FROM %s::timestamptz - r.start_ts) / 3600)::int + 1])
                               / sum(e.length_m) / 100)::numeric, 2) AS score
                 FROM forecast_long_run r JOIN forecast_long f ON f.made_on = r.made_on
                 JOIN road_edge e USING (edge_id)
                 WHERE e.name = %s AND %s::timestamptz >= r.start_ts
                   AND %s::timestamptz < r.start_ts + r.hours * interval '1 hour'
                 GROUP BY r.made_on, r.method, r.start_ts ORDER BY r.made_on DESC""",
              (hour, hour, name, hour, hour))
    for r in long:
        r["days_ahead"] = round(r.pop("ahead").total_seconds() / 86400, 1)
        r["level"] = _level(r["score"])
    for r in short:
        r["level"] = _level(r["score"])
    cl = _q(f"""SELECT id, street, from_street, to_street, kind, round(confidence::numeric, 2) AS confidence, status
                FROM road_closure WHERE edge_ids && (SELECT array_agg(edge_id) FROM road_edge WHERE name = %s)
                  AND {_active_closures_where(hour)}""", (name,))
    return {"street": name, "hour": hour.isoformat(), "observed": {**obs, "level": _level(obs["score"])},
            "short": short, "long": long, "closures": cl}


@app.get("/api/compare")
def compare(street: str, at: datetime):
    return _compare(street, at)


class ManualCheck(BaseModel):
    street: str = Field(min_length=2, max_length=200)
    at: datetime
    gis_level: int = Field(ge=0, le=5)        # 0 = no data on 2GIS, 1 green .. 5 dark red
    note: str | None = Field(default=None, max_length=500)


@app.post("/api/manual_checks")
def add_manual_check(m: ManualCheck):
    at = m.at if m.at.tzinfo else m.at.replace(tzinfo=timezone.utc)
    with connect() as c:
        if not c.execute("SELECT 1 FROM road_edge WHERE name = %s LIMIT 1", (m.street,)).fetchone():
            raise HTTPException(404, "unknown street")
        cid = c.execute("INSERT INTO manual_check (street, at, gis_level, note) VALUES (%s, %s, %s, %s) RETURNING id",
                        (m.street, at.replace(minute=0, second=0, microsecond=0), m.gis_level, m.note)).fetchone()[0]
    return {"id": cid}


@app.delete("/api/manual_checks/{cid}")
def delete_manual_check(cid: int):
    with connect() as c:
        c.execute("DELETE FROM manual_check WHERE id = %s", (cid,))
    return {"id": cid}


@app.get("/api/manual_checks")
def manual_checks(limit: int = Query(100, le=500)):
    """Each manual 2GIS check next to what Yandex showed and what we had forecast for that hour,
    plus agreement shares (same colour level, or off by at most one level)."""
    rows = _q("SELECT id, street, at, gis_level, note, created_at FROM manual_check ORDER BY at DESC LIMIT %s", (limit,))
    out = []
    for r in rows:
        cmp = _compare(r["street"], r["at"])
        best_short = min(cmp["short"], key=lambda x: x["h"]) if cmp["short"] else None
        day_before = min((x for x in cmp["long"] if x["days_ahead"] >= 0.5), key=lambda x: x["days_ahead"], default=None)
        out.append({**r, "yandex": cmp["observed"]["level"], "yandex_score": cmp["observed"]["score"],
                    "short": best_short and {"h": best_short["h"], "score": best_short["score"], "level": best_short["level"]},
                    "long": day_before and {"days_ahead": day_before["days_ahead"], "score": day_before["score"],
                                            "level": day_before["level"]}})

    def agree(key):
        pairs = [(r["gis_level"], (r[key] if key == "yandex" else (r[key] or {}).get("level")))
                 for r in out if r["gis_level"] > 0]
        pairs = [(g, v) for g, v in pairs if v is not None]
        if not pairs:
            return None
        return {"n": len(pairs), "same": round(sum(g == v for g, v in pairs) / len(pairs), 3),
                "within_1": round(sum(abs(g - v) <= 1 for g, v in pairs) / len(pairs), 3)}
    return {"items": out, "agreement": {"yandex_vs_2gis": agree("yandex"), "short_vs_2gis": agree("short"),
                                        "long_vs_2gis": agree("long")}}
