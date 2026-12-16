"""
Unusual jams: after each scrape, segments that turned red far beyond what the model forecast 30 min
earlier AND that are not red at this time of day on most recent days (so not the everyday rush
hour). Adjacent flagged segments form one episode. They may be accidents, breakdowns or unannounced
works; nothing here can tell which, so they are called "unusual jams", not "accidents".

Rule per (edge, direction) at the latest slot t:
  * observed score >= RED (6.5) and observed - forecast(made t-30 min) >= JUMP (2.5)
  * above the upper end of the forecast's 90% interval (when there is one) by >= 0.25
  * red at about this time of day (+-30 min) on at most RECURRENT_DAYS of the previous 7 days
Episodes: connected flagged edges (shared node), at least MIN_LENGTH_M of road.
Stored in `incident` (all of them: the site shows them). Telegram only for CONFIRMED ones: the episode
overlaps one of each of the previous ALERT_SLOTS - 1 slots (red for >= 1 h), is >= ALERT_MIN_LENGTH_M
long and touches a major road, and was not already confirmed a slot earlier. Without a filter it was
~830 messages a day (7 days to 14.12): 98% of episodes are gone 30 min later - short red bits of
Yandex on side streets, at night a single slow car. With 2 slots (14-16.12, ~3 a day) 80% were gone
within 30 min after the message, and the model forecast that right (MAE 1.47; "keep it red" 2.98);
after 3 slots on a major road >= 300 m: 9 messages in 14 days, 30% still red 30 min later (2-16.12;
the model's MAE 1.69, "keep it red" 2.65). So the message waits for 3 slots and shows the model's
forecast for the next 30 min made at that slot.

    python incidents.py            # latest slot
    python incidents.py --ts 2026-12-01T13:00:00Z --dry-run
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from db import connect

RED, JUMP, MARGIN = 6.5, 2.5, 0.25
RECURRENT_DAYS = 1
MIN_LENGTH_M = 150
ALERT_MIN_LENGTH_M = 300            # with 3 slots: ~4 messages a week (500 m: one in 5 days)
ALERT_SLOTS = 3                      # consecutive flagged slots before a message (>= 1 h)
MAJOR = ("motorway", "trunk", "primary", "secondary")


def flag_units(df: pd.DataFrame) -> np.ndarray:
    """df: obs, fc, hi (NaN = no interval), red_days -> bool mask of unusually red units."""
    hi_ok = df["hi"].isna() | (df["obs"] > df["hi"] + MARGIN)
    return ((df["obs"] >= RED) & (df["obs"] - df["fc"] >= JUMP) & hi_ok
            & (df["red_days"].fillna(0) <= RECURRENT_DAYS)).values


def episodes(edges: pd.DataFrame) -> list[list[int]]:
    """edges: edge_id, source, target of flagged edges -> groups of edge ids connected by shared nodes."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in edges.itertuples(index=False):
        parent[find(("n", r.source))] = find(("e", r.edge_id))
        parent[find(("n", r.target))] = find(("e", r.edge_id))
    groups: dict = {}
    for r in edges.itertuples(index=False):
        groups.setdefault(find(("e", r.edge_id)), []).append(int(r.edge_id))
    return [sorted(set(g)) for g in groups.values()]


def detect(conn, t: datetime) -> list[dict]:
    made = t - timedelta(minutes=30)
    has_iv = conn.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'forecast' "
                          "AND column_name = 'score_hi'").fetchone()[0] > 0
    hi_col = "f.score_hi" if has_iv else "NULL::real"
    cand = pd.DataFrame(conn.execute(f"""
        SELECT o.edge_id, o.dir, o.score AS obs, f.score AS fc, {hi_col} AS hi
        FROM traffic_obs o JOIN forecast f ON f.edge_id = o.edge_id AND f.dir = o.dir
             AND f.made_at = %s AND f.target_ts = %s
        WHERE o.ts = %s AND o.score >= %s AND o.score - f.score >= %s""",
        (made, t, t, RED, JUMP)).fetchall(), columns=["edge_id", "dir", "obs", "fc", "hi"])
    if cand.empty:
        return []
    windows = " OR ".join(f"ts BETWEEN '{(t - timedelta(days=k, minutes=30)).isoformat()}' "
                          f"AND '{(t - timedelta(days=k) + timedelta(minutes=30)).isoformat()}'" for k in range(1, 8))
    rd = pd.DataFrame(conn.execute(f"""
        SELECT edge_id, dir, count(DISTINCT date_trunc('day', ts - interval '30 min')) AS red_days
        FROM traffic_obs WHERE edge_id = ANY(%s) AND score >= %s AND ({windows})
        GROUP BY 1, 2""", (cand["edge_id"].unique().tolist(), RED)).fetchall(),
        columns=["edge_id", "dir", "red_days"])
    cand = cand.merge(rd, on=["edge_id", "dir"], how="left")
    for c in ("obs", "fc", "hi"):
        cand[c] = cand[c].astype(float)
    flagged = cand[flag_units(cand)]
    if flagged.empty:
        return []
    geo = pd.DataFrame(conn.execute("""
        SELECT edge_id, source, target, length_m, name, ST_Y(ST_Centroid(geom)), ST_X(ST_Centroid(geom)), highway
        FROM road_edge WHERE edge_id = ANY(%s)""", (flagged["edge_id"].unique().tolist(),)).fetchall(),
        columns=["edge_id", "source", "target", "length_m", "name", "lat", "lon", "highway"])
    out = []
    for ids in episodes(geo):
        g, f = geo[geo["edge_id"].isin(ids)], flagged[flagged["edge_id"].isin(ids)]
        length = float(g["length_m"].sum())
        if length < MIN_LENGTH_M:
            continue
        names = g["name"].dropna()
        out.append({"ts": t, "edge_ids": ids, "length_m": round(length), "street": names.mode().iat[0] if len(names) else None,
                    "lat": float(g["lat"].mean()), "lon": float(g["lon"].mean()),
                    "obs": round(float(f["obs"].mean()), 2), "forecast": round(float(f["fc"].mean()), 2),
                    "major": bool(g["highway"].fillna("").str.startswith(MAJOR).any())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", type=lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with connect() as conn:
        t = a.ts or conn.execute("SELECT max(ts) FROM traffic_obs").fetchone()[0]
        found = detect(conn, t)
        print(f"unusual jams at {t:%Y-%m-%d %H:%M} UTC: {len(found)}"
              + "".join(f"\n  {e['street'] or '?'}: {e['length_m']} m, {e['obs']} vs forecast {e['forecast']}" for e in found))
        if not found:
            return
        new = []
        with conn.cursor() as cur:
            for e in ([] if a.dry_run else found):
                cur.execute("""INSERT INTO incident (ts, edge_ids, length_m, street, lat, lon, obs, forecast)
                               VALUES (%(ts)s, %(edge_ids)s, %(length_m)s, %(street)s, %(lat)s, %(lon)s, %(obs)s, %(forecast)s)
                               ON CONFLICT (ts, edge_ids) DO NOTHING RETURNING id""", e)
                if cur.fetchone():
                    new.append(e)
        alert = confirmed(conn, t, found)
        for e in alert:
            e["next"], e["p"] = next_forecast(conn, t, e)
    print(f"  confirmed (>= {30 * (ALERT_SLOTS - 1)} min, >= {ALERT_MIN_LENGTH_M} m, major road): {len(alert)}"
          + "".join(f"\n  {e['street'] or '?'}: {e['length_m']} m, now {e['obs']}, next 30 min {e['next']}" for e in alert))
    if alert and not a.dry_run:
        from notify import send
        send(message(t, alert))


def message(t: datetime, alert: list[dict]) -> str:
    local = lambda x: (x + timedelta(hours=5)).strftime("%H:%M")       # noqa: E731
    return (f"⚠️ Пробка держится больше часа ({local(t)} Алматы):\n" + "\n".join(
        f"• {e['street'] or 'участок'} — {int(e['length_m'])} м, сейчас балл {e['obs']}"
        + (f"; прогноз на {local(t + timedelta(minutes=30))}: {e['next']}" if e.get("next") is not None else "")
        + (f", вероятность, что пробка останется: {round(100 * e['p'])}%" if e.get("p") is not None else "")
        for e in alert)
        + "\nВ среднем такие пробки рассасываются: через 30 мин красными остаются ~3 из 10.")


def next_forecast(conn, t: datetime, e: dict) -> tuple[float | None, float | None]:
    """The model's forecast made at t for t+30 min on the episode's red segments (predict_v2 runs
    before this script in run_scrape.sh): mean score and mean P(jam >= 5.5) of the classifier
    (calibrated live 14-15.12, also on segments red at forecast time); None if there is none."""
    v, pc = conn.execute("""SELECT avg(f.score), avg(f.p_congested) FROM forecast f
                        JOIN traffic_obs o ON o.ts = %s AND o.edge_id = f.edge_id AND o.dir = f.dir AND o.score >= %s
                        WHERE f.made_at = %s AND f.target_ts = %s AND f.edge_id = ANY(%s)""",
                     (t, RED, t, t + timedelta(minutes=30), e["edge_ids"])).fetchone()
    return (None if v is None else round(float(v), 1)), (None if pc is None else round(float(pc), 2))


def confirmed(conn, t: datetime, found: list[dict]) -> list[dict]:
    """Episodes of slot t worth a message: long, on a major road, also flagged in each of the previous
    ALERT_SLOTS - 1 slots (red for >= 1 h, not a flicker) and not one slot before that (then it was
    already confirmed and sent a slot ago)."""
    out = []
    for e in found:
        if e["length_m"] < ALERT_MIN_LENGTH_M or not e["major"]:
            continue
        seen = [conn.execute("SELECT EXISTS (SELECT 1 FROM incident WHERE ts = %s AND edge_ids && %s::int[])",
                             (t - timedelta(minutes=30 * k), e["edge_ids"])).fetchone()[0] for k in range(1, ALERT_SLOTS + 1)]
        if all(seen[:-1]) and not seen[-1]:
            out.append(e)
    return out


if __name__ == "__main__":
    main()
