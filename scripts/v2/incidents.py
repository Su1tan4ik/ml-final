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
Stored in `incident`; a Telegram message per new episode (notify.send, no-op without TG_*).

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
        SELECT edge_id, source, target, length_m, name, ST_Y(ST_Centroid(geom)), ST_X(ST_Centroid(geom))
        FROM road_edge WHERE edge_id = ANY(%s)""", (flagged["edge_id"].unique().tolist(),)).fetchall(),
        columns=["edge_id", "source", "target", "length_m", "name", "lat", "lon"])
    out = []
    for ids in episodes(geo):
        g, f = geo[geo["edge_id"].isin(ids)], flagged[flagged["edge_id"].isin(ids)]
        length = float(g["length_m"].sum())
        if length < MIN_LENGTH_M:
            continue
        names = g["name"].dropna()
        out.append({"ts": t, "edge_ids": ids, "length_m": round(length), "street": names.mode().iat[0] if len(names) else None,
                    "lat": float(g["lat"].mean()), "lon": float(g["lon"].mean()),
                    "obs": round(float(f["obs"].mean()), 2), "forecast": round(float(f["fc"].mean()), 2)})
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
        if a.dry_run or not found:
            return
        new = []
        with conn.cursor() as cur:
            for e in found:
                cur.execute("""INSERT INTO incident (ts, edge_ids, length_m, street, lat, lon, obs, forecast)
                               VALUES (%(ts)s, %(edge_ids)s, %(length_m)s, %(street)s, %(lat)s, %(lon)s, %(obs)s, %(forecast)s)
                               ON CONFLICT (ts, edge_ids) DO NOTHING RETURNING id""", e)
                if cur.fetchone():
                    new.append(e)
    if new:
        from notify import send
        local = (t + timedelta(hours=5)).strftime("%H:%M")
        send(f"⚠️ Необычная пробка ({local} Алматы):\n" + "\n".join(
            f"• {e['street'] or 'участок'} — {e['length_m']} м, балл {e['obs']} при прогнозе {e['forecast']}" for e in new))


if __name__ == "__main__":
    main()
