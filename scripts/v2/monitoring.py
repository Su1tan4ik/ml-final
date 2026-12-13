"""
Live quality, one row per finished day (Almaty) and horizon, from ALL stored short-term forecasts
joined with what Yandex showed at their target time (the naive forecast = the snapshot at the moment
the forecast was made):
  * MAE of the served score and of the naive forecast
  * jams (score >= 5.5): confusion counts for the served score, the classifier (p_congested >= its
    threshold) and the naive forecast; red (>= 6.5) for the served score and naive
  * 90% interval coverage, overall and for segments jammed at forecast time
  * for the 3-10 h "today" horizons also the MAE of the 3-week forecast made that morning on the
    same rows: that is what the map would show without them
Stored in `live_quality`; /api/live_quality and the "Сверка" tab chart it. After the newest day a
Telegram alert (notify.send, silent without TG_*) if the model lost to naive on MAE (to the typical
week for the 3-10 h horizons) or the interval covered < 80%.

    python monitoring.py                # missing days of the last 30
    python monitoring.py --day 2026-12-04
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone

import psycopg

from common import ROOT
from db import connect
from features_v2 import DAY_HORIZONS, GOOD_SLOT_SHARE, SHORT_HORIZONS, good_slots_sql

ALMATY = timezone(timedelta(hours=5))
MAX_DAYS = 30
ALERT_MIN_COVERAGE = 0.80
QUERY_SETTINGS = ("max_parallel_workers_per_gather = 0", "work_mem = '256MB'", "enable_nestloop = off",
                  "enable_mergejoin = off",
                  "statement_timeout = '30min'")   # a bad plan fails the night's check instead of hanging for days
SHORT_H = max(SHORT_HORIZONS)
MAX_H = max(SHORT_HORIZONS + DAY_HORIZONS)        # longest forecast horizon, half-hours

DDL = """CREATE TABLE IF NOT EXISTS live_quality (
    day date NOT NULL, h smallint NOT NULL, n integer NOT NULL,
    mae real, mae_naive real,
    jam_tp integer, jam_fp integer, jam_fn integer,
    cls_tp integer, cls_fp integer, cls_fn integer,
    naive_jam_tp integer, naive_jam_fp integer, naive_jam_fn integer,
    red_tp integer, red_fp integer, red_fn integer,
    naive_red_tp integer, naive_red_fp integer, naive_red_fn integer,
    cov_n integer, cov_in integer, cov_jam_n integer, cov_jam_in integer,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (day, h));
ALTER TABLE live_quality ADD COLUMN IF NOT EXISTS mae_long real;
ALTER TABLE live_quality ADD COLUMN IF NOT EXISTS long_n integer"""


def thresholds() -> dict[int, float]:
    """Classifier thresholds per horizon from the current models, short-term and "today" (0.5 when unknown)."""
    out = {}
    for f in (ROOT / "models_v2" / "meta.json", ROOT / "models_v2" / "day" / "meta.json"):
        try:
            out.update({int(h): float(v) for h, v in json.load(open(f)).get("thresholds", {}).items()})
        except (OSError, ValueError):
            pass
    return out


def day_quality(conn, d: date) -> list[dict]:
    a = datetime(d.year, d.month, d.day, tzinfo=ALMATY).astimezone(timezone.utc)
    b = a + timedelta(days=1)
    thr = thresholds()
    has_iv = conn.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'forecast' "
                          "AND column_name = 'score_lo'").fetchone()[0] > 0
    lo, hi = ("f.score_lo", "f.score_hi") if has_iv else ("NULL::real", "NULL::real")
    values = ", ".join(f"({h}, {t})" for h, t in thr.items()) or "(0, 0.5)"
    # the 3-week forecast of that morning (what the map shows beyond the model horizons), hourly
    run = conn.execute("SELECT made_on, start_ts, hours FROM forecast_long_run WHERE made_on = %s", (d,)).fetchone() \
        if conn.execute("SELECT to_regclass('forecast_long_run')").fetchone()[0] else None
    if run:
        lf = f"l.score[1 + floor(extract(epoch FROM f.target_ts - '{run[1].isoformat()}'::timestamptz) / 3600)::int] / 100.0"
        long_join = (f"LEFT JOIN forecast_long l ON l.made_on = '{run[0]}' AND l.edge_id = f.edge_id AND l.dir = f.dir "
                     f"AND f.target_ts > f.made_at + interval '{SHORT_H * 30} minutes' "
                     f"AND f.target_ts >= '{run[1].isoformat()}'::timestamptz")
    else:
        lf, long_join = "NULL", ""
    sql = f"""
        WITH t AS (SELECT * FROM (VALUES {values}) v(h, thr)),
        j AS (
          SELECT (extract(epoch FROM f.target_ts - f.made_at) / 1800)::int AS h,
                 f.score::float8 AS fc, coalesce(f.p_congested, (f.score >= 5.5)::int)::float8 AS p,
                 {lo}::float8 AS lo, {hi}::float8 AS hi, o.score::float8 AS obs, n.score::float8 AS now,
                 ({lf})::float8 AS lf
          FROM forecast f
          JOIN traffic_obs o ON o.ts = f.target_ts AND o.edge_id = f.edge_id AND o.dir = f.dir
          JOIN traffic_obs n ON n.ts = f.made_at AND n.edge_id = f.edge_id AND n.dir = f.dir
          {long_join}
          WHERE f.target_ts >= %(a)s AND f.target_ts < %(b)s
            -- the same ranges on both traffic_obs sides: Postgres does not carry a range over the
            -- join equality, and without them it hashed all ~94 M observations twice (09.12: 18 h)
            AND o.ts >= %(a)s AND o.ts < %(b)s
            AND n.ts >= %(a0)s AND n.ts < %(b)s AND f.made_at >= %(a0)s
            AND f.target_ts IN ({good_slots_sql(GOOD_SLOT_SHARE)}))
        SELECT j.h, count(*), avg(abs(fc - obs)), avg(abs(now - obs)),
          sum((fc >= 5.5 AND obs >= 5.5)::int), sum((fc >= 5.5 AND obs < 5.5)::int), sum((fc < 5.5 AND obs >= 5.5)::int),
          sum((p >= coalesce(t.thr, 0.5) AND obs >= 5.5)::int), sum((p >= coalesce(t.thr, 0.5) AND obs < 5.5)::int),
          sum((p < coalesce(t.thr, 0.5) AND obs >= 5.5)::int),
          sum((now >= 5.5 AND obs >= 5.5)::int), sum((now >= 5.5 AND obs < 5.5)::int), sum((now < 5.5 AND obs >= 5.5)::int),
          sum((fc >= 6.5 AND obs >= 6.5)::int), sum((fc >= 6.5 AND obs < 6.5)::int), sum((fc < 6.5 AND obs >= 6.5)::int),
          sum((now >= 6.5 AND obs >= 6.5)::int), sum((now >= 6.5 AND obs < 6.5)::int), sum((now < 6.5 AND obs >= 6.5)::int),
          count(lo), sum((obs BETWEEN lo - 1e-6 AND hi + 1e-6)::int),
          count(lo) FILTER (WHERE now >= 5.5), sum((obs BETWEEN lo - 1e-6 AND hi + 1e-6)::int) FILTER (WHERE now >= 5.5),
          avg(abs(lf - obs)), count(lf)
        FROM j LEFT JOIN t ON t.h = j.h GROUP BY j.h ORDER BY j.h"""
    cols = ["h", "n", "mae", "mae_naive", "jam_tp", "jam_fp", "jam_fn", "cls_tp", "cls_fp", "cls_fn",
            "naive_jam_tp", "naive_jam_fp", "naive_jam_fn", "red_tp", "red_fp", "red_fn",
            "naive_red_tp", "naive_red_fp", "naive_red_fn", "cov_n", "cov_in", "cov_jam_n", "cov_jam_in",
            "mae_long", "long_n"]
    # Plan settings for this query only (SET LOCAL ends with the transaction, run() commits per day).
    # Postgres treats the 3-column joins forecast -> traffic_obs as independent and expects ~10^4 rows
    # instead of ~1.4*10^7; it then picks nested loops / merge joins with sorts spilling to disk at the
    # default 4 MB work_mem: 11.12 ran 41 h (BufFileRead) until cancelled. Hash joins only: 49 s.
    # Parallel workers in the DB container hit /dev/shm (64 MB) on queries this size.
    for setting in QUERY_SETTINGS:
        conn.execute(f"SET LOCAL {setting}")
    a0 = a - timedelta(minutes=30 * (MAX_H + 1))       # earliest origin of a forecast for this day
    return [{"day": d, **dict(zip(cols, r))} for r in conn.execute(sql, {"a": a, "b": b, "a0": a0}).fetchall()]


def f1(tp, fp, fn):
    return round(2 * tp / (2 * tp + fp + fn), 4) if tp is not None and (2 * tp + fp + fn) else None


def run(conn, today: date | None = None, days: list[date] | None = None, alert: bool = True) -> int:
    conn.execute(DDL)
    conn.commit()
    today = today or datetime.now(ALMATY).date()
    if days is None:
        done = {r[0] for r in conn.execute("SELECT DISTINCT day FROM live_quality").fetchall()}
        conn.commit()   # do not hold a lock on live_quality while the days are computed
        days = [today - timedelta(days=k) for k in range(MAX_DAYS, 0, -1) if today - timedelta(days=k) not in done]
    new = []
    for d in days:
        try:
            rows = day_quality(conn, d)
        except psycopg.Error as e:          # e.g. statement_timeout: skip the day, the next night retries it
            conn.rollback()
            print(f"  live quality {d} failed: {type(e).__name__}: {e}".rstrip())
            continue
        if not rows:
            continue
        with conn.cursor() as cur:
            for r in rows:
                cur.execute(f"""INSERT INTO live_quality ({", ".join(r)}) VALUES ({", ".join(f"%({k})s" for k in r)})
                                ON CONFLICT (day, h) DO UPDATE SET {", ".join(f"{k} = EXCLUDED.{k}" for k in r if k not in ("day", "h"))},
                                  computed_at = now()""", r)
        conn.commit()
        new += rows
        print(f"  live quality {d}: " + "; ".join(
            f"h{r['h']} MAE {r['mae']:.3f} vs naive {r['mae_naive']:.3f}, jam F1 {f1(r['jam_tp'], r['jam_fp'], r['jam_fn'])}"
            f" (cls {f1(r['cls_tp'], r['cls_fp'], r['cls_fn'])}, naive {f1(r['naive_jam_tp'], r['naive_jam_fp'], r['naive_jam_fn'])})"
            + (f", coverage {r['cov_in'] / r['cov_n']:.3f}" if r["cov_n"] else "")
            + (f", typical week {r['mae_long']:.3f}" if r["long_n"] else "") for r in rows))
    if alert and new:
        last = max(r["day"] for r in new)
        bad = []
        for r in (x for x in new if x["day"] == last):
            if r["mae"] >= r["mae_naive"]:
                bad.append(f"+{30 * r['h']} мин: MAE модели {r['mae']:.3f} не лучше «как сейчас» {r['mae_naive']:.3f}")
            if r["long_n"] and r["mae_long"] is not None and r["mae"] >= r["mae_long"]:
                bad.append(f"+{r['h'] / 2:g} ч: MAE модели {r['mae']:.3f} не лучше типичной недели {r['mae_long']:.3f}")
            if r["cov_n"] and r["cov_in"] / r["cov_n"] < ALERT_MIN_COVERAGE:
                bad.append(f"+{30 * r['h']} мин: 90%-интервал покрыл только {r['cov_in'] / r['cov_n']:.0%}")
        if bad:
            from notify import send
            send(f"⚠️ Качество прогноза за {last}:\n" + "\n".join(bad))
    return len(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=date.fromisoformat)
    ap.add_argument("--no-alert", action="store_true")
    a = ap.parse_args()
    with connect() as conn:
        n = run(conn, days=[a.day] if a.day else None, alert=not a.no_alert)
    print(f"live quality: {n} rows")


if __name__ == "__main__":
    main()
