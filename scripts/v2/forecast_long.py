"""
Daily 3-week hourly forecast for every observed (edge, direction) + evaluation of past forecasts.

  1. history: last HISTORY_DAYS of traffic_obs (only slots with >= GOOD_SLOT_SHARE of tiles)
  2. long_profile.fit_profile -> typical week per unit (recency-weighted, shrunk, holidays = Sunday)
  3. hourly forecast for HOURS hours from the next full hour -> forecast_long (one array per unit;
     every run is kept, ~100 MB/day) + forecast_long_run
  4. evaluation of stored forecasts for every finished day not evaluated yet -> forecast_eval
     (sample edge_id % 10 = 0): long runs vs "same hour a week before", short-term forecasts
     (table forecast, h = 1/2/4) vs "as at forecast time"

    venv/bin/python scripts/v2/forecast_long.py               # run now (replaces today's run)
    venv/bin/python scripts/v2/forecast_long.py --if-missing  # cron: once a day after 04:00 Almaty
    venv/bin/python scripts/v2/forecast_long.py --dry-run     # compute + print, write nothing
    venv/bin/python scripts/v2/forecast_long.py --eval-only
"""
from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from common import ROOT
from db import connect
from features_v2 import ALMATY_UTC_OFFSET, GOOD_SLOT_SHARE, good_slots_sql, load_matrix
from long_profile import (JAM, JAM_SHARE_THRESHOLD, RED_SHARE_THRESHOLD, fit_profile, fit_red_share, fit_share,
                          hourly_actual, predict_hours, red_lift)

HISTORY_DAYS = 56
HOURS = 21 * 24
RUN_AFTER_LOCAL_HOUR = 4        # after the 03:00 retrain
EVAL_SAMPLE = 10                # evaluate units with edge_id % EVAL_SAMPLE = 0
EVAL_MAX_DAYS = 30              # look back this many target days for missing evaluations
CONGESTED = 5.5
METHOD = ("profile v2: recency-weighted weekday x half-hour, shrinkage, KZ holidays = Sunday; "
          f"red where red on >= {RED_SHARE_THRESHOLD:.0%} of similar days, "
          f"at least orange where jammed on >= {JAM_SHARE_THRESHOLD:.0%}")
ALMATY = timezone(timedelta(hours=ALMATY_UTC_OFFSET))


def local_today(now: datetime | None = None) -> date:
    return (now or datetime.now(timezone.utc)).astimezone(ALMATY).date()


def day_bounds_utc(d: date) -> tuple[datetime, datetime]:
    a = datetime(d.year, d.month, d.day, tzinfo=ALMATY).astimezone(timezone.utc)
    return a, a + timedelta(days=1)


# ------------------------------------------------------------------ forecast
def _ml_correction(p, P, F, start):
    """Nightly model correcting the profile 1-2 days ahead from recent deviations; trained and checked
    on a 10% sample of units, used only if it beat the profile on the last two forecast days."""
    import json
    import long_ml
    try:
        keep = (p.units["edge_id"].values % 10 == 0) & (~np.isnan(p.S)).any(1)
        hw = p.units["highway"].values.astype(int)
        model, rep = long_ml.fit_correction(p.S[keep], p.slots, hw[keep], pd.Timestamp(start))
        print(f"  long ML correction: {rep}")
        (ROOT / "models_v2").mkdir(exist_ok=True)
        json.dump({**rep, "start": str(start)}, open(ROOT / "models_v2" / "long_ml_report.json", "w"), indent=2)
        return F if model is None else long_ml.apply_correction(model, p.S, p.slots, hw, pd.Timestamp(start), P, F)
    except Exception as e:  # noqa: BLE001 — the profile forecast must still be written
        print(f"  long ML correction failed, profile only: {type(e).__name__}: {e}")
        return F


def make_forecast(conn, made_on: date, dry: bool = False, asof: datetime | None = None,
                  method: str = METHOD) -> dict:
    """asof=None: from the latest observed slot. asof=t (backfill): use only data before t, as if
    the run had been made then (stored with a 'backfill' method so the UI can say so)."""
    t0 = time.time()
    if asof is None:
        hi = conn.execute("SELECT max(ts) FROM traffic_obs").fetchone()[0]
    else:
        hi = conn.execute("SELECT max(ts) FROM traffic_obs WHERE ts < %s", (asof,)).fetchone()[0]
    if hi is None:
        raise SystemExit("no observations yet")
    p = load_matrix(conn, hi - timedelta(days=HISTORY_DAYS), hi, min_ok_share=GOOD_SLOT_SHARE)
    P = fit_profile(p.S, p.slots, asof=pd.Timestamp(hi))
    R = fit_red_share(p.S, p.slots, asof=pd.Timestamp(hi))
    Jm = fit_share(p.S, p.slots, JAM, asof=pd.Timestamp(hi))
    start = (pd.Timestamp(hi) + pd.Timedelta(minutes=30)).ceil("h")
    F = predict_hours(P, start, HOURS)
    if asof is None:                         # live daily run: ML correction of the next 48 h (long_ml.py)
        F = _ml_correction(p, P, F, start)
    F = red_lift(F, predict_hours(R, start, HOURS), RED_SHARE_THRESHOLD,
                 predict_hours(Jm, start, HOURS), JAM_SHARE_THRESHOLD)
    arr = np.round(F * 100).astype(np.int16)
    info = {"made_on": made_on, "made_at": hi, "start_ts": start.to_pydatetime(), "hours": HOURS,
            "units": int(len(p.units)), "history_from": p.slots[0].to_pydatetime(),
            "slots_with_data": int((~np.isnan(p.S)).any(0).sum())}
    print(f"long forecast: {info['units']:,} units, history {p.slots[0]:%m-%d %H:%M}..{hi:%m-%d %H:%M} UTC "
          f"({info['slots_with_data']} slots with data), hours from {start:%Y-%m-%d %H:%M} UTC, "
          f"mean {F.mean():.3f}, share >= {CONGESTED}: {(F >= CONGESTED).mean():.4f}, {time.time() - t0:.1f}s")
    if dry:
        return info
    with conn.cursor() as cur:
        cur.execute("DELETE FROM forecast_long WHERE made_on = %s", (made_on,))
        with cur.copy("COPY forecast_long (made_on, edge_id, dir, score) FROM STDIN") as cp:
            for (e, d), row in zip(p.units[["edge_id", "dir"]].itertuples(index=False), arr):
                cp.write_row((made_on, int(e), int(d), row.tolist()))
        cur.execute("""INSERT INTO forecast_long_run (made_on, made_at, start_ts, hours, units, history_from, method, seconds)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (made_on) DO UPDATE SET made_at = EXCLUDED.made_at, start_ts = EXCLUDED.start_ts,
                         hours = EXCLUDED.hours, units = EXCLUDED.units, history_from = EXCLUDED.history_from,
                         method = EXCLUDED.method, seconds = EXCLUDED.seconds""",
                    (made_on, hi, info["start_ts"], HOURS, info["units"], info["history_from"], method,
                     round(time.time() - t0, 1)))
    conn.commit()
    print(f"  written in {time.time() - t0:.1f}s")
    return info


# ------------------------------------------------------------------ evaluation
def _conf(pred, act):
    p, a = pred >= CONGESTED, act >= CONGESTED
    return int((p & a).sum()), int((p & ~a).sum()), int((~p & a).sum())


def _actual_hours(conn, a: datetime, b: datetime):
    """Observed hourly means for sampled units in [a, b) -> (units DataFrame, matrix, hours)."""
    rows = conn.execute(
        f"""SELECT ts, edge_id, dir, score FROM traffic_obs
            WHERE ts >= %s AND ts < %s AND edge_id %% {EVAL_SAMPLE} = 0
              AND ts IN ({good_slots_sql(GOOD_SLOT_SHARE)})""", (a, b)).fetchall()
    obs = pd.DataFrame(rows, columns=["ts", "edge_id", "dir", "score"])
    slots = pd.date_range(a, b - timedelta(minutes=30), freq="30min", tz="UTC")
    units = obs[["edge_id", "dir"]].drop_duplicates().reset_index(drop=True)
    S = np.full((len(units), len(slots)), np.nan, np.float32)
    if len(obs):
        ui = pd.Series(np.arange(len(units)), index=pd.MultiIndex.from_frame(units))
        r = ui.loc[pd.MultiIndex.from_frame(obs[["edge_id", "dir"]])].values
        c = ((pd.to_datetime(obs["ts"], utc=True) - slots[0]) // pd.Timedelta(minutes=30)).values
        S[r, c] = obs["score"].values
    H, hours = hourly_actual(S, slots)
    return units, H, hours


def eval_long_day(conn, target: date) -> list[tuple]:
    """Every stored run whose 3 weeks cover `target` vs what was observed that day."""
    a, b = day_bounds_utc(target)
    runs = conn.execute("SELECT made_on, start_ts, hours FROM forecast_long_run WHERE start_ts < %s "
                        "AND start_ts + hours * interval '1 hour' > %s AND made_on < %s",
                        (b, a, target)).fetchall()
    if not runs:
        return []
    units, H, hours = _actual_hours(conn, a, b)
    # yardstick: the same hour exactly one week earlier (seasonal naive)
    bu, BH, _ = _actual_hours(conn, a - timedelta(days=7), b - timedelta(days=7))
    base = units.merge(bu.assign(j=np.arange(len(bu))), on=["edge_id", "dir"], how="left")["j"].values
    B = np.full_like(H, np.nan)
    ok_b = ~np.isnan(base)
    if BH.shape[1] == H.shape[1]:
        B[ok_b] = BH[base[ok_b].astype(int)]
    out = []
    for made_on, start_ts, n_hours in runs:
        k0 = int((pd.Timestamp(a) - pd.Timestamp(start_ts)) / pd.Timedelta(hours=1))
        ks = np.arange(k0, k0 + 24)
        valid = (ks >= 0) & (ks < n_hours)
        lo, hi_ = int(ks[valid].min()) + 1, int(ks[valid].max()) + 1      # 1-based array slice
        rows = conn.execute(f"""SELECT edge_id, dir, score[{lo}:{hi_}] FROM forecast_long
                                WHERE made_on = %s AND edge_id %% {EVAL_SAMPLE} = 0""", (made_on,)).fetchall()
        if not rows:
            continue
        fc = pd.DataFrame({"edge_id": [r[0] for r in rows], "dir": [r[1] for r in rows]})
        Fm = np.array([r[2] for r in rows], np.float32) / 100
        F = np.full((len(rows), 24), np.nan, np.float32)
        F[:, np.flatnonzero(valid)] = Fm
        j = units.merge(fc.assign(i=np.arange(len(fc))), on=["edge_id", "dir"], how="left")["i"].values
        has = ~np.isnan(j)
        P = np.full_like(H, np.nan)
        P[has] = F[j[has].astype(int)]
        m = ~np.isnan(H) & ~np.isnan(P)
        mb = m & ~np.isnan(B)
        if m.sum() == 0:
            continue
        err = P[m] - H[m]
        tp, fp, fn = _conf(P[m], H[m])
        tpb, fpb, fnb = _conf(B[mb], H[mb]) if mb.any() else (None, None, None)
        out.append(("long", made_on, target, (target - made_on).days, int(m.sum()),
                    float(np.abs(err).mean()), float(err.mean()),
                    float(np.abs(B[mb] - H[mb]).mean()) if mb.any() else None, int(mb.sum()),
                    tp, fp, fn, tpb, fpb, fnb))
    return out


def eval_short_day(conn, target: date) -> list[tuple]:
    """Short-term forecasts (table forecast) whose target slot falls on `target`."""
    a, b = day_bounds_utc(target)
    rows = conn.execute(
        f"""SELECT (extract(epoch FROM f.target_ts - f.made_at) / 1800)::int AS h,
                   f.score, o.score, coalesce(c.score, 1.5)
            FROM forecast f
            JOIN traffic_obs o ON o.ts = f.target_ts AND o.edge_id = f.edge_id AND o.dir = f.dir
            LEFT JOIN traffic_obs c ON c.ts = f.made_at AND c.edge_id = f.edge_id AND c.dir = f.dir
            WHERE f.target_ts >= %s AND f.target_ts < %s AND f.edge_id %% {EVAL_SAMPLE} = 0
              AND f.target_ts IN ({good_slots_sql(GOOD_SLOT_SHARE)})""", (a, b)).fetchall()
    if not rows:
        return []
    d = pd.DataFrame(rows, columns=["h", "f", "o", "c"]).astype({"f": float, "o": float, "c": float})
    out = []
    for h, g in d.groupby("h"):
        err = (g.f - g.o).values
        tp, fp, fn = _conf(g.f.values, g.o.values)
        tpb, fpb, fnb = _conf(g.c.values, g.o.values)
        out.append(("short", target, target, int(h), len(g), float(np.abs(err).mean()), float(err.mean()),
                    float(np.abs(g.c - g.o).mean()), len(g), tp, fp, fn, tpb, fpb, fnb))
    return out


def evaluate(conn, today: date):
    """Fill forecast_eval for finished days (before today, Almaty) that are not evaluated yet."""
    t0 = time.time()
    done = {(r[0], r[1]) for r in conn.execute(
        "SELECT DISTINCT kind, target_date FROM forecast_eval WHERE target_date >= %s",
        (today - timedelta(days=EVAL_MAX_DAYS),)).fetchall()}
    first = conn.execute("SELECT min(ts) FROM traffic_obs").fetchone()[0]
    if first is None:
        return
    n = 0
    for k in range(EVAL_MAX_DAYS, 0, -1):
        d = today - timedelta(days=k)
        if d < local_today(first):
            continue
        for kind, fn in (("long", eval_long_day), ("short", eval_short_day)):
            if (kind, d) in done:
                continue
            rows = fn(conn, d)
            if not rows:
                continue
            with conn.cursor() as cur:
                cur.executemany("""INSERT INTO forecast_eval (kind, made_on, target_date, lead, n, mae, bias, mae_base,
                                     n_base, tp, fp, fn, tp_base, fp_base, fn_base)
                                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                                   ON CONFLICT (kind, made_on, target_date, lead) DO NOTHING""", rows)
            conn.commit()
            n += len(rows)
            print(f"  eval {kind} {d}: {len(rows)} rows")
    print(f"evaluation: {n} new rows, {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-missing", action="store_true", help="only if today's run is missing and it is past 04:00 Almaty")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--backfill", type=int, metavar="DAYS",
                    help="also create runs for the last DAYS days as if made at 04:00 Almaty those days "
                         "(only earlier data is used; marked 'backfill'), skipping days that have a run")
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    today = local_today(now)
    with connect() as conn:
        if a.if_missing:
            if now.astimezone(ALMATY).hour < RUN_AFTER_LOCAL_HOUR:
                return
            if conn.execute("SELECT 1 FROM forecast_long_run WHERE made_on = %s", (today,)).fetchone():
                return
        if a.backfill:
            first = conn.execute("SELECT min(ts) FROM traffic_obs").fetchone()[0]
            have = {r[0] for r in conn.execute("SELECT made_on FROM forecast_long_run").fetchall()}
            for k in range(a.backfill, 0, -1):
                d = today - timedelta(days=k)
                t = day_bounds_utc(d)[0] + timedelta(hours=RUN_AFTER_LOCAL_HOUR)
                if d in have or first is None or t - first < timedelta(days=2):
                    continue
                make_forecast(conn, d, dry=a.dry_run, asof=t, method="backfill: " + METHOD)
        if not a.eval_only:
            make_forecast(conn, today, dry=a.dry_run)
        if not a.dry_run:
            evaluate(conn, today)
            try:                                  # daily live quality of the short-term forecast + alert
                import monitoring
                monitoring.run(conn, today)
            except Exception as e:  # noqa: BLE001 — monitoring must not break the forecast run
                print(f"live quality failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
