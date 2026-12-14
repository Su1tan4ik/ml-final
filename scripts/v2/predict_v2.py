"""
V2 forecast: after each scrape, predict every active (edge, direction) for each trained
horizon and store it in `forecast` (made_at = origin slot, target_ts = origin + h*30 min).
Units not modelled (always free in training) are not written — readers treat them as free.
Keeps FORECAST_KEEP_DAYS of history (for later evaluation of live forecasts).
Per horizon the model is served only if it beat the naive "as now" forecast on the test
period of its last training (report.json); otherwise the naive forecast is written.
What was served goes to models_v2/serving.json (and /api/report).
The regressor's output is turned into a score by features_v2.model_score according to
the "target" stored in the model file itself (fallback: meta.json "target"; models trained before
that change have neither and are read as absolute scores). Residual models add their output to
the naive forecast.

    venv/bin/python scripts/v2/predict_v2.py            # origin = latest scraped slot
    venv/bin/python scripts/v2/predict_v2.py --models models_v2/day   # the 3-10 h "today" models

The "today" models write into the same `forecast` table (their own horizons only) and their rows
are kept DAY_KEEP_HOURS: enough for the nightly check of the previous day, without tripling the table.

A city's second model writes into its own schema (db.MODELS), created here on first use:

    venv/bin/python scripts/v2/predict_v2.py --models models_v2/own --schema own   # -> own.forecast
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import xgboost as xgb

from common import ROOT
from db import MODELS as MODEL_SCHEMAS, connect, use_model
from features_v2 import (FREE, SHORT_HORIZONS, SLOT_HIST_DAYS, TARGET_ABSOLUTE, build_rows, slot_stats, extend, interval_bounds,
                         day_type, jam_lift, keep_red, lift_group, load_matrix, model_score, naive_forecast,
                         orange_lift)

MODELS = ROOT / "models_v2"
HISTORY_DAYS = 8          # week_ago and slot_hist_mean (SLOT_HIST_DAYS) need 7 days + horizon
FORECAST_KEEP_DAYS = 28    # live forecasts kept for the nightly evaluation (forecast_long.py) and /api/compare
# Beyond 2 h the same trade as the short-term jam lifts (train_v2 LIFT_MAX_MAE_LOSS + 1% for orange):
# against the 3-week forecast, the map may cost at most +3% MAE if it finds jams clearly better.
LONG_MAX_MAE_LOSS = 0.03
LONG_MIN_JAM_F1_GAIN = 0.02
DAY_KEEP_HOURS = 48        # rows of the 3-10 h horizons: a forecast made 10 h before 00:00 is still there
                           # when monitoring checks that day the next morning


def choose(report: dict | None, h: int, day: str | None = None) -> tuple[bool, bool]:
    """(serve regressor, serve classifier) for horizon h: only where the model beat the naive
    "as now" forecast on the held-out test period of its last training. Early on (< ~1 day of
    data) the model cannot know the daily pattern and loses; serving it would make the map
    worse than doing nothing. After a retrain where it wins, it is served automatically.
    Beyond the short horizons the map would otherwise show the 3-week forecast, so the model (as
    served, with the jam lifts) is compared with it on the same test rows: at most +3% MAE and a
    clearly higher jam F1 (the trade the short-term lifts are allowed), or a lower MAE when the
    report has no jam F1. Without that comparison it must beat "typical for this time".
    day = day_type of the target ('weekday' / 'weekend'): judged on that kind of day only, when the
    report has it (one Sunday in the test days must not switch the model off for Monday)."""
    r = ((report or {}).get("horizons") or {}).get(str(h)) or {}
    reg, cls = r.get("regression") or {}, r.get("classification") or {}
    use_reg = bool(reg) and reg["xgboost"]["mae"] < reg["naive_now"]["mae"]
    if use_reg and h > max(SHORT_HORIZONS):
        lf = reg.get("long_forecast")
        if lf and day and (lf.get("by_day_type") or {}).get(day):
            lf = lf["by_day_type"][day]
        if lf and "jam_f1" in lf:
            use_reg = (lf["mae_map_same_rows"] <= lf["mae"] * (1 + LONG_MAX_MAE_LOSS)
                       and lf["jam_f1_map_same_rows"] >= lf["jam_f1"] + LONG_MIN_JAM_F1_GAIN)
        elif lf:
            use_reg = lf["mae_map_same_rows"] < lf["mae"]
        else:
            prof = (reg.get("time_profile") or {}).get("mae")
            use_reg = prof is not None and reg["xgboost"]["mae"] < prof
    use_cls = bool(cls) and cls["xgboost"]["f1"] > cls["naive_now"]["f1"]
    return use_reg, use_cls


def uses_red(cls) -> bool:
    """Does this jam classifier's map chain take a red step from the red classifier (xgb_red_h*.json)?"""
    jl = json.loads(cls.get_booster().attr("jam_lift") or "{}")
    return (any(isinstance(v, dict) and v.get("source") == "red" for v in jl.values())
            or jl.get("keep_red_source") == "red")


def serve_scores(X, features, meta_target, cong, reg=None, cls=None, target_ts=None, red=None):
    """(score, p_congested, info) for one horizon from the models chosen for serving (None = naive).
    The target and the jam lift are read from the model files themselves (set by train_v2); the
    lift has separate settings for peak hours, picked by the target time. A red step whose
    "source" is the red classifier uses `red`; without that file the step is skipped."""
    info = {"score": "naive_now", "target": None, "p_congested": "naive_now", "jam_lift": None}
    if reg is not None:
        target = reg.get_booster().attr("target") or meta_target
        score = model_score(reg, X, features, target)
        info.update(score="xgboost", target=target)
    else:
        score = np.clip(naive_forecast(X), FREE, 9.5)
    if cls is not None:
        p_cong = cls.predict_proba(X[features])[:, 1]
        info["p_congested"] = "xgboost"
        b, params, group, jl = cls.get_booster(), None, "all", {}
        if b.attr("jam_lift"):
            jl = json.loads(b.attr("jam_lift"))
            group = lift_group(target_ts, jl.get("peak_hours", [])) if target_ts is not None else "offpeak"
            params = jl.get(group)
        elif b.attr("jam_lift_threshold") and b.attr("jam_lift_level"):   # models before the peak split
            params = {"threshold": float(b.attr("jam_lift_threshold")), "level": float(b.attr("jam_lift_level"))}
        p_red = red.predict_proba(X[features])[:, 1] if red is not None else None
        src = lambda name: p_red if name == "red" else p_cong          # noqa: E731
        if reg is not None and params and src(params.get("source")) is not None:   # tuned on the model score
            score = jam_lift(score, src(params.get("source")), params["threshold"], params["level"])
            info["jam_lift"] = {**params, "group": group}
        if reg is not None and jl.get("orange_threshold") is not None:   # classifier "jam" -> at least orange
            ot = float((jl.get("orange_thresholds") or {}).get(group, jl["orange_threshold"]))   # per group since 14.12
            score = orange_lift(score, p_cong, ot)
            info["orange_lift"] = ot
        if (reg is not None and jl.get("keep_red_p") is not None        # red now + classifier sure -> stays red
                and src(jl.get("keep_red_source")) is not None):
            score = keep_red(score, src(jl.get("keep_red_source")), X["cur"].values, float(jl["keep_red_p"]))
            info["keep_red"] = float(jl["keep_red_p"])
            if jl.get("keep_red_source"):
                info["keep_red_source"] = jl["keep_red_source"]
    else:                                        # 0/1: congested by the served score
        p_cong = (score >= cong).astype(float)
    return score, p_cong, info


# "Why this forecast": TreeSHAP contributions of the regressor grouped into reasons people read
REASON_GROUPS = {
    "now": ["cur", "lag_1", "lag_2", "lag_3", "diff_1", "roll_mean_6", "roll_std_6", "roll_max_6", "obs_6",
            "hist_now", "dev_now", "dev_mean_6", "diff_3", "roll_mean_12", "roll_max_12"],
    "usual": ["day_ago", "week_ago", "slot_hist_mean", "slot_hist_n", "prof_delta", "slot_jam_share",
              "slot_red_share", "slot_hist_std", "dow_hist_mean"],
    "neighbours": ["nb_mean", "nb_max", "nb_mean_lag_1", "nb_dev", "city_dev", "city_dev_lag2", "area_dev"],
    "time": ["hour_sin", "hour_cos", "dow", "is_weekend", "minutes_ahead", "holiday", "school_break", "event"],
    "road": ["highway", "dir", "oneway", "lanes", "length_m", "lat", "lon"],
    "weather": ["temp_c", "precip_1h", "snow_1h", "snow_6h", "snow_24h"],
    "closures": ["closed", "nb_closed"],
}
REASON_MAX_ROWS = 20_000
REASON_DDL = """CREATE TABLE IF NOT EXISTS forecast_reason (
    made_at timestamptz NOT NULL, h smallint NOT NULL, edge_id integer NOT NULL, dir smallint NOT NULL,
    reasons text NOT NULL, PRIMARY KEY (made_at, h, edge_id, dir))"""


def reasons(reg, X, features, target, score, cur):
    """For notable forecasts (score >= 4.5 or a change of >= 1 point): the two reason groups with
    the largest contribution (signed, in points) + the map steps that raised the score.
    Returns (row positions, reason strings)."""
    if reg is None:
        return np.array([], int), []
    raw = model_score(reg, X, features, target)
    base = np.where(np.isnan(cur), raw, cur)
    pos = np.flatnonzero((score >= 4.5) | (np.abs(score - base) >= 1.0))
    if len(pos) > REASON_MAX_ROWS:
        pos = pos[np.argsort(-score[pos])[:REASON_MAX_ROWS]]
    if not len(pos):
        return pos, []
    c = reg.get_booster().predict(xgb.DMatrix(X.iloc[pos][features]), pred_contribs=True)[:, :-1]
    col = {f: i for i, f in enumerate(features)}
    g = {k: c[:, [col[f] for f in v if f in col]].sum(1) for k, v in REASON_GROUPS.items() if any(f in col for f in v)}
    keys = list(g)
    G = np.stack([g[k] for k in keys], 1)
    out = []
    for i, p in enumerate(pos):
        top = np.argsort(-np.abs(G[i]))[:2]
        parts = [f"{keys[j]}:{G[i, j]:+.2f}" for j in top if abs(G[i, j]) >= 0.05]
        if score[p] > raw[p] + 0.01:
            parts.append("lift:red_now" if cur[p] >= 6.5 and score[p] >= 6.5 else "lift:classifier")
        out.append("|".join(parts))
    return pos, out


def main(models: Path = MODELS):
    t0 = time.time()
    if not (models / "meta.json").exists():
        raise SystemExit(f"no {models}/meta.json — train first (train_v2.py)")
    meta = json.load(open(models / "meta.json"))
    if not meta["horizons"]:
        raise SystemExit(f"{models}/meta.json has no trained horizons — keep collecting, retrain later")
    assert SLOT_HIST_DAYS + 1 <= HISTORY_DAYS, "HISTORY_DAYS too short for slot_hist_mean"
    rep_f = models / "report.json"
    report = json.load(open(rep_f)) if rep_f.exists() else None
    cong = float(meta.get("congested_score", 5.5))
    target = meta.get("target", TARGET_ABSOLUTE)
    with connect() as conn:
        hi = conn.execute("SELECT max(ts) FROM traffic_obs").fetchone()[0]
        panel = load_matrix(conn, hi - timedelta(days=HISTORY_DAYS), hi)
    act = pd.read_csv(models / "active_units.csv")
    act = act[act.active]
    mask = pd.MultiIndex.from_frame(panel.units[["edge_id", "dir"]]).isin(
        pd.MultiIndex.from_frame(act[["edge_id", "dir"]]))
    t = panel.S.shape[1] - 1                     # origin = latest observed slot
    # empty future slots so the TARGET slot exists in the matrix: features (slot_hist_mean,
    # slot_hist_n) are then computed exactly as in training instead of coming out empty
    panel = extend(panel, max(meta["horizons"]))
    hist = slot_stats(panel.S, panel.slots)

    long_set = max(meta["horizons"]) > max(SHORT_HORIZONS)
    rows, served, why = [], {}, []
    for h in meta["horizons"]:
        X = build_rows(panel, h, [t], with_target=False, hist=hist, unit_mask=mask)
        if not len(X):
            continue
        use_reg, use_cls = choose(report, h, day_type(hi + timedelta(minutes=30 * h)))
        if long_set and not use_reg:            # beyond 2 h "as now" is far worse than the typical week:
            continue                            # write nothing, the map then shows the 3-week forecast
        use_cls = use_cls and str(h) in meta.get("thresholds", {}) and (models / f"xgb_cls_h{h}.json").exists()
        reg = cls = None
        if use_reg:
            reg = xgb.XGBRegressor()
            reg.load_model(models / f"xgb_reg_h{h}.json")
        red = None
        if use_cls:
            cls = xgb.XGBClassifier()
            cls.load_model(models / f"xgb_cls_h{h}.json")
            if uses_red(cls) and (models / f"xgb_red_h{h}.json").exists():
                red = xgb.XGBClassifier()
                red.load_model(models / f"xgb_red_h{h}.json")
        score, p_cong, served[str(h)] = serve_scores(X, meta["features"], target, cong, reg, cls,
                                                     target_ts=hi + timedelta(minutes=30 * h), red=red)
        lo = hi_b = np.full(len(X), np.nan)
        if (models / f"xgb_q_h{h}.json").exists():      # 90% interval (train_v2.fit_interval)
            qm = xgb.XGBRegressor()
            qm.load_model(models / f"xgb_q_h{h}.json")
            lo, hi_b = interval_bounds(qm, X, meta["features"], target_ts=hi + timedelta(minutes=30 * h))
            lo, hi_b = np.minimum(lo, score), np.maximum(hi_b, score)   # the served (maybe lifted) score is inside
            served[str(h)]["interval"] = "90%"
        u = panel.units.iloc[X["unit"].values]
        try:
            rpos, rtxt = reasons(reg, X, meta["features"], served[str(h)].get("target") or target, score, X["cur"].values)
            why += [(hi, h, int(e), int(d), t) for e, d, t in zip(u["edge_id"].values[rpos], u["dir"].values[rpos], rtxt) if t]
        except Exception as e:  # noqa: BLE001 — explanations must never block the forecast
            print(f"  reasons h={h} failed: {type(e).__name__}: {e}")
        rows.append(pd.DataFrame({"made_at": hi, "target_ts": hi + timedelta(minutes=30 * h),
                                  "edge_id": u["edge_id"].values, "dir": u["dir"].values,
                                  "score": score.round(3), "p_congested": np.round(p_cong, 4),
                                  "score_lo": np.round(lo, 2), "score_hi": np.round(hi_b, 2)}))
    if not rows:
        print("nothing to forecast")
        return
    df = pd.concat(rows, ignore_index=True)
    # replace only this run's targets: rows of the other model set for the same origin stay
    mine = sorted({pd.Timestamp(x).to_pydatetime() for x in df["target_ts"]})
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM forecast WHERE made_at = %s AND target_ts = ANY(%s)", (hi, mine))
        cur.execute("DELETE FROM forecast WHERE made_at < %s", (hi - timedelta(days=FORECAST_KEEP_DAYS),))
        if long_set:                             # narrow window on the made_at index; misses go at 28 days
            old = hi - timedelta(hours=DAY_KEEP_HOURS)
            cur.execute("DELETE FROM forecast WHERE made_at >= %s AND made_at < %s "
                        "AND target_ts > made_at + %s", (old - timedelta(hours=2), old,
                                                          timedelta(minutes=30 * max(SHORT_HORIZONS))))
        has_iv = cur.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'forecast' "
                             "AND column_name = 'score_lo'").fetchone()[0] > 0   # migrate_004
        nan = lambda x: None if np.isnan(x) else float(x)
        cols = "made_at, target_ts, edge_id, dir, score, p_congested" + (", score_lo, score_hi" if has_iv else "")
        with cur.copy(f"COPY forecast ({cols}) FROM STDIN") as cp:
            for r in df.itertuples(index=False):
                row = (r.made_at, r.target_ts, int(r.edge_id), int(r.dir), float(r.score), nan(r.p_congested))
                cp.write_row(row + ((nan(r.score_lo), nan(r.score_hi)) if has_iv else ()))
    if why:                                     # only the latest forecast's reasons (of these horizons) are kept
        with connect() as conn, conn.cursor() as cur:
            cur.execute(REASON_DDL)
            cur.execute("DELETE FROM forecast_reason WHERE h = ANY(%s)", ([int(h) for h in meta["horizons"]],))
            with cur.copy("COPY forecast_reason (made_at, h, edge_id, dir, reasons) FROM STDIN") as cp:
                for r in why:
                    cp.write_row(r)
    tmp = models / "serving.json.tmp"           # atomic: the API may read it at any moment
    with open(tmp, "w") as f:
        json.dump({"made_at": hi.isoformat(), "horizons": served}, f, indent=2)
    os.replace(tmp, models / "serving.json")
    print(f"forecast from {hi:%Y-%m-%d %H:%M} UTC: {len(df):,} rows, horizons {meta['horizons']}, "
          f"served: " + ", ".join(f"h{h}={v['score']}" + (f"+lift:{v['jam_lift']['group']}" if v.get("jam_lift") else "")
                                  for h, v in served.items())
          + f", {time.time() - t0:.1f}s")


def use_schema(schema: str) -> None:
    """Write this run's forecasts into the schema of a city's second model (own.forecast, ...): the
    same SQL then lands there (db.use_model); the tables are created like public's on first use."""
    if schema not in MODEL_SCHEMAS:
        raise SystemExit(f"unknown model schema {schema!r}; known: {', '.join(MODEL_SCHEMAS)}")
    with connect() as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        conn.execute(f"CREATE TABLE IF NOT EXISTS {schema}.forecast (LIKE public.forecast INCLUDING ALL)")
    use_model(schema)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=MODELS, help="model folder (models_v2/day = 3-10 h models)")
    ap.add_argument("--schema", help="a city's second model: write into this schema (own)")
    a = ap.parse_args()
    if a.schema:
        use_schema(a.schema)
    main(a.models)
