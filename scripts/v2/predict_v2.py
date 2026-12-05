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
"""
from __future__ import annotations

import json
import os
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import xgboost as xgb

from common import ROOT
from db import connect
from features_v2 import (FREE, SLOT_HIST_DAYS, TARGET_ABSOLUTE, _slot_hist, build_rows, extend, interval_bounds,
                         jam_lift, keep_red, lift_group, orange_lift,
                         load_matrix, model_score, naive_forecast)

MODELS = ROOT / "models_v2"
HISTORY_DAYS = 8          # week_ago and slot_hist_mean (SLOT_HIST_DAYS) need 7 days + horizon
FORECAST_KEEP_DAYS = 28    # live forecasts kept for the nightly evaluation (forecast_long.py) and /api/compare


def choose(report: dict | None, h: int) -> tuple[bool, bool]:
    """(serve regressor, serve classifier) for horizon h: only where the model beat the naive
    "as now" forecast on the held-out test period of its last training. Early on (< ~1 day of
    data) the model cannot know the daily pattern and loses; serving it would make the map
    worse than doing nothing. After a retrain where it wins, it is served automatically."""
    r = ((report or {}).get("horizons") or {}).get(str(h)) or {}
    reg, cls = r.get("regression") or {}, r.get("classification") or {}
    use_reg = bool(reg) and reg["xgboost"]["mae"] < reg["naive_now"]["mae"]
    use_cls = bool(cls) and cls["xgboost"]["f1"] > cls["naive_now"]["f1"]
    return use_reg, use_cls


def serve_scores(X, features, meta_target, cong, reg=None, cls=None, target_ts=None):
    """(score, p_congested, info) for one horizon from the models chosen for serving (None = naive).
    The target and the jam lift are read from the model files themselves (set by train_v2); the
    lift has separate settings for peak hours, picked by the target time."""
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
        if reg is not None and params:           # lift was tuned on the model score, not on naive
            score = jam_lift(score, p_cong, params["threshold"], params["level"])
            info["jam_lift"] = {**params, "group": group}
        if reg is not None and jl.get("orange_threshold") is not None:   # classifier "jam" -> at least orange
            score = orange_lift(score, p_cong, float(jl["orange_threshold"]))
            info["orange_lift"] = float(jl["orange_threshold"])
        if reg is not None and jl.get("keep_red_p") is not None:         # red now + classifier sure -> stays red
            score = keep_red(score, p_cong, X["cur"].values, float(jl["keep_red_p"]))
            info["keep_red"] = float(jl["keep_red_p"])
    else:                                        # 0/1: congested by the served score
        p_cong = (score >= cong).astype(float)
    return score, p_cong, info


def main():
    t0 = time.time()
    if not (MODELS / "meta.json").exists():
        raise SystemExit("no models_v2/meta.json — train first (train_v2.py)")
    meta = json.load(open(MODELS / "meta.json"))
    if not meta["horizons"]:
        raise SystemExit("models_v2/meta.json has no trained horizons — keep collecting, retrain later")
    assert SLOT_HIST_DAYS + 1 <= HISTORY_DAYS, "HISTORY_DAYS too short for slot_hist_mean"
    rep_f = MODELS / "report.json"
    report = json.load(open(rep_f)) if rep_f.exists() else None
    cong = float(meta.get("congested_score", 5.5))
    target = meta.get("target", TARGET_ABSOLUTE)
    with connect() as conn:
        hi = conn.execute("SELECT max(ts) FROM traffic_obs").fetchone()[0]
        panel = load_matrix(conn, hi - timedelta(days=HISTORY_DAYS), hi)
    act = pd.read_csv(MODELS / "active_units.csv")
    act = act[act.active]
    mask = pd.MultiIndex.from_frame(panel.units[["edge_id", "dir"]]).isin(
        pd.MultiIndex.from_frame(act[["edge_id", "dir"]]))
    t = panel.S.shape[1] - 1                     # origin = latest observed slot
    # empty future slots so the TARGET slot exists in the matrix: features (slot_hist_mean,
    # slot_hist_n) are then computed exactly as in training instead of coming out empty
    panel = extend(panel, max(meta["horizons"]))
    hist = _slot_hist(panel.S, panel.slots)

    rows, served = [], {}
    for h in meta["horizons"]:
        X = build_rows(panel, h, [t], with_target=False, hist=hist, unit_mask=mask)
        if not len(X):
            continue
        use_reg, use_cls = choose(report, h)
        use_cls = use_cls and str(h) in meta.get("thresholds", {}) and (MODELS / f"xgb_cls_h{h}.json").exists()
        reg = cls = None
        if use_reg:
            reg = xgb.XGBRegressor()
            reg.load_model(MODELS / f"xgb_reg_h{h}.json")
        if use_cls:
            cls = xgb.XGBClassifier()
            cls.load_model(MODELS / f"xgb_cls_h{h}.json")
        score, p_cong, served[str(h)] = serve_scores(X, meta["features"], target, cong, reg, cls,
                                                     target_ts=hi + timedelta(minutes=30 * h))
        lo = hi_b = np.full(len(X), np.nan)
        if (MODELS / f"xgb_q_h{h}.json").exists():      # 90% interval (train_v2.fit_interval)
            qm = xgb.XGBRegressor()
            qm.load_model(MODELS / f"xgb_q_h{h}.json")
            lo, hi_b = interval_bounds(qm, X, meta["features"], target_ts=hi + timedelta(minutes=30 * h))
            lo, hi_b = np.minimum(lo, score), np.maximum(hi_b, score)   # the served (maybe lifted) score is inside
            served[str(h)]["interval"] = "90%"
        u = panel.units.iloc[X["unit"].values]
        rows.append(pd.DataFrame({"made_at": hi, "target_ts": hi + timedelta(minutes=30 * h),
                                  "edge_id": u["edge_id"].values, "dir": u["dir"].values,
                                  "score": score.round(3), "p_congested": np.round(p_cong, 4),
                                  "score_lo": np.round(lo, 2), "score_hi": np.round(hi_b, 2)}))
    if not rows:
        print("nothing to forecast")
        return
    df = pd.concat(rows, ignore_index=True)
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM forecast WHERE made_at = %s", (hi,))
        cur.execute("DELETE FROM forecast WHERE made_at < %s", (hi - timedelta(days=FORECAST_KEEP_DAYS),))
        has_iv = cur.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'forecast' "
                             "AND column_name = 'score_lo'").fetchone()[0] > 0   # migrate_004
        nan = lambda x: None if np.isnan(x) else float(x)
        cols = "made_at, target_ts, edge_id, dir, score, p_congested" + (", score_lo, score_hi" if has_iv else "")
        with cur.copy(f"COPY forecast ({cols}) FROM STDIN") as cp:
            for r in df.itertuples(index=False):
                row = (r.made_at, r.target_ts, int(r.edge_id), int(r.dir), float(r.score), nan(r.p_congested))
                cp.write_row(row + ((nan(r.score_lo), nan(r.score_hi)) if has_iv else ()))
    tmp = MODELS / "serving.json.tmp"           # atomic: the API may read it at any moment
    with open(tmp, "w") as f:
        json.dump({"made_at": hi.isoformat(), "horizons": served}, f, indent=2)
    os.replace(tmp, MODELS / "serving.json")
    print(f"forecast from {hi:%Y-%m-%d %H:%M} UTC: {len(df):,} rows, horizons {meta['horizons']}, "
          f"served: " + ", ".join(f"h{h}={v['score']}" + (f"+lift:{v['jam_lift']['group']}" if v.get("jam_lift") else "")
                                  for h, v in served.items())
          + f", {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
