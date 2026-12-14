"""
V2 training: forecast traffic score of each (edge, direction) h slots ahead (h=1 -> 30 min).

Honest-evaluation rules carried over from V1:
  * out-of-time split by TARGET time (last TEST_SHARE of slots = test)
  * "active" units decided on the train period only (always-free units are not modelled;
    for them the forecast is the free-flow value)
  * baselines: naive persistence (score now) and causal time-of-day profile (slot_hist_mean)
  * classifier threshold tuned on a time-ordered validation tail of train, never on test
  * no leaky fills: missing values stay NaN (XGBoost handles them)

Regressor = change vs naive, trained on absolute error (since feat/residual-target):
  * target "residual_naive" (features_v2.TARGET_RESIDUAL): score = naive + model output
  * objective "reg:absoluteerror": the model is judged (and put on the map) by MAE against
    "as now". On real roads the score often does not change between slots; a squared-error
    model then predicts the conditional MEAN, which smears small changes everywhere — better
    R², worse MAE than "as now" (exactly what the server showed: h=1 R² 0.57 vs 0.34, MAE
    0.352 vs 0.303). Absolute error predicts the MEDIAN change, which is 0 where nothing
    happens, so the model keeps the naive value there and corrects only where it can.
`--target absolute --objective reg:squarederror` = the previous behaviour.
`--compare` also trains the previous setup (and residual + squared error) on the same rows
and writes their test metrics to report.json (regression -> "variants"); they are not saved.

    venv/bin/python scripts/v2/train_v2.py                      # horizons 1,2,4
    venv/bin/python scripts/v2/train_v2.py --horizons 1 --days 14
    venv/bin/python scripts/v2/train_v2.py --days 28 --horizons 6 8 10 12 14 16 18 20 --out models_v2/day
    venv/bin/python scripts/v2/train_v2.py --days 28 --compare    # new vs previous setup in report.json
Outputs: models_v2/xgb_reg_h{h}.json, xgb_cls_h{h}.json, meta.json, report.json, active_units.csv
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)

from common import ROOT
from db import connect
from features_v2 import (ALMATY_UTC_OFFSET, CLOSURE_FEATURES, FEATURES, FREE, features_for, GOOD_SLOT_SHARE, SHORT_HORIZONS, SLOT, TARGET_ABSOLUTE, TARGET_PROFILE, TARGET_RESIDUAL, slot_stats,
                         build_rows, closures_in, color_level, day_type, interval_bounds, interval_group, jam_lift, keep_red, lift_group,
                         load_matrix,
                         orange_lift,
                         model_score, naive_forecast,
                         target_base)

OUT = ROOT / "models_v2"
TEST_SHARE = 0.2
VAL_SHARE = 0.15
VAL_PEAK_DAYS = 2        # the validation tail is stretched back to hold the peak hours of this many weekdays
MAX_VAL_SHARE = 0.35     # ... but never beyond this share of the training rows
CONGESTED = 5.5          # orange or worse
FREE_BELOW = 2.5
INACTIVE_FREE_SHARE = 0.99
MIN_UNIT_OBS = 10
MIN_SLOTS = 4            # below this nothing can be split into train/test at all
MAX_TRAIN_ROWS = 4_000_000

REG_PARAMS = dict(n_estimators=1500, max_depth=8, learning_rate=0.06, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                  early_stopping_rounds=40, n_jobs=-1)
CLS_PARAMS = dict(REG_PARAMS, eval_metric="aucpr")   # classifier: default logistic objective
OBJECTIVE = "reg:absoluteerror"
OBJECTIVES = ["reg:absoluteerror", "reg:squarederror", "reg:pseudohubererror"]
PREVIOUS_SETUP = (TARGET_ABSOLUTE, "reg:squarederror")   # production before feat/residual-target
RED = 6.5                 # map colour "red" and worse
LIFT_THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LIFT_LEVELS = [6.5, 7.5]          # lift to red: the colour the median regressor rarely reaches
# The red classifier (y >= RED, xgb_red_h*.json, 2026-12-09) gives lower probabilities than the jam one
# (red is rarer), so its red lift is searched over lower thresholds too
RED_LIFT_THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
LIFT_MAX_MAE_LOSS = 0.02          # the lift may cost at most +2% MAE ...
LIFT_MAX_COLOR_LOSS = 0.01        # ... and 1 pp of colour agreement with Yandex
LIFT_MIN_RED_F1_GAIN = 0.02       # and must find red (jam) segments noticeably better
PEAK_FACTOR = 1.5                 # peak hours: weekday hours with >= 1.5x the usual share of red segments
LIFT_RED_RATE_CAP = 0.75          # on validation: at most 75% of the observed red share — margin for a
                                  # busier test / live period, where the classifier is confident more often
# Orange lift per group: live 11.12 / 14.12 in weekday peak hours one threshold drew 1.28-1.35x the
# observed jams at the same F1 as 0.35 (1.00-1.08x); the peak and the rest get their own threshold
ORANGE_THRESHOLDS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
ORANGE_JAM_RATE_CAP = 1.1         # on validation: at most 1.1x the observed jam share of the group
MIN_CLOSURES_FOR_FEATURE = 5      # closure features join the model once the train period has this many


def fill_long(L, panel, start, edge_ids, dirs, scores, k0):
    """Write one 3-week forecast run into L (units x slots): for the slots of its Almaty day from its
    start on, the hourly value the map showed then. scores[:, i] = hour k0 + i (1-based, from start)."""
    day0 = (pd.Timestamp(start).tz_convert("UTC") + pd.Timedelta(hours=ALMATY_UTC_OFFSET)).normalize() \
        - pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    slots = panel.slots
    js = np.where((slots >= max(pd.Timestamp(start), day0)) & (slots < day0 + pd.Timedelta(days=1)))[0]
    if not len(js):
        return
    pos = pd.MultiIndex.from_frame(panel.units[["edge_id", "dir"]]).get_indexer(
        pd.MultiIndex.from_arrays([np.asarray(edge_ids), np.asarray(dirs)]))
    ok = pos >= 0
    k = ((slots[js] - pd.Timestamp(start)) // pd.Timedelta(hours=1)).astype(int) + 1 - k0
    good = (k >= 0) & (k < scores.shape[1])
    L[np.ix_(pos[ok], js[good])] = scores[ok][:, k[good]] / 100.0


def load_long_forecast(conn, panel, days=10):
    """What the map showed beyond the model horizons at each slot of the last `days` days: the
    3-week forecast made that Almaty morning. Units x slots, NaN where there was none. The "today"
    models (3-10 h) are served only if they beat it on the same test rows."""
    L = np.full(panel.S.shape, np.nan, dtype=np.float32)
    since = panel.slots[-1] - pd.Timedelta(days=days)
    for made_on, start in conn.execute("SELECT made_on, start_ts FROM forecast_long_run WHERE start_ts >= %s "
                                       "ORDER BY made_on", (since.to_pydatetime(),)).fetchall():
        rows = conn.execute("SELECT edge_id, dir, score[1:30] FROM forecast_long WHERE made_on = %s", (made_on,)).fetchall()
        if rows:
            fill_long(L, panel, start, [r[0] for r in rows], [r[1] for r in rows],
                      np.array([r[2] for r in rows], dtype=np.float32), 1)
    print(f"3-week forecast as shown on the map: {np.isfinite(L).any(0).sum()} slots")
    return L


def reg_metrics(y, p):
    return {"mae": round(float(mean_absolute_error(y, p)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 4),
            "r2": round(float(r2_score(y, p)), 4) if len(np.unique(y)) > 1 else None,
            "n": int(len(y))}


def cls_metrics(y, pred, proba=None):
    m = {"f1": round(float(f1_score(y, pred, zero_division=0)), 4),
         "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
         "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
         "positive_rate": round(float(np.mean(y)), 4)}
    if proba is not None and 0 < y.sum() < len(y):
        m["roc_auc"] = round(float(roc_auc_score(y, proba)), 4)
    return m


fallback = naive_forecast   # prediction without the model: now -> typical -> free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--days", type=float, help="use only the last N days")
    ap.add_argument("--max-train-rows", type=int, default=MAX_TRAIN_ROWS)
    ap.add_argument("--target", choices=[TARGET_RESIDUAL, TARGET_PROFILE, TARGET_ABSOLUTE], default=TARGET_RESIDUAL,
                    help="what the regressor learns: change vs naive (default), change vs typical "
                         "(residual_profile, for hours ahead) or the score itself")
    ap.add_argument("--objective", choices=OBJECTIVES, default=OBJECTIVE,
                    help="XGBoost regression objective (default: absolute error = optimises MAE)")
    ap.add_argument("--compare", action="store_true",
                    help="also train the previous setup on the same rows and report it (not saved)")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="model folder (models_v2/day for the 3-10 h 'today' models, --horizons 6 8 ... 20)")
    a = ap.parse_args()
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        if lo is None:
            raise SystemExit("no data in traffic_obs")
        if a.days:
            lo = max(lo, hi - timedelta(days=a.days))
        panel = load_matrix(conn, lo, hi, min_ok_share=GOOD_SLOT_SHARE)   # partial scrapes = missing
        long_fc = load_long_forecast(conn, panel) if max(a.horizons) > max(SHORT_HORIZONS) else None
    a.out.mkdir(parents=True, exist_ok=True)
    run(panel, a.horizons, a.max_train_rows, a.out, target=a.target, objective=a.objective, compare=a.compare,
        long_fc=long_fc)


def log_mlflow(report, report_path, feats, target, objective, max_train_rows):
    """One MLflow run per training (params, per-horizon metrics, report.json). Tracking store:
    MLFLOW_TRACKING_URI or file:data/v2/mlruns. Never fails the training."""
    try:
        import mlflow
    except ImportError:
        return
    try:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or (ROOT / "data" / "v2" / "mlruns").as_uri())
        long_h = any(int(h) > max(SHORT_HORIZONS) for h in report["horizons"])
        mlflow.set_experiment("almaty-traffic-day" if long_h else "almaty-traffic-short-term")
        with mlflow.start_run(run_name=report["trained_at"]):
            d = report["data"]
            mlflow.log_params({"target": target, "objective": objective, "features": len(feats),
                               "n_estimators_cap": REG_PARAMS["n_estimators"], "max_depth": REG_PARAMS["max_depth"],
                               "learning_rate": REG_PARAMS["learning_rate"], "max_train_rows": max_train_rows,
                               "data_from": d["from"], "data_to": d["to"], "active_units": d["active_units"],
                               "peak_hours": ",".join(map(str, report.get("peak_hours", []))),
                               "closure_features": report["closure_features"]["used"]})
            for h, r in report["horizons"].items():
                g, c, j, iv = r["regression"], r.get("classification") or {}, r.get("jam_lift") or {}, r.get("interval") or {}
                m = {"mae": g["xgboost"]["mae"], "mae_naive": g["naive_now"]["mae"], "r2": g["xgboost"]["r2"],
                     "mae_profile": g["time_profile"]["mae"], "best_iteration": g["best_iteration"]}
                if g.get("long_forecast"):
                    m.update(mae_long_forecast=g["long_forecast"]["mae"], mae_map_vs_long=g["long_forecast"]["mae_map_same_rows"])
                if c:
                    m.update(cls_f1=c["xgboost"]["f1"], cls_f1_naive=c["naive_now"]["f1"], cls_roc_auc=c["xgboost"].get("roc_auc"))
                if j:
                    m.update(map_jam_f1=j["test"]["final"]["jam_f1"], map_red_f1=j["test"]["final"]["red_f1"],
                             map_mae=j["test"]["final"]["mae"])
                if iv:
                    m.update(interval_coverage=iv["test"]["all"]["coverage"], interval_width=iv["test"]["all"]["mean_width"])
                    if iv["test"].get("jammed_now"):
                        m["interval_coverage_jammed_now"] = iv["test"]["jammed_now"]["coverage"]
                bc = r.get("bootstrap_95ci") or {}
                if bc:
                    m.update(gain_ci_low=bc["gain_vs_naive"][0], gain_ci_high=bc["gain_vs_naive"][1])
                mlflow.log_metrics({f"h{h}_{k}": float(v) for k, v in m.items() if v is not None})
            mlflow.log_artifact(str(report_path))
    except Exception as e:  # noqa: BLE001
        print(f"mlflow logging skipped: {type(e).__name__}: {e}")


def publish(stage, out):
    """Move the freshly trained files from `stage` into `out` one by one with os.replace
    (atomic per file; meta.json last) and drop model files of horizons not trained this
    time. predict_v2 runs every 30 min in parallel with training and must never read a
    half-written model or an old classifier left over from an earlier run."""
    # red classifiers first: a jam classifier whose lift names "source: red" finds its file in place
    new = sorted(stage.iterdir(), key=lambda f: (f.name == "meta.json", not f.name.startswith("xgb_red_")))
    for f in new:
        os.replace(f, out / f.name)
    names = {f.name for f in new}
    for f in out.glob("xgb_*_h*.json"):
        if f.name not in names:
            f.unlink()
    shutil.rmtree(stage, ignore_errors=True)


def long_compare(y, long_fc, served) -> dict:
    """What the map shows (model with lifts) vs the 3-week forecast it replaces, on the same rows."""
    jo = y >= CONGESTED
    return {"mae": round(float(mean_absolute_error(y, long_fc)), 4),
            "mae_map_same_rows": round(float(mean_absolute_error(y, served)), 4),
            "jam_f1": round(float(f1_score(jo, long_fc >= CONGESTED, zero_division=0)), 4),
            "jam_f1_map_same_rows": round(float(f1_score(jo, served >= CONGESTED, zero_division=0)), 4),
            "n": int(len(y))}


def map_metrics(y, score):
    """How the forecast looks on the map against what Yandex showed (same as /api/traffic summary)."""
    red_p, red_o = score >= RED, y >= RED
    jam_p, jam_o = score >= CONGESTED, y >= CONGESTED
    return {"mae": round(float(mean_absolute_error(y, score)), 4),
            "same_color": round(float(np.mean(color_level(score) == color_level(y))), 4),
            "red_forecast": round(float(red_p.mean()), 4), "red_observed": round(float(red_o.mean()), 4),
            "red_f1": round(float(f1_score(red_o, red_p, zero_division=0)), 4),
            "jam_forecast": round(float(jam_p.mean()), 4), "jam_observed": round(float(jam_o.mean()), 4),
            "jam_f1": round(float(f1_score(jam_o, jam_p, zero_division=0)), 4)}


KEEP_RED_P = [0.6, 0.5, 0.4, 0.3, 0.2, 0.0]
BOOTSTRAP_B = 1000


def bootstrap_ci(t, y, pred, naive, served, b=BOOTSTRAP_B, seed=0):
    """95% intervals by a block bootstrap over forecast moments (all segments of one snapshot move
    together, so rows are not independent): MAE of the model and of naive, the relative gain, and
    jam F1 of what the map shows vs naive. p = share of resamples where the model does not win."""
    df = pd.DataFrame({"t": t, "em": np.abs(pred - y), "en": np.abs(naive - y),
                       "tp": (served >= CONGESTED) & (y >= CONGESTED), "fp": (served >= CONGESTED) & (y < CONGESTED),
                       "fn": (served < CONGESTED) & (y >= CONGESTED),
                       "ntp": (naive >= CONGESTED) & (y >= CONGESTED), "nfp": (naive >= CONGESTED) & (y < CONGESTED),
                       "nfn": (naive < CONGESTED) & (y >= CONGESTED)})
    g = df.groupby("t").agg(n=("em", "size"), em=("em", "sum"), en=("en", "sum"), tp=("tp", "sum"), fp=("fp", "sum"),
                            fn=("fn", "sum"), ntp=("ntp", "sum"), nfp=("nfp", "sum"), nfn=("nfn", "sum")).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(b, len(g)))
    tot = g[idx].sum(1)                                   # [b, columns]
    n, em, en, tp, fp, fn, ntp, nfp, nfn = tot.T
    mae_m, mae_n = em / n, en / n
    gain = 1 - mae_m / mae_n
    f1m, f1n = 2 * tp / (2 * tp + fp + fn), 2 * ntp / (2 * ntp + nfp + nfn)
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    return {"resamples": b, "blocks": int(len(g)), "mae_model": ci(mae_m), "mae_naive": ci(mae_n),
            "gain_vs_naive": ci(gain), "p_no_gain": round(float(np.mean(gain <= 0)), 4),
            "jam_f1_map": ci(f1m), "jam_f1_naive": ci(f1n), "p_jam_f1_no_gain": round(float(np.mean(f1m <= f1n)), 4)}


def choose_keep_red(y_val, score_val, p_val, cur_val, plain_val):
    """Classifier threshold for "red now stays red" with the best red F1 on validation, at most +2%
    MAE vs the plain model and no more red than observed; None if no threshold helps."""
    base = map_metrics(y_val, score_val)
    best, best_f1 = None, base["red_f1"] + LIFT_MIN_RED_F1_GAIN
    for kp in KEEP_RED_P:
        m = map_metrics(y_val, keep_red(score_val, p_val, cur_val, kp))
        if (m["red_f1"] > best_f1 and m["mae"] <= plain_val["mae"] * (1 + LIFT_MAX_MAE_LOSS)
                and m["red_forecast"] <= m["red_observed"]):
            best, best_f1 = kp, m["red_f1"]
    return best


def _lift_note(j):
    if not j:
        return ""
    plain, lifted = j["test"]["plain"], j["test"]["final"]
    g = " ".join(f"{k}={v['threshold']}->{v['level']}{'' if v['serve'] else '(off)'}" for k, v in j["groups"].items())
    og = j["orange"].get("groups") or {}
    out = (f" | map: red lift={j['serve']} [{g}] orange={j['orange']['serve']}"
           f"{' ' + '/'.join(f'{k}={v}' for k, v in og.items()) if og else ''} keep_red={j['keep_red']['p'] if j['keep_red']['serve'] else 'off'}"
           f": jam F1 {plain['jam_f1']} -> {lifted['jam_f1']} (jams {plain['jam_forecast']} -> {lifted['jam_forecast']}, "
           f"observed {plain['jam_observed']}), colour {plain['same_color']} -> {lifted['same_color']}, "
           f"red {plain['red_forecast']} -> {lifted['red_forecast']} (observed {plain['red_observed']}), "
           f"red F1 {plain['red_f1']} -> {lifted['red_f1']}, MAE {plain['mae']} -> {lifted['mae']}")
    pk = j["test"].get("by_group", {}).get("peak")
    if pk:
        out += (f" | peak hours: red {pk['plain']['red_forecast']} -> {pk['lifted']['red_forecast']} "
                f"(observed {pk['plain']['red_observed']}), red F1 {pk['plain']['red_f1']} -> {pk['lifted']['red_f1']}")
    return out


def validation_cut(df: pd.DataFrame, panel, h: int, peak_hours: list[int]) -> int:
    """Row index where the validation tail starts (rows sorted by origin): the last VAL_SHARE of rows,
    stretched back if needed so that it holds the peak hours of the last VAL_PEAK_DAYS weekdays
    (a tail that falls on a weekend has none, and the peak jam lift could not be tuned). Never more
    than MAX_VAL_SHARE; still a contiguous tail strictly before the test period."""
    cut = int(len(df) * (1 - VAL_SHARE))
    if not peak_hours or not len(df):
        return cut
    loc = panel.slots[0] + pd.to_timedelta((df["t"].values.astype(np.int64) + h) * 30, unit="min") + pd.Timedelta(hours=5)
    pk = np.asarray(loc.day_of_week < 5) & np.isin(np.asarray(loc.hour), peak_hours)
    days = pd.DatetimeIndex(loc[pk].normalize()).unique().sort_values()
    if not len(days):
        return cut
    first = days[-min(VAL_PEAK_DAYS, len(days))]
    start = int(np.argmax(pk & np.asarray(loc.normalize() >= first)))
    return max(min(cut, start), int(len(df) * (1 - MAX_VAL_SHARE)))


def find_peak_hours(panel, active, upto) -> list[int]:
    """Weekday hours (Almaty) whose share of red segments in slots [0, upto) is >= PEAK_FACTOR x the
    weekday average — the rush hours, found in the training period only."""
    S = panel.S[active][:, :upto]
    obs, red = (~np.isnan(S)).sum(0), (S >= RED).sum(0)          # NaN >= RED is False
    loc = panel.slots[:upto] + pd.Timedelta(hours=5)
    hour, ok = np.asarray(loc.hour), np.asarray(loc.day_of_week < 5) & (obs > 0)
    if not ok.any() or red[ok].sum() == 0:
        return []
    usual = red[ok].sum() / obs[ok].sum()
    return [hh for hh in range(24)
            if (ok & (hour == hh)).any()
            and red[ok & (hour == hh)].sum() / obs[ok & (hour == hh)].sum() >= PEAK_FACTOR * usual]


def lift_acceptable(plain: dict, lifted: dict) -> bool:
    """The lift is worth it: red (jam) segments found clearly better at a small, bounded cost."""
    return (lifted["red_f1"] >= plain["red_f1"] + LIFT_MIN_RED_F1_GAIN
            and lifted["mae"] <= plain["mae"] * (1 + LIFT_MAX_MAE_LOSS)
            and lifted["same_color"] >= plain["same_color"] - LIFT_MAX_COLOR_LOSS)


def choose_jam_lift(y_val, score_val, p_val, thresholds=LIFT_THRESHOLDS):
    """(threshold, level) of jam_lift with the best red F1 on the validation tail among the
    acceptable ones (lift_acceptable, red share capped), or None."""
    plain = map_metrics(y_val, score_val)
    best, best_f1 = None, -1.0
    for t in thresholds:
        for level in LIFT_LEVELS:
            m = map_metrics(y_val, jam_lift(score_val, p_val, t, level))
            if (lift_acceptable(plain, m) and m["red_forecast"] <= LIFT_RED_RATE_CAP * m["red_observed"]
                    and m["red_f1"] > best_f1):
                best, best_f1 = (t, level), m["red_f1"]
    return best


def choose_orange(y_val, score_val, p_val, thr: float) -> float:
    """Orange-lift threshold for one group (peak / off-peak): the best validation jam F1 among the
    classifier's own F1 threshold and the higher ORANGE_THRESHOLDS that keep the jam share at most
    ORANGE_JAM_RATE_CAP x observed; if none does, simply the best jam F1 (a high threshold must not
    switch the jams off)."""
    cands = [thr] + [t for t in ORANGE_THRESHOLDS if t > thr]
    ms = [map_metrics(y_val, orange_lift(score_val, p_val, t)) for t in cands]
    ok = [i for i, m in enumerate(ms) if m["jam_forecast"] <= ORANGE_JAM_RATE_CAP * m["jam_observed"]]
    i = max(ok or range(len(cands)), key=lambda k: ms[k]["jam_f1"])
    return float(cands[i])


def fit_regressor(fit, val, target, objective=OBJECTIVE, feats=FEATURES):
    """XGBoost regressor on `target` (absolute score or change vs naive); early stopping on val."""
    reg = xgb.XGBRegressor(**REG_PARAMS, objective=objective)
    reg.fit(fit[feats], fit["y"] - target_base(fit, target),
            eval_set=[(val[feats], val["y"] - target_base(val, target))], verbose=False)
    # the target travels inside the model file: predict_v2 trusts it over meta.json, so a model
    # swapped in by a training that finishes while a forecast runs is still read correctly
    reg.get_booster().set_attr(target=target, objective=objective)
    return reg


QUANTILES = (0.05, 0.95)
INTERVAL_COVERAGE = 0.90


def fit_interval(fit, val, feats, peak_val=None, peak_hours=(), target=TARGET_RESIDUAL):
    """Quantile XGBoost for the 5% / 95% change vs the regressor's base (naive, or the typical value)
    + split-conformal offset from the validation tail (CQR): the interval [lo - qhat, hi + qhat]
    covers ~90% of validation targets by construction; the test coverage is reported honestly."""
    if target == TARGET_ABSOLUTE:
        target = TARGET_RESIDUAL
    qm = xgb.XGBRegressor(**dict(REG_PARAMS, objective="reg:quantileerror",
                                 quantile_alpha=np.array(QUANTILES)))
    qm.fit(fit[feats], fit["y"] - target_base(fit, target), eval_set=[(val[feats], val["y"] - target_base(val, target))],
           verbose=False)
    base = target_base(val, target)
    q = np.asarray(qm.predict(val[feats])).reshape(len(val), -1)
    y = val["y"].values
    err = np.maximum(base + q[:, 0] - y, y - base - q[:, -1])     # > 0 = target outside the raw band
    conf_q = lambda e: float(max(0.0, np.quantile(e, min(1.0, np.ceil((len(e) + 1) * INTERVAL_COVERAGE) / len(e)))))
    qhat = conf_q(err)
    # Mondrian conformal: one offset per group known at forecast time (level now x peak), so that
    # segments jammed now get ~90% coverage too (one global offset gave them 74-84% live)
    g = interval_group(val, peak_val if peak_val is not None else False)
    groups = {k: conf_q(err[g == k]) for k in np.unique(g) if (g == k).sum() >= 500}
    qm.get_booster().set_attr(conformal_qhat=str(qhat), target=target,
                              quantiles=json.dumps(list(QUANTILES)),
                              conformal_qhat_groups=json.dumps(groups),
                              conformal_peak_hours=json.dumps([int(x) for x in peak_hours]))
    return qm


def interval_metrics(y, lo, hi, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    if not m.any():
        return None
    inside = (y[m] >= lo[m] - 1e-6) & (y[m] <= hi[m] + 1e-6)
    return {"coverage": round(float(inside.mean()), 4), "mean_width": round(float((hi[m] - lo[m]).mean()), 3),
            "median_width": round(float(np.median(hi[m] - lo[m])), 3), "n": int(m.sum())}


def run(panel, horizons, max_train_rows=MAX_TRAIN_ROWS, out=OUT, target=TARGET_RESIDUAL, objective=OBJECTIVE,
        compare=False, long_fc=None):
    t0 = time.time()
    final, out = out, out / ".staging"           # write here, publish() at the end
    shutil.rmtree(out, ignore_errors=True)
    lo, hi = panel.slots[0], panel.slots[-1]
    S = panel.S
    T = S.shape[1]
    have = (~np.isnan(S)).any(0)
    print(f"panel: {S.shape[0]:,} units x {T} slots ({lo:%m-%d %H:%M} .. {hi:%m-%d %H:%M} UTC), "
          f"{have.sum()} slots with data")
    if have.sum() < MIN_SLOTS:
        raise SystemExit(f"only {have.sum()} slots with data — need at least {MIN_SLOTS}. Keep collecting.")
    small = T < 48                               # < 1 day: shorter warm-up, looser unit filter
    start = 1 if small else 5                    # first origin slot (lags before it are NaN anyway)

    split = int(T * (1 - TEST_SHARE))            # first test TARGET slot
    tr = S[:, :split]
    n_obs = (~np.isnan(tr)).sum(1)
    with np.errstate(invalid="ignore"):
        free_share = np.nansum(tr < FREE_BELOW, 1) / np.maximum(n_obs, 1)
    min_obs = min(MIN_UNIT_OBS, max(2, int(0.6 * have[:split].sum())))
    active = (n_obs >= min_obs) & (free_share < INACTIVE_FREE_SHARE)
    print(f"active units (train period): {active.sum():,} / {len(active):,}")

    hist = slot_stats(S, panel.slots)
    # closure features only when the train period holds enough closures to learn from
    n_cl = closures_in(panel, range(split))
    base_feats = features_for(horizons)          # short-term or "today" model set
    feats = base_feats + CLOSURE_FEATURES if n_cl >= MIN_CLOSURES_FOR_FEATURE else list(base_feats)
    peak_hours = find_peak_hours(panel, active, split)
    print(f"peak hours (Almaty, weekdays): {peak_hours}")
    print(f"{len(base_feats)} features; closures active in the train period: {n_cl} -> closure features "
          + ("ON" if feats != base_feats else f"off (need >= {MIN_CLOSURES_FOR_FEATURE})"))
    out.mkdir(parents=True, exist_ok=True)
    report = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "data": {"from": lo.isoformat(), "to": hi.isoformat(), "slots": int(T),
                       "slots_with_data": int(have.sum()), "units": int(S.shape[0]),
                       "active_units": int(active.sum()), "test_from": str(panel.slots[split]),
                       "hours_covered": round(float(have.sum()) / 2, 1), "min_unit_obs": int(min_obs),
                       "small_data": bool(have.sum() < 48 * 7)},
              "congested_score": CONGESTED, "target": target, "objective": objective,
              "peak_hours": peak_hours,
              "closure_features": {"used": feats != base_feats, "closures_in_train": n_cl,
                                   "min_closures": MIN_CLOSURES_FOR_FEATURE},
              "horizons": {}}

    for h in horizons:
        th = time.time()
        tr_orig = np.arange(start, split - h)
        te_orig = np.arange(max(start, split - h), T - h)
        if len(tr_orig) < (2 if small else 4) or len(te_orig) < 1:
            print(f"h={h}: not enough slots, skip")
            continue
        est = active.sum() * len(tr_orig) * have.mean()
        frac = min(1.0, max_train_rows / max(est, 1))
        train = build_rows(panel, h, tr_orig, hist=hist, unit_mask=active, frac=frac, seed=h)
        test = build_rows(panel, h, te_orig, hist=hist, unit_mask=active)
        if len(train) < 1000 or len(test) < 100:
            print(f"h={h}: too few rows (train {len(train)}, test {len(test)}), skip")
            continue
        train = train.sort_values("t", kind="stable")
        cut = validation_cut(train, panel, h, peak_hours)
        fit, val = train.iloc[:cut], train.iloc[cut:]

        def is_peak(df):
            tts = panel.slots[0] + pd.to_timedelta((df["t"].values.astype(np.int64) + h) * 30, unit="min")
            loc = tts + pd.Timedelta(hours=5)
            return np.asarray(loc.day_of_week < 5) & np.isin(np.asarray(loc.hour), peak_hours)
        pk_val, pk_test = is_peak(val), is_peak(test)

        reg = fit_regressor(fit, val, target, objective, feats)
        pred = model_score(reg, test, feats, target)
        pred_val = model_score(reg, val, feats, target)

        ycls_fit, ycls_val = (fit["y"] >= CONGESTED).astype(int), (val["y"] >= CONGESTED).astype(int)
        vfrom = panel.slots[0] + pd.Timedelta(minutes=30 * (int(val["t"].iloc[0]) + h)) if len(val) else None
        res_h = {"rows": {"train": len(fit), "val": len(val), "test": len(test), "sample_frac": round(frac, 3),
                          "val_from": vfrom.isoformat() if vfrom is not None else None}}
        y = test["y"].values
        naive = fallback(test)
        prof = test["slot_hist_mean"].fillna(test["cur"]).fillna(FREE).values
        cong = y >= CONGESTED
        res_h["regression"] = {
            "xgboost": reg_metrics(y, pred), "naive_now": reg_metrics(y, naive),
            "time_profile": reg_metrics(y, prof),
            "on_congested_targets": {"xgboost": reg_metrics(y[cong], pred[cong]),
                                     "naive_now": reg_metrics(y[cong], naive[cong])} if cong.sum() >= 20 else None,
            "best_iteration": int(reg.best_iteration)}
        if compare:                                  # same rows, other setups; reported only
            variants = {f"{target}/{objective}": res_h["regression"]["xgboost"]}
            for tg, ob in (PREVIOUS_SETUP, (TARGET_RESIDUAL, "reg:squarederror")):
                if (tg, ob) != (target, objective):
                    alt = fit_regressor(fit, val, tg, ob, feats)
                    variants[f"{tg}/{ob}"] = reg_metrics(y, model_score(alt, test, feats, tg))
            res_h["regression"]["variants"] = variants

        served_test = pred                        # what the map shows (the chain below may replace it)
        if ycls_fit.sum() >= 20 and ycls_val.sum() >= 5:
            cls = xgb.XGBClassifier(**CLS_PARAMS)
            cls.fit(fit[feats], ycls_fit, eval_set=[(val[feats], ycls_val)], verbose=False)
            pv = cls.predict_proba(val[feats])[:, 1]
            grid = np.arange(0.1, 0.91, 0.025)
            thr = float(grid[np.argmax([f1_score(ycls_val, pv >= g, zero_division=0) for g in grid])])
            pt = cls.predict_proba(test[feats])[:, 1]
            res_h["classification"] = {"threshold": round(thr, 3),
                                       "xgboost": cls_metrics(cong.astype(int), pt >= thr, pt),
                                       "naive_now": cls_metrics(cong.astype(int), naive >= CONGESTED)}
            yv = val["y"].values
            # red classifier (y >= RED): red is a narrower target than "jam"; the red steps below take
            # whichever of the two classifiers finds red better on validation
            sources, red_cls = {"jam": (pv, pt)}, None
            yr_fit, yr_val = (fit["y"] >= RED).astype(int), (yv >= RED).astype(int)
            if yr_fit.sum() >= 20 and yr_val.sum() >= 5:
                red_cls = xgb.XGBClassifier(**CLS_PARAMS)
                red_cls.fit(fit[feats], yr_fit, eval_set=[(val[feats], yr_val)], verbose=False)
                prv, prt = red_cls.predict_proba(val[feats])[:, 1], red_cls.predict_proba(test[feats])[:, 1]
                sources["red"] = (prv, prt)
                rthr = float(grid[np.argmax([f1_score(yr_val, prv >= g, zero_division=0) for g in grid])])
                res_h["red_classification"] = {"threshold": round(rthr, 3),
                                               "xgboost": cls_metrics((y >= RED).astype(int), prt >= rthr, prt),
                                               "naive_now": cls_metrics((y >= RED).astype(int), naive >= RED)}
            # How the score is shown on the map — a chain of three steps on top of the median
            # regressor (which is cautious with jams). Each step is kept only if it improves its own
            # metric on the TEST rows at a bounded MAE cost (all chosen on validation):
            #   1. red lift: classifier sure -> red; separate settings for peak hours and the rest
            #   2. orange lift: classifier says "jam" (p >= its F1 threshold) -> at least orange
            #   3. keep red: red now and classifier at least `keep_red_p` sure -> stays red
            plain, plain_v = map_metrics(y, pred), map_metrics(yv, pred_val)
            naive_mae = res_h["regression"]["naive_now"]["mae"]
            lifted_score, lifted_val, groups, by_group = pred.copy(), pred_val.copy(), {}, {}
            for g, mv, mt in (("peak", pk_val, pk_test), ("offpeak", ~pk_val, ~pk_test)):
                info = {"threshold": None, "level": None, "source": None, "serve": False}
                best = None                       # (validation red F1, source, (threshold, level))
                if mv.sum() >= 1000 and mt.sum() >= 1000:
                    for src, (sv, _) in sources.items():
                        lift = choose_jam_lift(yv[mv], pred_val[mv], sv[mv],
                                               RED_LIFT_THRESHOLDS if src == "red" else LIFT_THRESHOLDS)
                        if lift:
                            f = map_metrics(yv[mv], jam_lift(pred_val[mv], sv[mv], *lift))["red_f1"]
                            if best is None or f > best[0]:
                                best = (f, src, lift)
                if best:
                    _, src, (t, level) = best
                    sv, st = sources[src]
                    g_plain, g_lift = map_metrics(y[mt], pred[mt]), map_metrics(y[mt], jam_lift(pred[mt], st[mt], t, level))
                    info.update(threshold=t, level=level, source=src, serve=bool(lift_acceptable(g_plain, g_lift)))
                    by_group[g] = {"plain": g_plain, "lifted": g_lift, "rows": int(mt.sum())}
                    if info["serve"]:
                        lifted_score[mt] = jam_lift(pred[mt], st[mt], t, level)
                        lifted_val[mv] = jam_lift(pred_val[mv], sv[mv], t, level)
                groups[g] = info
            lifted = map_metrics(y, lifted_score)
            serve = (any(v["serve"] for v in groups.values()) and lifted["mae"] < naive_mae
                     and lifted["mae"] <= plain["mae"] * (1 + LIFT_MAX_MAE_LOSS)
                     and lifted["same_color"] >= plain["same_color"] - LIFT_MAX_COLOR_LOSS)
            if not serve:
                lifted, lifted_score, lifted_val = plain, pred.copy(), pred_val.copy()
            # 2. orange lift: threshold per group (peak / off-peak), chosen on validation
            othr, o_test, o_val = {}, lifted_score.copy(), lifted_val.copy()
            for g, mv, mt in (("peak", pk_val, pk_test), ("offpeak", ~pk_val, ~pk_test)):
                othr[g] = choose_orange(yv[mv], lifted_val[mv], pv[mv], thr) if mv.sum() >= 1000 else thr
                o_test[mt] = orange_lift(lifted_score[mt], pt[mt], othr[g])
                o_val[mv] = orange_lift(lifted_val[mv], pv[mv], othr[g])
            orange = map_metrics(y, o_test)
            orange_ok = (orange["jam_f1"] >= lifted["jam_f1"] + LIFT_MIN_RED_F1_GAIN and orange["mae"] < naive_mae
                         and orange["mae"] <= plain["mae"] * (1 + LIFT_MAX_MAE_LOSS + 0.01))
            if not orange_ok:
                o_test, o_val, orange = lifted_score, lifted_val, lifted
            # 3. keep red: threshold on the classifier (the one better on validation) chosen on validation
            kp, ksrc, kbest = None, None, -1.0
            for src, (sv, _) in sources.items():
                p_ = choose_keep_red(yv, o_val, sv, val["cur"].values, plain_v)
                if p_ is not None:
                    f = map_metrics(yv, keep_red(o_val, sv, val["cur"].values, p_))["red_f1"]
                    if f > kbest:
                        kp, ksrc, kbest = p_, src, f
            kt = sources[ksrc][1] if ksrc else pt
            kr = map_metrics(y, keep_red(o_test, kt, test["cur"].values, kp)) if kp is not None else orange
            keep_ok = (kp is not None and kr["red_f1"] >= orange["red_f1"] + LIFT_MIN_RED_F1_GAIN
                       and kr["mae"] < naive_mae and kr["mae"] <= plain["mae"] * (1 + LIFT_MAX_MAE_LOSS + 0.01))
            served_m = kr if keep_ok else orange
            served_test = keep_red(o_test, kt, test["cur"].values, kp) if keep_ok else o_test
            res_h["jam_lift"] = {"peak_hours": peak_hours, "groups": groups, "serve": bool(serve),
                                 "orange": {"threshold": thr, "groups": othr, "serve": bool(orange_ok)},
                                 "keep_red": {"p": kp, "source": ksrc, "serve": bool(keep_ok)},
                                 "test": {"plain": plain, "lifted": lifted, "orange": orange, "keep_red": kr,
                                          "final": served_m, "naive_now": map_metrics(y, naive), "by_group": by_group,
                                          # what the map shows, peak vs the rest (jam share vs observed)
                                          "final_by_group": {g: map_metrics(y[mt], served_test[mt])
                                                             for g, mt in (("peak", pk_test), ("offpeak", ~pk_test))
                                                             if mt.sum() >= 1000}}}
            used_red = (serve and any(v["serve"] and v["source"] == "red" for v in groups.values())
                        or keep_ok and ksrc == "red")
            if serve or orange_ok or keep_ok:   # travels with the classifier file (race-free, like the target)
                cls.get_booster().set_attr(jam_lift=json.dumps({
                    "peak_hours": peak_hours,
                    **{g: ({"threshold": v["threshold"], "level": v["level"], "source": v["source"]}
                           if serve and v["serve"] else None) for g, v in groups.items()},
                    "orange_threshold": thr if orange_ok else None,
                    "orange_thresholds": othr if orange_ok else None,
                    "keep_red_p": kp if keep_ok else None,
                    "keep_red_source": ksrc if keep_ok else None}))
            if used_red:                          # before the jam classifier that names it: a forecast never
                red_cls.save_model(out / f"xgb_red_h{h}.json")   # sees "source: red" without the file
            cls.save_model(out / f"xgb_cls_h{h}.json")
        else:
            res_h["classification"] = None
            print(f"h={h}: too few congested examples for a classifier")

        res_h["bootstrap_95ci"] = bootstrap_ci(test["t"].values, y, pred, naive, served_test)
        if long_fc is not None:                  # beyond 2 h the map otherwise shows the 3-week forecast
            lf = long_fc[test["unit"].values, test["t"].values + h]
            m = np.isfinite(lf)
            if m.sum() >= 1000:
                res_h["regression"]["long_forecast"] = long_compare(y[m], lf[m], served_test[m])
                # weekdays and weekends / holidays apart: the model may win on one and lose on the
                # other (live 06-07.12: lost on Sunday, -8..-17% MAE on Monday); predict_v2 serves
                # it per day type of the target
                tj = test["t"].values.astype(np.int64) + h
                uj = np.unique(tj)
                kinds = np.array([day_type(panel.slots[0] + SLOT * int(j)) for j in uj])[np.searchsorted(uj, tj)]
                res_h["regression"]["long_forecast"]["by_day_type"] = {
                    k: long_compare(y[mk], lf[mk], served_test[mk])
                    for k in ("weekday", "weekend") for mk in [m & (kinds == k)] if mk.sum() >= 1000}

        # 90% prediction interval (quantile model + conformal offset); served if test coverage is sane
        qm = fit_interval(fit, val, feats, pk_val, peak_hours, target)
        lo, hi = interval_bounds(qm, test, feats, peak=pk_test)
        res_h["interval"] = {"target_coverage": INTERVAL_COVERAGE, "quantiles": list(QUANTILES),
                             "conformal_qhat": round(float(qm.get_booster().attr("conformal_qhat")), 4),
                             "test": {"all": interval_metrics(y, lo, hi),
                                      "congested_targets": interval_metrics(y, lo, hi, cong),
                                      "changed_targets": interval_metrics(y, lo, hi, np.abs(y - naive) >= 0.5),
                                      "jammed_now": interval_metrics(y, lo, hi, naive >= 5.5),
                                      "peak": interval_metrics(y, lo, hi, pk_test)},
                             "groups_qhat": json.loads(qm.get_booster().attr("conformal_qhat_groups"))}
        cov = res_h["interval"]["test"]["all"]["coverage"]
        res_h["interval"]["serve"] = bool(0.85 <= cov <= 0.97)
        if res_h["interval"]["serve"]:
            qm.save_model(out / f"xgb_q_h{h}.json")

        imp = pd.Series(reg.get_booster().get_score(importance_type="gain")).reindex(feats).fillna(0)
        res_h["feature_gain_share"] = (imp / imp.sum()).round(4).sort_values(ascending=False).head(12).to_dict()
        reg.save_model(out / f"xgb_reg_h{h}.json")
        report["horizons"][str(h)] = res_h
        r = res_h["regression"]
        c = res_h["classification"]
        print(f"h={h} ({30 * h} min): MAE xgb {r['xgboost']['mae']} vs naive {r['naive_now']['mae']} "
              f"vs profile {r['time_profile']['mae']}"
              + (lambda lf: f" | map {lf['mae_map_same_rows']} vs 3-week forecast {lf['mae']} (jam F1 "
                 f"{lf['jam_f1_map_same_rows']} vs {lf['jam_f1']}) on {lf['n']:,} rows" if lf else "")(r.get("long_forecast"))
              + f" | R2 {r['xgboost']['r2']} vs {r['naive_now']['r2']}"
              + (f" | F1 {c['xgboost']['f1']} vs naive {c['naive_now']['f1']} (thr {c['threshold']})" if c else "")
              + ("".join(f" | {k}: MAE {v['mae']}" for k, v in r["variants"].items()) if compare else "")
              + _lift_note(res_h.get("jam_lift"))
              + (lambda bc: f" | 95% CI gain vs naive {bc['gain_vs_naive']} (p={bc['p_no_gain']})")(res_h["bootstrap_95ci"])
              + (lambda iv: f" | 90% interval: coverage {iv['test']['all']['coverage']}, mean width "
                 f"{iv['test']['all']['mean_width']} (changed targets: {(iv['test']['changed_targets'] or {}).get('coverage')})"
                 f" serve={iv['serve']}")(res_h["interval"])
              + f" | {time.time() - th:.0f}s")

    units = panel.units[["edge_id", "dir"]].assign(active=active)
    units.to_csv(out / "active_units.csv", index=False)
    json.dump({"features": feats, "congested_score": CONGESTED, "free_score": FREE, "target": target, "objective": objective,
               "thresholds": {h: v["classification"]["threshold"]
                              for h, v in report["horizons"].items() if v.get("classification")},
               "horizons": [int(h) for h in report["horizons"]]},
              open(out / "meta.json", "w"), indent=2)
    json.dump(report, open(out / "report.json", "w"), indent=2, ensure_ascii=False)
    log_mlflow(report, out / "report.json", feats, target, objective, max_train_rows)
    publish(out, final)
    print(f"saved to {final} in {time.time() - t0:.0f}s")
    return report


if __name__ == "__main__":
    main()
