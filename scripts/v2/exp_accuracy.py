"""
Accuracy round (2026-12-09): which new features / models make the forecast more accurate.

Same out-of-time split as train_v2 (last 20% of slots = test, validation tail before it) and the
same row sample for every variant, so differences come from the features / models only.

Candidate feature groups — all known at the forecast origin t; "typical" values use previous days only:
  anom    how unusual the road is NOW: hist_now (typical value at t), dev_now = cur - hist_now,
          dev_mean_6 (mean deviation over the last 3 h), nb_dev (neighbours' deviation),
          prof_delta = typical(target) - typical(now)
  city    how unusual the whole city / the ~2 km area is now: city_dev, city_dev_lag2, area_dev
  jamfreq how often the target slot was orange+ / red on previous days and how much it varies:
          slot_jam_share, slot_red_share, slot_hist_std
  trend   longer trend: diff_3 = cur - lag_3, roll_mean_12 / roll_max_12 (last 6 h)
  dow     the same weekday 1-3 weeks ago: dow_hist_mean
Models per variant: regressor (absolute error), jam classifier (>= 5.5) and a red classifier
(>= 6.5, new). Map score = regressor, raised to orange where p_jam >= its F1 threshold and to red
where the red classifier (or, as now, the jam classifier) is sure; thresholds tuned on validation.

    docker compose --profile server run --rm --no-deps -T -v $PWD/data/v2/exp9:/app/exp collector \
        env PYTHONPATH=/app/scripts/v2 python /app/exp/exp_accuracy.py --horizons 1 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import average_precision_score, mean_absolute_error

from db import connect
from features_v2 import (CLOSURE_FEATURES, FEATURES, FREE, GOOD_SLOT_SHARE, PER_DAY, SHORT_HORIZONS,
                         TARGET_PROFILE, TARGET_RESIDUAL, _slot_hist, build_rows, closures_in, load_matrix,
                         naive_forecast, orange_lift, target_base)
from train_v2 import (CLS_PARAMS, CONGESTED, FREE_BELOW, INACTIVE_FREE_SHARE, MIN_CLOSURES_FOR_FEATURE,
                      MIN_UNIT_OBS, RED, REG_PARAMS, TEST_SHARE, find_peak_hours, map_metrics, validation_cut)

warnings.filterwarnings("ignore", category=RuntimeWarning)

GROUPS = {
    "anom": ["hist_now", "dev_now", "dev_mean_6", "nb_dev", "prof_delta"],
    "city": ["city_dev", "city_dev_lag2", "area_dev"],
    "jamfreq": ["slot_jam_share", "slot_red_share", "slot_hist_std"],
    "trend": ["diff_3", "roll_mean_12", "roll_max_12"],
    "dow": ["dow_hist_mean"],
}
N_JOBS = int(os.environ.get("EXP_JOBS", "24"))     # shared server: leave cores for the collector
CELL_LAT, CELL_LON = 0.02, 0.025                   # ~2.2 x 2.1 km cells in Almaty


def aux_arrays(p, hm):
    """Per (unit, slot) arrays the new features are read from (computed once per panel)."""
    S = p.S
    D = (S - hm).astype(np.float32)                        # deviation from the typical value
    m = ~np.isnan(D)
    D0, mf = np.where(m, D, 0).astype(np.float32), m.astype(np.float32)
    s, c = p.adj @ D0, p.adj @ mf
    nb_dev = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)
    cnt = mf.sum(0)
    city = np.where(cnt > 0, D0.sum(0) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    lat, lon = p.units["lat"].values.astype(float), p.units["lon"].values.astype(float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    code = np.floor(lat[ok] / CELL_LAT).astype(np.int64) * 100_000 + np.floor(lon[ok] / CELL_LON).astype(np.int64)
    _, inv = np.unique(code, return_inverse=True)
    cell = np.full(len(lat), -1, np.int64)
    cell[ok] = inv
    C = sp.csr_matrix((np.ones(ok.sum(), np.float32), (inv, np.flatnonzero(ok))), shape=(inv.max() + 1, len(lat)))
    a, ac = C @ D0, C @ mf
    area = np.where(ac > 0, a / np.maximum(ac, 1), np.nan).astype(np.float32)
    jam, _ = _slot_hist(np.where(np.isnan(S), np.nan, S >= CONGESTED).astype(np.float32), p.slots)
    red, _ = _slot_hist(np.where(np.isnan(S), np.nan, S >= RED).astype(np.float32), p.slots)
    sq, _ = _slot_hist(S * S, p.slots)
    std = np.sqrt(np.maximum(sq - hm * hm, 0)).astype(np.float32)
    return {"D": D, "nb_dev": nb_dev, "city": city, "cell": cell, "area": area, "jam": jam, "red": red, "std": std}


def _at(M, r, c):
    out = np.full(len(r), np.nan, np.float32)
    ok = (c >= 0) & (c < M.shape[1])
    out[ok] = M[r[ok], c[ok]]
    return out


def add_extra(df, p, h, hm, aux):
    u, t = df["unit"].values.astype(np.int64), df["t"].values.astype(np.int64)
    tg = t + h
    S, D = p.S, aux["D"]
    df["hist_now"] = _at(hm, u, t)
    df["dev_now"] = _at(D, u, t)
    df["dev_mean_6"] = np.nanmean(np.stack([_at(D, u, t - k) for k in range(6)], 1), 1)
    df["nb_dev"] = _at(aux["nb_dev"], u, t)
    df["prof_delta"] = _at(hm, u, tg) - df["hist_now"].values
    city = aux["city"]
    df["city_dev"] = city[t]
    df["city_dev_lag2"] = np.where(t >= 2, city[np.maximum(t - 2, 0)], np.nan)
    cell = aux["cell"][u]
    area = np.full(len(u), np.nan, np.float32)
    okc = cell >= 0
    area[okc] = aux["area"][cell[okc], t[okc]]
    df["area_dev"] = area
    df["slot_jam_share"] = _at(aux["jam"], u, tg)
    df["slot_red_share"] = _at(aux["red"], u, tg)
    df["slot_hist_std"] = _at(aux["std"], u, tg)
    df["diff_3"] = df["cur"].values - df["lag_3"].values
    W = np.stack([_at(S, u, t - k) for k in range(12)], 1)
    df["roll_mean_12"], df["roll_max_12"] = np.nanmean(W, 1), np.nanmax(W, 1)
    df["dow_hist_mean"] = np.nanmean(np.stack([_at(S, u, tg - 7 * PER_DAY * k) for k in (1, 2, 3)], 1), 1)
    return df


def f1(y, pred):
    tp, fp, fn = np.sum(pred & y), np.sum(pred & ~y), np.sum(~pred & y)
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def best_thr(y, p, grid=np.arange(0.05, 0.951, 0.025)):
    f = [f1(y, p >= g) for g in grid]
    i = int(np.argmax(f))
    return float(round(grid[i], 3))


def feats_of(variant, base):
    if variant == "base":
        return list(base)
    if variant == "all":
        return list(base) + [f for g in GROUPS.values() for f in g]
    if variant.startswith("all-"):
        drop = set(variant[4:].split("-"))
        return list(base) + [f for g, fs in GROUPS.items() if g not in drop for f in fs]
    return list(base) + [f for g in variant.split("+") for f in GROUPS[g]]


def evaluate(fit, val, test, feats, target, wk, params):
    t0 = time.time()
    P = dict(REG_PARAMS, n_jobs=N_JOBS, **params)
    reg = xgb.XGBRegressor(**P, objective="reg:absoluteerror")
    bf, bv, bt = (target_base(d, target) for d in (fit, val, test))
    reg.fit(fit[feats], fit["y"] - bf, eval_set=[(val[feats], val["y"] - bv)], verbose=False)
    pred = np.clip(bt + reg.predict(test[feats]), FREE, 9.5)
    yv, y = val["y"].values, test["y"].values
    probs = {}
    for name, lvl in (("jam", CONGESTED), ("red", RED)):
        cls = xgb.XGBClassifier(**dict(CLS_PARAMS, n_jobs=N_JOBS, **params))
        cls.fit(fit[feats], (fit["y"] >= lvl).astype(int), eval_set=[(val[feats], (yv >= lvl).astype(int))],
                verbose=False)
        probs[name] = (cls.predict_proba(val[feats])[:, 1], cls.predict_proba(test[feats])[:, 1])
    (pjv, pjt), (prv, prt) = probs["jam"], probs["red"]
    jv, rv, jt, rt = yv >= CONGESTED, yv >= RED, y >= CONGESTED, y >= RED
    thr_j, thr_r, thr_rj = best_thr(jv, pjv), best_thr(rv, prv), best_thr(rv, pjv)
    s_or = orange_lift(pred, pjt, thr_j)
    s_red = np.where(prt >= thr_r, np.maximum(s_or, RED), s_or)          # red from the red classifier
    s_redj = np.where(pjt >= thr_rj, np.maximum(s_or, RED), s_or)        # red from the jam classifier
    imp = pd.Series(reg.get_booster().get_score(importance_type="gain")).reindex(feats).fillna(0)
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 4), "best_it": int(reg.best_iteration),
        "ap_jam": round(float(average_precision_score(jt, pjt)), 4),
        "ap_red": round(float(average_precision_score(rt, prt)), 4),
        "ap_red_by_jamcls": round(float(average_precision_score(rt, pjt)), 4),
        "f1_jam": round(f1(jt, pjt >= thr_j), 4), "f1_red": round(f1(rt, prt >= thr_r), 4),
        "f1_red_by_jamcls": round(f1(rt, pjt >= thr_rj), 4),
        "thr": {"jam": thr_j, "red": thr_r, "red_by_jamcls": thr_rj},
        "map_plain": map_metrics(y, pred), "map_red_cls": map_metrics(y, s_red),
        "map_red_by_jamcls": map_metrics(y, s_redj),
        "map_red_cls_weekday": map_metrics(y[wk], s_red[wk]),
        "top_gain": (imp / imp.sum()).round(4).sort_values(ascending=False).head(15).to_dict(),
        "secs": round(time.time() - t0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--variants", nargs="+", default=["base", "anom", "city", "jamfreq", "trend", "dow", "all"])
    ap.add_argument("--max-train-rows", type=int, default=4_000_000)
    ap.add_argument("--end", default="2026-12-09T18:00:00+00:00", help="fixed data end (UTC) for repeatable runs")
    ap.add_argument("--days", type=float, default=28)
    ap.add_argument("--params", nargs="+", default=["{}"],
                    help='XGBoost overrides as JSON, one run of all variants per set, e.g. {} {"max_depth": 10}')
    ap.add_argument("--out", type=Path, default=Path("/app/exp"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    param_sets = [json.loads(x) for x in a.params]
    end = datetime.fromisoformat(a.end)
    t0 = time.time()
    with connect() as conn:
        lo = conn.execute("SELECT min(ts) FROM traffic_obs").fetchone()[0]
        panel = load_matrix(conn, max(lo, end - timedelta(days=a.days)), end, min_ok_share=GOOD_SLOT_SHARE)
    S = panel.S
    T = S.shape[1]
    hm, hn = _slot_hist(S, panel.slots)
    aux = aux_arrays(panel, hm)
    print(f"panel {S.shape[0]:,} x {T} slots ({panel.slots[0]:%m-%d %H:%M} .. {panel.slots[-1]:%m-%d %H:%M}), "
          f"aux in {time.time() - t0:.0f}s", flush=True)
    split = int(T * (1 - TEST_SHARE))
    tr = S[:, :split]
    have = (~np.isnan(S)).any(0)
    n_obs = (~np.isnan(tr)).sum(1)
    free_share = np.nansum(tr < FREE_BELOW, 1) / np.maximum(n_obs, 1)
    active = (n_obs >= MIN_UNIT_OBS) & (free_share < INACTIVE_FREE_SHARE)
    base = FEATURES + CLOSURE_FEATURES if closures_in(panel, range(split)) >= MIN_CLOSURES_FOR_FEATURE else list(FEATURES)
    peak_hours = find_peak_hours(panel, active, split)
    print(f"test from {panel.slots[split]}, active {active.sum():,}, base features {len(base)}, peak {peak_hours}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / f"results{a.tag}.jsonl"

    for h in a.horizons:
        th = time.time()
        target = TARGET_PROFILE if h > max(SHORT_HORIZONS) else TARGET_RESIDUAL
        tr_orig, te_orig = np.arange(5, split - h), np.arange(split - h, T - h)
        frac = min(1.0, a.max_train_rows / max(active.sum() * len(tr_orig) * have.mean(), 1))
        train = build_rows(panel, h, tr_orig, hist=(hm, hn), unit_mask=active, frac=frac, seed=h)
        test = build_rows(panel, h, te_orig, hist=(hm, hn), unit_mask=active)
        train, test = add_extra(train, panel, h, hm, aux), add_extra(test, panel, h, hm, aux)
        train = train.sort_values("t", kind="stable")
        cut = validation_cut(train, panel, h, peak_hours)
        fit, val = train.iloc[:cut], train.iloc[cut:]
        y = test["y"].values
        loc = panel.slots[0] + pd.to_timedelta((test["t"].values.astype(np.int64) + h) * 30, unit="min") + pd.Timedelta(hours=5)
        wk = np.asarray(loc.day_of_week < 5)
        naive = naive_forecast(test)
        ref = {"h": h, "variant": "naive", "target": target, "rows": {"fit": len(fit), "val": len(val), "test": len(test)},
               "mae": round(float(mean_absolute_error(y, naive)), 4), "map": map_metrics(y, naive),
               "map_weekday": map_metrics(y[wk], naive[wk]), "tag": a.tag}
        with open(log, "a") as fh:
            fh.write(json.dumps(ref) + "\n")
        print(f"h={h} rows fit {len(fit):,} val {len(val):,} test {len(test):,} ({time.time() - th:.0f}s) | naive: "
              f"MAE {ref['mae']} jam F1 {ref['map']['jam_f1']} red F1 {ref['map']['red_f1']} | weekday jam F1 "
              f"{ref['map_weekday']['jam_f1']} red F1 {ref['map_weekday']['red_f1']}", flush=True)
        for params, v in ((ps, v) for ps in param_sets for v in a.variants):
            feats = feats_of(v, base)
            r = evaluate(fit, val, test, feats, target, wk, params)
            r.update(h=h, variant=v, target=target, n_features=len(feats), tag=a.tag, params=params)
            with open(log, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            m, mw = r["map_red_cls"], r["map_red_cls_weekday"]
            print(f"h={h} {v + (json.dumps(params) if params else ''):14s} MAE {r['mae']:.4f} | jam F1 {r['f1_jam']:.4f} AP {r['ap_jam']:.4f} | red F1 "
                  f"{r['f1_red']:.4f} (by jam cls {r['f1_red_by_jamcls']:.4f}) AP {r['ap_red']:.4f} | map MAE {m['mae']} "
                  f"jam F1 {m['jam_f1']} red F1 {m['red_f1']} (red by jam cls: {r['map_red_by_jamcls']['red_f1']}) | "
                  f"weekday jam F1 {mw['jam_f1']} red F1 {mw['red_f1']} | it {r['best_it']} {r['secs']}s", flush=True)
        del train, test, fit, val


if __name__ == "__main__":
    main()
