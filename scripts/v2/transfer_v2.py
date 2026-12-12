"""
Another city's short-term models on this city's data (env CITY). A city that has just started
collecting (Astana, since 10.12) has too little history for a model of its own, but what the
short-term models mostly use — a jam now, its neighbours, the last hours' trend -> the next 30 min
to 2 h — works the same way in any city. This checks the source models (Almaty's models_v2) on
all of this city's data, none of which they have seen, and writes this city's model folder for
predict_v2 with the same rules as training:
  * per horizon the regressor is served only where it beat "as now" here (report.json, read by
    predict_v2.choose);
  * the jam classifier (the map's red / orange steps, tuned in the source city) only where the
    map it draws beats "as now" and is no worse than the plain regressor here;
  * the 90% interval only where it still covers ~90% of this city's scores.
`active_units.csv` (segments that are not always free) is this city's own.

Run by run_scrape.sh when TRANSFER_FROM is set: at once while the city has no model, then once a
day after the source city's nightly retraining.

    CITY=astana python transfer_v2.py --src /app/models_src            # -> models_v2 of this city
    CITY=astana python transfer_v2.py --src /app/models_src --dry-run  # evaluation only, prints it
    CITY=astana python transfer_v2.py --src /app/models_src --dry-run --blank lat lon
        # the same models with the source city's coordinates hidden (lat / lon of another city
        # land outside every split the model learned)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from city import CITIES, CITY
from common import ROOT
from db import connect
from features_v2 import (GOOD_SLOT_SHARE, PER_DAY, SHORT_HORIZONS, SLOT_HIST_DAYS, TARGET_ABSOLUTE, build_rows, day_type, interval_bounds,
                         lift_group, load_matrix, model_score, naive_forecast, slot_stats)
from predict_v2 import serve_scores, uses_red
from train_v2 import (CONGESTED, FREE_BELOW, INACTIVE_FREE_SHARE, LIFT_MAX_MAE_LOSS, MIN_UNIT_OBS, RED,
                      bootstrap_ci, cls_metrics, interval_metrics, map_metrics, publish, reg_metrics)

OUT = ROOT / "models_v2"
EVAL_DAYS = 7             # forecasts checked: the last week (all of it while the city is younger)
WARMUP_SLOTS = 12         # first origin >= 6 h after the first slot: lags and 6-hour trends filled
MIN_INTERVAL_COVERAGE = 0.85
MIN_TEST_ROWS = 10_000


def active_units(S: np.ndarray) -> np.ndarray:
    """train_v2's rule: enough observations and not free (< 2.5) at least 1% of the time."""
    have = (~np.isnan(S)).any(0)
    n_obs = (~np.isnan(S)).sum(1)
    with np.errstate(invalid="ignore"):
        free_share = np.nansum(S < FREE_BELOW, 1) / np.maximum(n_obs, 1)
    min_obs = min(MIN_UNIT_OBS, max(2, int(0.6 * have.sum())))
    return (n_obs >= min_obs) & (free_share < INACTIVE_FREE_SHARE)


def load(path: Path, kind):
    m = kind()
    m.load_model(path)
    return m


def served_map(X, feats, target, reg, cls, red, slots, h):
    """What predict_v2 would put on the map for these rows: serve_scores per lift group (peak /
    off-peak of the target time, as in live forecasting). Returns (score, p_congested)."""
    peak = json.loads(cls.get_booster().attr("jam_lift") or "{}").get("peak_hours", []) if cls is not None else []
    tts = slots[0] + pd.to_timedelta((X["t"].values.astype(np.int64) + h) * 30, unit="min")
    uniq, inv = np.unique(tts, return_inverse=True)
    grp = np.array([lift_group(u, peak) for u in uniq])[inv]
    score, p = np.empty(len(X)), np.empty(len(X))
    for g in np.unique(grp):
        m = grp == g
        rep = tts[np.flatnonzero(m)[0]]
        score[m], p[m], _ = serve_scores(X[m], feats, target, CONGESTED, reg, cls, target_ts=rep, red=red)
    return score, p


def first_origin(T: int, days: float) -> int:
    """Origins of the check: the last `days` days, after the warm-up."""
    return max(WARMUP_SLOTS, T - int(round(days * PER_DAY)))


def evaluate(panel, active, hist, src: Path, meta: dict, blank: list[str], days: float = EVAL_DAYS) -> tuple[dict, dict]:
    """Per horizon: metrics of the source models on this city's rows + which files to serve."""
    feats, target = meta["features"], meta.get("target", TARGET_ABSOLUTE)
    T = panel.S.shape[1]
    out, files = {}, {}
    for h in [h for h in meta["horizons"] if h in SHORT_HORIZONS]:
        th = time.time()
        X = build_rows(panel, h, np.arange(first_origin(T, days), T - h), hist=hist, unit_mask=active)
        if len(X) < MIN_TEST_ROWS:
            print(f"h={h}: only {len(X):,} rows — keep collecting")
            continue
        for f in blank:
            X[f] = np.nan
        y, naive = X["y"].values, naive_forecast(X)
        reg = load(src / f"xgb_reg_h{h}.json", xgb.XGBRegressor)
        plain = model_score(reg, X, feats, target)
        cong = y >= CONGESTED
        res = {"rows": {"test": int(len(X)), "origins": int(X["t"].nunique())},
               "regression": {"xgboost": reg_metrics(y, plain), "naive_now": reg_metrics(y, naive),
                              "time_profile": reg_metrics(y, X["slot_hist_mean"].fillna(X["cur"]).fillna(1.5).values),
                              "on_congested_targets": {"xgboost": reg_metrics(y[cong], plain[cong]),
                                                       "naive_now": reg_metrics(y[cong], naive[cong])}
                              if cong.sum() >= 20 else None}}
        keep = [f"xgb_reg_h{h}.json"]
        cls_f, red_f = src / f"xgb_cls_h{h}.json", src / f"xgb_red_h{h}.json"
        served = plain
        if cls_f.exists() and str(h) in meta.get("thresholds", {}):
            cls = load(cls_f, xgb.XGBClassifier)
            red = load(red_f, xgb.XGBClassifier) if uses_red(cls) and red_f.exists() else None
            thr = float(meta["thresholds"][str(h)])
            lifted, p = served_map(X, feats, target, reg, cls, red, panel.slots, h)
            res["classification"] = {"threshold": thr, "xgboost": cls_metrics(cong.astype(int), p >= thr, p),
                                     "naive_now": cls_metrics(cong.astype(int), naive >= CONGESTED)}
            m_plain, m_lift, m_naive = map_metrics(y, plain), map_metrics(y, lifted), map_metrics(y, naive)
            lifts_ok = (m_lift["mae"] < m_naive["mae"] and m_lift["mae"] <= m_plain["mae"] * (1 + LIFT_MAX_MAE_LOSS + 0.01)
                        and m_lift["jam_f1"] >= m_plain["jam_f1"] and m_lift["red_f1"] >= m_plain["red_f1"])
            res["jam_lift"] = {"serve": bool(lifts_ok),
                               "test": {"plain": m_plain, "final": m_lift, "naive_now": m_naive}}
            if lifts_ok:
                served = lifted
                keep += [cls_f.name] + ([red_f.name] if red is not None else [])
        else:
            res["classification"] = None
        res["bootstrap_95ci"] = bootstrap_ci(X["t"].values, y, plain, naive, served)
        # weekday / weekend apart (this city's first days may hold only one of them)
        tj = X["t"].values.astype(np.int64) + h
        uj, inv = np.unique(tj, return_inverse=True)
        kind = np.array([day_type(panel.slots[0] + pd.Timedelta(minutes=30 * int(j))) for j in uj])[inv]
        res["by_day_type"] = {k: {"rows": int(mk.sum()), "mae": reg_metrics(y[mk], plain[mk])["mae"],
                                  "mae_map": reg_metrics(y[mk], served[mk])["mae"],
                                  "mae_naive": reg_metrics(y[mk], naive[mk])["mae"],
                                  "jam_f1_map": map_metrics(y[mk], served[mk])["jam_f1"],
                                  "jam_f1_naive": map_metrics(y[mk], naive[mk])["jam_f1"]}
                              for k in ("weekday", "weekend") for mk in [kind == k] if mk.sum() >= 1000}
        q_f = src / f"xgb_q_h{h}.json"
        if q_f.exists():
            qm = load(q_f, xgb.XGBRegressor)
            ph = json.loads(qm.get_booster().attr("conformal_peak_hours") or "[]")
            pk = np.array([lift_group(panel.slots[0] + pd.Timedelta(minutes=30 * int(j)), ph) == "peak" for j in uj])[inv]
            lo, hi = interval_bounds(qm, X, feats, peak=pk)
            lo, hi = np.minimum(lo, served), np.maximum(hi, served)
            iv = interval_metrics(y, lo, hi)
            res["interval"] = {"test": {"all": iv}, "serve": bool(iv["coverage"] >= MIN_INTERVAL_COVERAGE)}
            if res["interval"]["serve"]:
                keep.append(q_f.name)
        out[str(h)], files[str(h)] = res, keep
        r, c = res["regression"], res.get("jam_lift")
        print(f"h={h}: {len(X):,} rows | MAE {r['xgboost']['mae']} vs naive {r['naive_now']['mae']}"
              + (f" | map MAE {c['test']['final']['mae']}, jam F1 {c['test']['final']['jam_f1']} vs naive "
                 f"{c['test']['naive_now']['jam_f1']}, red F1 {c['test']['final']['red_f1']} vs "
                 f"{c['test']['naive_now']['red_f1']} (lifts {'ON' if c['serve'] else 'off'})" if c else "")
              + f" | 95% CI gain {res['bootstrap_95ci']['gain_vs_naive']}"
              + (f" | 90% interval coverage {res['interval']['test']['all']['coverage']}" if "interval" in res else "")
              + f" | {time.time() - th:.0f}s")
    return out, files


def build_report(panel, active, horizons: dict, meta: dict, src_report: dict, src: Path, src_city: str,
                 days: float, blank: list[str]) -> dict:
    """report.json in train_v2's format (predict_v2.choose and the "Models" tab read it) + "transfer"."""
    S = panel.S
    have = (~np.isnan(S)).any(0)
    for h, r in horizons.items():            # the same model files: their importance from the source city
        gain = ((src_report.get("horizons") or {}).get(h) or {}).get("feature_gain_share")
        if gain:
            r["feature_gain_share"] = gain
    return {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "transfer": {"city": CITY, "source_city": src_city, "source": str(src),
                         "source_trained_at": src_report.get("trained_at"), "source_data": src_report.get("data"),
                         "blank_features": blank,
                         "rule": "regressor where it beats 'as now' here; map lifts where the map beats 'as now' "
                                 "and the plain regressor here; interval where coverage >= 0.85"},
            "data": {"from": panel.slots[0].isoformat(), "to": panel.slots[-1].isoformat(), "slots": int(S.shape[1]),
                     "slots_with_data": int(have.sum()), "units": int(S.shape[0]), "active_units": int(active.sum()),
                     "test_from": panel.slots[first_origin(S.shape[1], days)].isoformat(),
                     "hours_covered": round(float(have.sum()) / 2, 1), "small_data": bool(have.sum() < 48 * 7)},
            "congested_score": CONGESTED, "red_score": RED, "target": meta.get("target"),
            "objective": meta.get("objective"), "peak_hours": src_report.get("peak_hours"), "horizons": horizons}


def save(out: Path, src: Path, src_city: str, meta: dict, report: dict, files: dict, units: pd.DataFrame,
         active: np.ndarray) -> None:
    """This city's model folder: the chosen source files, its own active units, the report, and
    meta.json last (train_v2.publish: atomic per file, model files of other horizons removed)."""
    stage = out / ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for names in files.values():
        for n in names:
            shutil.copy2(src / n, stage / n)
    units[["edge_id", "dir"]].assign(active=active).to_csv(stage / "active_units.csv", index=False)
    json.dump(report, open(stage / "report.json", "w"), indent=2, ensure_ascii=False)
    hs = report["horizons"]
    json.dump({**meta, "horizons": [int(h) for h in hs],
               "thresholds": {h: v for h, v in meta.get("thresholds", {}).items() if h in hs},
               "transfer_from": str(src), "transfer_from_city": src_city},
              open(stage / "meta.json", "w"), indent=2)
    publish(stage, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="the source city's model folder (its models_v2)")
    ap.add_argument("--src-city", default="almaty", choices=list(CITIES), help="whose models they are")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--days", type=float, default=EVAL_DAYS, help="days of forecasts checked")
    ap.add_argument("--blank", nargs="*", default=[],
                    help="check only (with --dry-run): features hidden from the source models (set to NaN)")
    ap.add_argument("--dry-run", action="store_true", help="print the evaluation, write nothing")
    a = ap.parse_args()
    if a.blank and not a.dry_run:               # predict_v2 serves the models with every feature
        raise SystemExit("--blank is for the check only (add --dry-run)")
    t0 = time.time()
    meta = json.load(open(a.src / "meta.json"))
    src_report = json.load(open(a.src / "report.json")) if (a.src / "report.json").exists() else {}
    with connect() as conn:
        lo_ts, hi_ts = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        # + the history the "typical for this time" features of the first checked day need
        lo_ts = max(lo_ts, hi_ts - timedelta(days=a.days + SLOT_HIST_DAYS + 1))
        panel = load_matrix(conn, lo_ts, hi_ts, min_ok_share=GOOD_SLOT_SHARE)
    S = panel.S
    active = active_units(S)
    print(f"{CITY}: {S.shape[0]:,} units x {S.shape[1]} slots ({panel.slots[0]:%m-%d %H:%M} .. "
          f"{panel.slots[-1]:%m-%d %H:%M} UTC), {(~np.isnan(S)).any(0).sum()} with data; active {active.sum():,}; "
          f"source {a.src_city} ({a.src}) trained {src_report.get('trained_at')}; blank {a.blank or '-'}")
    horizons, files = evaluate(panel, active, slot_stats(S, panel.slots), a.src, meta, a.blank, a.days)
    if a.dry_run:
        print(json.dumps({h: {k: v for k, v in r.items() if k in ("by_day_type", "bootstrap_95ci")}
                          for h, r in horizons.items()}, indent=1))
        print(f"dry run, {time.time() - t0:.0f}s")
        return
    if not horizons:
        raise SystemExit("no horizon had enough rows — nothing written")
    report = build_report(panel, active, horizons, meta, src_report, a.src, a.src_city, a.days, a.blank)
    save(a.out, a.src, a.src_city, meta, report, files, panel.units, active)
    print(f"saved to {a.out} in {time.time() - t0:.0f}s: " + ", ".join(f"h{h}: {', '.join(v)}" for h, v in files.items()))


if __name__ == "__main__":
    main()
