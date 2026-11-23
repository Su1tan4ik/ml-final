"""
Experiment: which XGBoost training objective beats the naive "as now" forecast on MAE?

The regressor is trained with the default squared error, but it is judged (and switched
onto the map by predict_v2) by MAE against "as now". On segments where nothing changes
"as now" is exactly right, so a model that minimises squared error can lose on MAE while
being better on RMSE / R². This script trains several objectives on THE SAME panel and
split with the production code (train_v2.run, only the objective changes) and prints a
comparison. Production models (models_v2/) and the map are not touched.

    docker exec -i -w /app/scripts/v2 traffic_collector python - < exp_objective.py
    python exp_objective.py --objectives reg:squarederror reg:absoluteerror   # locally

Results: data/v2/exp/<objective>/report.json and data/v2/exp/summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta

import train_v2
from common import ROOT
from db import connect
from features_v2 import GOOD_SLOT_SHARE, load_matrix

EXP = ROOT / "data" / "v2" / "exp"
OBJECTIVES = ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"]


def load_panel(days: float):
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        if lo is None:
            raise SystemExit("no data in traffic_obs")
        lo = max(lo, hi - timedelta(days=days))
        return load_matrix(conn, lo, hi, min_ok_share=GOOD_SLOT_SHARE)   # same as train_v2.main


def experiment(panel, objectives, horizons, max_train_rows=train_v2.MAX_TRAIN_ROWS, exp=EXP):
    base = dict(train_v2.REG_PARAMS)
    rows = []
    try:
        for obj in objectives:
            t0 = time.time()
            train_v2.REG_PARAMS = dict(base, objective=obj)     # the only difference between runs
            print(f"\n=== {obj}")
            rep = train_v2.run(panel, horizons, max_train_rows, out=exp / obj.replace(":", "_"))
            for h, r in rep["horizons"].items():
                g = r["regression"]
                x, n = g["xgboost"], g["naive_now"]
                rows.append({"objective": obj, "h": int(h), "minutes": 30 * int(h),
                             "mae_xgb": x["mae"], "mae_naive": n["mae"],
                             "mae_gain_pct": round(100 * (n["mae"] - x["mae"]) / n["mae"], 1),
                             "rmse_xgb": x["rmse"], "rmse_naive": n["rmse"],
                             "r2_xgb": x["r2"], "r2_naive": n["r2"],
                             "beats_naive": x["mae"] < n["mae"], "trees": g["best_iteration"],
                             "seconds": round(time.time() - t0)})
    finally:
        train_v2.REG_PARAMS = base
    data = rep["data"] if objectives else {}
    exp.mkdir(parents=True, exist_ok=True)
    json.dump({"data": data, "results": rows}, open(exp / "summary.json", "w"), indent=2)

    print(f"\nsame panel for all: {data.get('from')} .. {data.get('to')}, "
          f"{data.get('hours_covered')} h, test from {data.get('test_from')}")
    print(f"{'h':>4} {'objective':<22} {'MAE xgb':>8} {'naive':>7} {'gain%':>6} "
          f"{'RMSE xgb':>8} {'naive':>7} {'R2 xgb':>7} {'naive':>6}  beats")
    for r in sorted(rows, key=lambda r: (r["h"], r["objective"])):
        print(f"{r['minutes']:>3}m {r['objective']:<22} {r['mae_xgb']:>8.4f} {r['mae_naive']:>7.4f} "
              f"{r['mae_gain_pct']:>6.1f} {r['rmse_xgb']:>8.4f} {r['rmse_naive']:>7.4f} "
              f"{r['r2_xgb'] if r['r2_xgb'] is not None else float('nan'):>7.3f} "
              f"{r['r2_naive'] if r['r2_naive'] is not None else float('nan'):>6.3f}  "
              f"{'YES' if r['beats_naive'] else 'no'}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objectives", nargs="+", default=OBJECTIVES)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--days", type=float, default=28)
    ap.add_argument("--max-train-rows", type=int, default=train_v2.MAX_TRAIN_ROWS)
    a = ap.parse_args()
    experiment(load_panel(a.days), a.objectives, a.horizons, a.max_train_rows)


if __name__ == "__main__":
    main()
