"""
Backtest: how often must a segment have been red at this weekday / hour for the 3-week forecast
to show it red? For each past day D the profile and the red share are fitted on data before
D 04:00 Almaty (as forecast_long.py does), then compared with the following 7 days, for a grid of
thresholds. Sample: edge_id % 10 == 0. Prints a table and writes data/v2/long_ml/red_backtest.json.

    python long_red_backtest.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import ROOT
from db import connect
from features_v2 import ALMATY_UTC_OFFSET, GOOD_SLOT_SHARE, color_level, load_matrix
from long_profile import JAM, RED, fit_profile, fit_red_share, fit_share, hourly_actual, predict_hours, red_lift

GRID = [None, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
JAM_GRID = [None, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]      # with the red threshold fixed at 0.5
PEAK_HOURS = [8, 9, 16, 17, 18, 19]


def main():
    t0 = time.time()
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        p = load_matrix(conn, lo, hi, min_ok_share=GOOD_SLOT_SHARE)
    keep = (p.units["edge_id"].values % 10 == 0) & (~np.isnan(p.S)).any(1)
    S = p.S[keep]
    H, hours = hourly_actual(S, p.slots)
    hpos = {t: i for i, t in enumerate(hours)}
    first = (p.slots[0] + pd.Timedelta(hours=ALMATY_UTC_OFFSET)).normalize()
    last = (p.slots[-1] + pd.Timedelta(hours=ALMATY_UTC_OFFSET)).normalize()
    days = pd.date_range(first + pd.Timedelta(days=8), last, freq="D")
    F_all, R_all, J_all, Y_all, peak_all = [], [], [], [], []
    for d in days:
        asof = d - pd.Timedelta(hours=1)                       # D 04:00 Almaty = D-1 23:00 UTC
        k = int(np.searchsorted(p.slots, asof))
        P = fit_profile(S[:, :k], p.slots[:k], asof=asof)
        R = fit_red_share(S[:, :k], p.slots[:k], asof=asof)
        Jm = fit_share(S[:, :k], p.slots[:k], JAM, asof=asof)
        start = asof.ceil("h")
        F, Rh, Jh = predict_hours(P, start, 7 * 24), predict_hours(R, start, 7 * 24), predict_hours(Jm, start, 7 * 24)
        for i in range(7 * 24):
            j = hpos.get(start + pd.Timedelta(hours=i))
            if j is None:
                continue
            y = H[:, j]
            ok = ~np.isnan(y)
            loc = start + pd.Timedelta(hours=i + ALMATY_UTC_OFFSET)
            F_all.append(F[ok, i]); R_all.append(Rh[ok, i]); J_all.append(Jh[ok, i]); Y_all.append(y[ok])
            peak_all.append(np.full(ok.sum(), loc.dayofweek < 5 and loc.hour in PEAK_HOURS))
    F, R, J, Y, PK = (np.concatenate(x) for x in (F_all, R_all, J_all, Y_all, peak_all))
    print(f"{len(days)} forecast days {days[0]:%m-%d}..{days[-1]:%m-%d}, {len(Y):,} unit-hours, "
          f"{PK.sum():,} in weekday peaks; {time.time() - t0:.0f}s", flush=True)

    def metrics(pred, m):
        yo, po = Y[m] >= RED, pred[m] >= RED
        jo, jp = Y[m] >= JAM, pred[m] >= JAM
        return {"mae": round(float(np.mean(np.abs(pred[m] - Y[m]))), 4),
                "jam_forecast": round(float(jp.mean()), 4), "jam_observed": round(float(jo.mean()), 4),
                "jam_f1": round(float(f1_score(jo, jp, zero_division=0)), 4),
                "same_color": round(float(np.mean(color_level(pred[m]) == color_level(Y[m]))), 4),
                "red_forecast": round(float(po.mean()), 4), "red_observed": round(float(yo.mean()), 4),
                "red_f1": round(float(f1_score(yo, po, zero_division=0)), 4)}
    out = {}
    for t in GRID:
        pred = F if t is None else np.where(R >= t, np.maximum(F, RED), F)
        out[str(t)] = {"all": metrics(pred, np.ones(len(Y), bool)), "peak": metrics(pred, PK)}
        a, pk = out[str(t)]["all"], out[str(t)]["peak"]
        print(f"threshold {t}: ALL mae {a['mae']} colour {a['same_color']} red {a['red_forecast']}/{a['red_observed']} "
              f"F1 {a['red_f1']} | PEAK mae {pk['mae']} colour {pk['same_color']} red {pk['red_forecast']}/"
              f"{pk['red_observed']} F1 {pk['red_f1']}", flush=True)
    jam_out = {}
    for t in JAM_GRID:
        pred = red_lift(F, R, 0.5, J, t)
        jam_out[str(t)] = {"all": metrics(pred, np.ones(len(Y), bool)), "peak": metrics(pred, PK)}
        a, pk = jam_out[str(t)]["all"], jam_out[str(t)]["peak"]
        print(f"red 0.5 + jam threshold {t}: ALL mae {a['mae']} jam {a['jam_forecast']}/{a['jam_observed']} jam F1 {a['jam_f1']}"
              f" red F1 {a['red_f1']} | PEAK mae {pk['mae']} jam {pk['jam_forecast']}/{pk['jam_observed']} jam F1 {pk['jam_f1']}",
              flush=True)
    out["jam_grid_with_red_0.5"] = jam_out
    (ROOT / "data" / "v2" / "long_ml").mkdir(parents=True, exist_ok=True)
    json.dump({"days": [str(d.date()) for d in days], "rows": int(len(Y)), "grid": out},
              open(ROOT / "data" / "v2" / "long_ml" / "red_backtest.json", "w"), indent=2)


if __name__ == "__main__":
    main()
