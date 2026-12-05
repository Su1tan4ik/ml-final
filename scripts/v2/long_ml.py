"""
Experiment: can a model correct the "typical week" profile 1-7 days ahead?

Backtest as the daily run would have done it: for each past day D the profile is fitted on data
before D 04:00 Almaty (like forecast_long.py), and an XGBoost model learns the CHANGE vs that
profile for every target hour of the next 7 days from what was known at D 04:00:
  * profile value for the target hour, "a week before the target" (when already observed)
  * how far the unit was from its profile yesterday at the same hour, over the last 24 h, last 72 h
  * lead (hours ahead), hour, weekday / weekend, road class
Train on early forecast days, test on later ones (targets strictly after the training targets).
Compared with the profile itself and "same as a week ago" on the same test hours.
Sample of units: edge_id % 10 == 0 (as the nightly evaluation).

    python long_ml.py            # prints and writes data/v2/long_ml/report.json
"""
from __future__ import annotations

import json
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import xgboost as xgb

from common import ROOT
from db import connect
from features_v2 import ALMATY_UTC_OFFSET, FREE, GOOD_SLOT_SHARE, load_matrix
from long_profile import day_type, fit_profile, hourly_actual, predict_hours

LEAD_DAYS = 7
TEST_DAYS = 3
OUT = ROOT / "data" / "v2" / "long_ml"
PARAMS = dict(n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=20, tree_method="hist", objective="reg:absoluteerror", n_jobs=-1,
              early_stopping_rounds=40)


def rows_for_origin(S, slots, H, hours, asof, highway, P=None, n_hours=LEAD_DAYS * 24, with_target=True):
    """Feature rows for every (unit, target hour) of the n_hours after `asof`: only hours with an
    observation (training), or every unit (with_target=False, the live forecast)."""
    k = int(np.searchsorted(slots, asof))                      # slots before asof
    if P is None:
        P = fit_profile(S[:, :k], slots[:k], asof=asof)
    start = asof.ceil("h")
    F = predict_hours(P, start, n_hours)                        # [n, n_hours]
    past = predict_hours(P, start - pd.Timedelta(hours=72), 72)  # profile for the last 72 h (in-sample)
    hpos = {t: i for i, t in enumerate(hours)}
    last = [hpos.get(start - pd.Timedelta(hours=72 - i)) for i in range(72)]
    act_past = np.stack([H[:, j] if j is not None else np.full(len(H), np.nan) for j in last], 1)
    dev = act_past - past
    with np.errstate(invalid="ignore"):
        dev24, dev72 = np.nanmean(dev[:, -24:], 1), np.nanmean(dev, 1)
    frames = []
    for i in range(n_hours):
        t = start + pd.Timedelta(hours=i)
        if with_target:
            j = hpos.get(t)
            if j is None:
                continue
            y = H[:, j]
            ok = ~np.isnan(y)
            if not ok.any():
                continue
        else:
            y, ok = np.full(len(H), np.nan, np.float32), np.ones(len(H), bool)
        wk = hpos.get(t - pd.Timedelta(days=7))
        week_ago = H[:, wk] if wk is not None and t - pd.Timedelta(days=7) < asof else np.full(len(H), np.nan)
        same_hour_yday = dev[:, 72 - 24 + (i % 24)] if i % 24 < 24 else np.nan
        loc = t + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
        dt = day_type(pd.DatetimeIndex([loc.normalize()]))[0]
        frames.append(pd.DataFrame({
            "unit": np.flatnonzero(ok), "origin": asof, "target": t, "lead_h": i + 1,
            "profile": F[ok, i], "week_ago": week_ago[ok], "dev_same_hour_yday": same_hour_yday[ok],
            "dev24": dev24[ok], "dev72": dev72[ok], "hour": loc.hour, "dow": dt, "weekend": int(dt >= 5),
            "highway": highway[ok], "y": y[ok]}))
    return pd.concat(frames, ignore_index=True) if frames else None


CORRECT_HOURS = 48       # validated so far for 1-2 days ahead only (backtest 2026-12-02); beyond: the profile
MIN_GAIN = 0.02          # the nightly holdout must show >= 2% lower MAE than the profile to serve
MAX_ROWS = 1_500_000     # nightly training sample (was 3 M: the gain is small, so the cost is halved)


def fit_correction(S, slots, highway, now):
    """Nightly: train the correction on past forecast days (sample units), check it on the last two
    forecast days (lead <= CORRECT_HOURS) against the profile; refit on everything if it wins.
    Returns (model or None, report)."""
    now = pd.Timestamp(now).tz_convert("UTC")              # DB datetimes carry datetime.timezone.utc
    H, hours = hourly_actual(S, slots)
    first = (slots[0] + pd.Timedelta(hours=ALMATY_UTC_OFFSET)).normalize()
    last = (now + pd.Timedelta(hours=ALMATY_UTC_OFFSET)).normalize()
    origins = [d - pd.Timedelta(hours=1) for d in pd.date_range(first + pd.Timedelta(days=8), last, freq="D")]
    origins = [o for o in origins if o < now]
    if len(origins) < 5:
        return None, {"serve": False, "reason": f"only {len(origins)} forecast days of history"}
    df = pd.concat([r for o in origins if (r := rows_for_origin(S, slots, H, hours, o, highway)) is not None],
                   ignore_index=True)
    hold = origins[-2]
    train = df[(df["origin"] < hold) & (df["target"] < hold)]
    test = df[(df["origin"] >= hold) & (df["lead_h"] <= CORRECT_HOURS)]
    if len(train) < 100_000 or len(test) < 10_000:
        return None, {"serve": False, "reason": f"too few rows (train {len(train)}, test {len(test)})"}
    train = train.sample(n=min(len(train), MAX_ROWS), random_state=0).sort_values("origin")
    cut = int(len(train) * 0.85)
    m = xgb.XGBRegressor(**PARAMS)
    m.fit(train.iloc[:cut][FEATS], train.iloc[:cut]["y"] - train.iloc[:cut]["profile"],
          eval_set=[(train.iloc[cut:][FEATS], train.iloc[cut:]["y"] - train.iloc[cut:]["profile"])], verbose=False)
    pred = np.clip(test["profile"].values + m.predict(test[FEATS]), FREE, 9.5)
    mae_p = float(np.mean(np.abs(test["profile"] - test["y"])))
    mae_m = float(np.mean(np.abs(pred - test["y"])))
    rep = {"holdout_from": str(hold), "rows_train": int(len(train)), "rows_holdout": int(len(test)),
           "mae_profile": round(mae_p, 4), "mae_ml": round(mae_m, 4), "best_iteration": int(m.best_iteration),
           "hours_corrected": CORRECT_HOURS, "serve": bool(mae_m <= mae_p * (1 - MIN_GAIN))}
    if not rep["serve"]:
        return None, rep
    full = df[df["target"] < now]
    full = full.sample(n=min(len(full), MAX_ROWS), random_state=1)
    final = xgb.XGBRegressor(**{**{k: v for k, v in PARAMS.items() if k != "early_stopping_rounds"},
                                "n_estimators": int(m.best_iteration) + 1})
    final.fit(full[FEATS], full["y"] - full["profile"], verbose=False)
    return final, rep


def apply_correction(model, S, slots, highway, asof, P, F):
    """Corrected copy of the hourly profile forecast F [units, hours] (hours from asof.ceil('h')):
    the first CORRECT_HOURS hours get profile + model change."""
    asof = pd.Timestamp(asof).tz_convert("UTC")
    H, hours = hourly_actual(S, slots)
    rows = rows_for_origin(S, slots, H, hours, asof, highway, P=P, n_hours=CORRECT_HOURS, with_target=False)
    out = F.copy()
    delta = model.predict(rows[FEATS])
    out[rows["unit"].values, rows["lead_h"].values - 1] = np.clip(rows["profile"].values + delta, FREE, 9.5)
    return out


FEATS = ["profile", "week_ago", "dev_same_hour_yday", "dev24", "dev72", "lead_h", "hour", "dow", "weekend", "highway"]


def main():
    t0 = time.time()
    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        p = load_matrix(conn, lo, hi, min_ok_share=GOOD_SLOT_SHARE)
    keep = (p.units["edge_id"].values % 10 == 0) & (~np.isnan(p.S)).any(1)
    S, units = p.S[keep], p.units[keep].reset_index(drop=True)
    H, hours = hourly_actual(S, p.slots)
    highway = units["highway"].values.astype(int)
    local_days = pd.date_range((p.slots[0] + pd.Timedelta(hours=5)).normalize() + pd.Timedelta(days=8),
                               (p.slots[-1] + pd.Timedelta(hours=5)).normalize(), freq="D")
    origins = [d - pd.Timedelta(hours=ALMATY_UTC_OFFSET) + pd.Timedelta(hours=4) for d in local_days]  # D 04:00 local
    origins = [o.tz_localize("UTC") if o.tzinfo is None else o for o in origins]
    print(f"{len(units):,} sampled units, {len(hours)} hours, {len(origins)} forecast days "
          f"{origins[0]:%m-%d}..{origins[-1]:%m-%d}", flush=True)
    data = [r for o in origins if (r := rows_for_origin(S, p.slots, H, hours, o, highway)) is not None]
    df = pd.concat(data, ignore_index=True)
    test_start = origins[-TEST_DAYS]
    train = df[(df["origin"] < test_start) & (df["target"] < test_start)]
    test = df[df["origin"] >= test_start]
    train = train.sample(n=min(len(train), 3_000_000), random_state=0).sort_values("origin")
    cut = int(len(train) * 0.85)
    fit, val = train.iloc[:cut], train.iloc[cut:]
    m = xgb.XGBRegressor(**PARAMS)
    m.fit(fit[FEATS], fit["y"] - fit["profile"], eval_set=[(val[FEATS], val["y"] - val["profile"])], verbose=False)
    pred = np.clip(test["profile"].values + m.predict(test[FEATS]), FREE, 9.5)
    test = test.assign(ml=pred, lead_day=(test["lead_h"] - 1) // 24 + 1)
    rep = {"train_rows": int(len(train)), "test_rows": int(len(test)), "test_from": str(test_start),
           "best_iteration": int(m.best_iteration), "by_lead_day": {}}
    for d, g in test.groupby("lead_day"):
        wk = g.dropna(subset=["week_ago"])
        rep["by_lead_day"][int(d)] = {
            "rows": int(len(g)), "mae_profile": round(float(np.mean(np.abs(g["profile"] - g["y"]))), 4),
            "mae_ml": round(float(np.mean(np.abs(g["ml"] - g["y"]))), 4),
            "rows_week_ago": int(len(wk)),
            "mae_week_ago_same_rows": round(float(np.mean(np.abs(wk["week_ago"] - wk["y"]))), 4) if len(wk) else None,
            "mae_profile_same_rows": round(float(np.mean(np.abs(wk["profile"] - wk["y"]))), 4) if len(wk) else None,
            "mae_ml_same_rows": round(float(np.mean(np.abs(wk["ml"] - wk["y"]))), 4) if len(wk) else None}
        print(f"lead day {d}: {rep['by_lead_day'][int(d)]}", flush=True)
    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).reindex(FEATS).fillna(0)
    rep["feature_gain_share"] = (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict()
    rep["overall"] = {"mae_profile": round(float(np.mean(np.abs(test["profile"] - test["y"]))), 4),
                      "mae_ml": round(float(np.mean(np.abs(test["ml"] - test["y"]))), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / "report.json", "w"), indent=2, default=str)
    print(f"overall {rep['overall']} | gain {rep['feature_gain_share']} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
