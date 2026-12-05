"""
Long-range (up to 3 weeks) hourly forecast = a "typical week" profile per (edge, direction).

Weeks ahead there is no useful "now": the forecast can only be what usually happens on that
weekday at that hour (plus known calendar effects). Per unit:

    profile(dow, half-hour) = recency-weighted mean of past observations, shrunk towards
                              the weekday/weekend profile, which is shrunk towards the
                              all-days profile, then towards the unit's mean, then FREE.

  * recency weight 0.5 ** (age_days / HALF_LIFE_DAYS): newer weeks count more
  * shrinkage (sum_w * mean + K * parent) / (sum_w + K): a cell seen once is not trusted fully
  * public holidays of Kazakhstan are treated as Sundays (both in history and in the future)
  * the hourly value = mean of the two half-hour values of that hour

Pure numpy, no DB: used by forecast_long.py (and its tests).
"""
from __future__ import annotations

import warnings
from datetime import date

import numpy as np
import pandas as pd

from features_v2 import ALMATY_UTC_OFFSET, FREE

HALF_LIFE_DAYS = 14.0
K_SHRINK = 1.0          # prior strength, in "observations"
SUNDAY = 6

from calendar_kz import is_holiday  # noqa: E402 — public holidays + data/v2/calendar.csv


def day_type(local_days: pd.DatetimeIndex) -> np.ndarray:
    """Weekday 0..6 of each local day, holidays -> Sunday."""
    dow = np.asarray(local_days.dayofweek).copy()
    hol = np.array([is_holiday(d.date()) for d in local_days], bool)
    dow[hol] = SUNDAY
    return dow


def _shrink(sw, swx, parent, k=K_SHRINK):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (swx + k * parent) / (sw + k)


def fit_profile(S: np.ndarray, slots: pd.DatetimeIndex, asof: pd.Timestamp | None = None,
                half_life: float = HALF_LIFE_DAYS, empty: float = FREE, bounds=(FREE, 9.5)) -> np.ndarray:
    """S [units, slots] on a regular 30-min UTC grid (NaN = no observation).
    Returns P [units, 7, 48]: expected score per local weekday (holiday = Sunday) and half-hour."""
    n = S.shape[0]
    local = slots + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    hh = np.asarray(local.hour * 2 + local.minute // 30)
    days = local.normalize()
    dtype = day_type(pd.DatetimeIndex(days))
    asof = (slots[-1] if asof is None else asof)
    age = np.asarray((asof - slots) / pd.Timedelta(days=1), float)
    w = 0.5 ** (np.clip(age, 0, None) / half_life)

    obs = (~np.isnan(S)).astype(np.float32)
    X = np.nan_to_num(S)                      # float32 like S: ~1 GB for 100k units x 8 weeks
    w = w.astype(np.float32)
    sw = np.zeros((n, 7, 48))
    swx = np.zeros((n, 7, 48))
    for d in range(7):
        for h in range(48):
            cols = np.flatnonzero((dtype == d) & (hh == h))
            if len(cols):
                sw[:, d, h] = obs[:, cols] @ w[cols]
                swx[:, d, h] = X[:, cols] @ w[cols]
    # parents: unit mean -> all days -> weekday/weekend -> exact weekday
    tot_w, tot_x = sw.sum((1, 2)), swx.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        unit_mean = np.where(tot_w > 0, tot_x / tot_w, empty)
    all_days = _shrink(sw.sum(1), swx.sum(1), unit_mean[:, None])                     # [n, 48]
    wk = np.array([0, 0, 0, 0, 0, 1, 1])                                               # Sat, Sun = weekend
    by_type = np.stack([_shrink(sw[:, wk == t].sum(1), swx[:, wk == t].sum(1), all_days) for t in (0, 1)], 1)
    P = _shrink(sw, swx, by_type[:, wk, :])                                            # [n, 7, 48]
    return np.clip(P, *bounds).astype(np.float32)


RED = 6.5


def fit_share(S: np.ndarray, slots: pd.DatetimeIndex, level: float, asof: pd.Timestamp | None = None,
              half_life: float = HALF_LIFE_DAYS) -> np.ndarray:
    """Recency-weighted, shrunk share of past observations at that weekday / half-hour with a
    score >= level (same machinery as the profile)."""
    ind = np.where(np.isnan(S), np.nan, (S >= level).astype(np.float32)).astype(np.float32)
    return fit_profile(ind, slots, asof=asof, half_life=half_life, empty=0.0, bounds=(0.0, 1.0))


def fit_red_share(S: np.ndarray, slots: pd.DatetimeIndex, asof: pd.Timestamp | None = None,
                  half_life: float = HALF_LIFE_DAYS) -> np.ndarray:
    """R [units, 7, 48]: recency-weighted share of past observations at that weekday / half-hour
    with a red score (>= RED), shrunk like the profile. The mean profile smooths jams away (red on
    2 of 4 Tuesdays becomes orange); this share says how often the segment actually was red."""
    ind = np.where(np.isnan(S), np.nan, (S >= RED).astype(np.float32)).astype(np.float32)
    return fit_profile(ind, slots, asof=asof, half_life=half_life, empty=0.0, bounds=(0.0, 1.0))


JAM = 5.5
JAM_SHARE_THRESHOLD = 0.4    # backtest 2026-12-05 (jam = score >= 5.5, red fixed at 0.5): jams forecast
                             # 0.74% -> 1.40% (reality 1.37%), jam F1 0.43 -> 0.50 (peaks 0.48 -> 0.56), MAE +0.7%
RED_SHARE_THRESHOLD = 0.5   # backtest 2026-12-02 (8 forecast days, 7 M unit-hours): weekday peaks red
                            # 0.58% -> 1.37% (reality 1.30%), red F1 0.37 -> 0.45, MAE +0.6%


def red_lift(F: np.ndarray, Rh: np.ndarray, threshold: float = RED_SHARE_THRESHOLD,
             Jh: np.ndarray | None = None, jam_threshold: float | None = None) -> np.ndarray:
    """Show a segment red when it was red on at least `threshold` of similar past days (same
    weekday and hour, recent weeks weigh more): the mean alone turns such jams orange. With Jh
    (share of days with a jam, score >= 5.5) also at least orange where that share >= jam_threshold."""
    out = F
    if Jh is not None and jam_threshold is not None:
        out = np.where(Jh >= jam_threshold, np.maximum(out, JAM), out)
    return np.where(Rh >= threshold, np.maximum(out, RED), out).astype(np.float32)


def predict_hours(P: np.ndarray, start_utc: pd.Timestamp, hours: int) -> np.ndarray:
    """Hourly forecast [units, hours] for the hours starting at start_utc (UTC, on the hour)."""
    t = pd.date_range(pd.Timestamp(start_utc).tz_convert("UTC"), periods=hours, freq="h")
    local = t + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    d = day_type(pd.DatetimeIndex(local.normalize()))
    h2 = np.asarray(local.hour) * 2
    return ((P[:, d, h2] + P[:, d, h2 + 1]) / 2).astype(np.float32)


def hourly_actual(S: np.ndarray, slots: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Observed hourly means [units, hours] (NaN if neither half-hour was observed)."""
    hours = slots.floor("h")
    uh = hours.unique()
    out = np.full((S.shape[0], len(uh)), np.nan, np.float32)
    pos = np.searchsorted(uh, hours)
    for j in range(len(uh)):
        cols = np.flatnonzero(pos == j)
        with warnings.catch_warnings():           # all-NaN rows -> NaN, expected
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:, j] = np.nanmean(S[:, cols], axis=1) if len(cols) else np.nan
    return out, uh
