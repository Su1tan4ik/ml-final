"""
Offline checks for the V2 model code (no DB, no network):
  1. no leakage: changing any data AFTER the origin slot must not change features
  2. live forecasting (origin = last observed slot) builds the same features as training
  3. the map gets the model only where it beat the naive "as now" forecast
  4. end-to-end training on a synthetic city (rush hours + AR noise + missing values)
  5. residual target: score = naive + model output in training AND serving; old models
     without meta "target" are still read as absolute scores
  7. jam lift: where the jam classifier is confident the map score is raised; chosen on
     validation, stored in the classifier file, applied by predict_v2.serve_scores
  8. road closures: features only from posts published by the origin time, daily / overnight
     windows, neighbours; the model uses them only with enough closures in the train period
  6. "sticky" city (the score often stays the same between slots, as on real roads): the
     previous setup (absolute score, squared error) loses to naive on MAE while winning on R²
     — what the server showed — and the new default (change vs naive, absolute error) beats it

    cd scripts/v2 && ../../venv/bin/python test_v2.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from features_v2 import (ALL_EXTRA, FEATURES, FREE, SLOT_HIST_DAYS, TARGET_ABSOLUTE, TARGET_PROFILE, TARGET_RESIDUAL, Panel, _adjacency,
                         _slot_hist, build_rows, color_level, extend, jam_lift, model_score, naive_forecast)
from train_v2 import run

# trainings here must not land in the real experiment log (MLFLOW_TRACKING_URI of the container)
os.environ["MLFLOW_TRACKING_URI"] = Path(tempfile.mkdtemp(prefix="mlruns_test_")).as_uri()


def synthetic_panel(n_units=400, days=10, seed=0) -> Panel:
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-11-04", periods=48 * days, freq="30min", tz="UTC")
    local_h = np.asarray((slots.hour + 5) % 24 + slots.minute / 60)
    weekend = np.asarray((slots + pd.Timedelta(hours=5)).day_of_week >= 5)
    rush = np.exp(-((local_h - 8.5) ** 2) / 0.8) + np.exp(-((local_h - 18.5) ** 2) / 1.2)
    rush = rush * np.where(weekend, 0.3, 1.0)
    intensity = rng.gamma(1.5, 2.0, n_units)
    intensity[: n_units // 3] = 0                     # a third of roads always free
    S = np.empty((n_units, len(slots)), np.float32)
    e = np.zeros(n_units)
    for j in range(len(slots)):
        e = 0.7 * e + rng.normal(0, 0.5, n_units)     # persistent disturbances
        S[:, j] = np.clip(1.5 + intensity * rush[j] + np.where(intensity > 0, e, 0), 1.5, 9.5)
    S[rng.random(S.shape) < 0.1] = np.nan             # missing observations
    S[:, 100] = np.nan                                 # a failed scrape run
    units = pd.DataFrame({"edge_id": np.arange(n_units), "dir": 0, "source": np.arange(n_units),
                          "target": np.arange(1, n_units + 1), "highway": np.int8(3), "oneway": 0,
                          "length_m": 100.0, "lanes": np.nan, "lat": 43.25, "lon": 76.9})
    weather = pd.DataFrame({"temp_c": np.float32(5.0), "precip_1h": np.float32(0.0)}, index=range(len(slots)))
    return Panel(S, units, slots, weather, _adjacency(units))


def test_no_leakage():
    p = synthetic_panel(n_units=60, days=9)
    rng = np.random.default_rng(1)
    for h in (1, 2, 4, 12, 20):                      # 20 = 10 h, the longest "today" horizon
        for t in (60, 200, 300):
            a = build_rows(p, h, [t], with_target=False, hist=_slot_hist(p.S, p.slots))
            S2 = p.S.copy()
            S2[:, t + 1:] = rng.uniform(1.5, 9.5, S2[:, t + 1:].shape)   # rewrite the future
            p2 = Panel(S2, p.units, p.slots, p.weather, p.adj)
            b = build_rows(p2, h, [t], with_target=False, hist=_slot_hist(S2, p.slots))
            pd.testing.assert_frame_equal(a[FEATURES + ALL_EXTRA], b[FEATURES + ALL_EXTRA])
    from features_v2 import features_for
    assert features_for([1, 2, 3, 4]) == FEATURES and "dev_now" in FEATURES
    day = features_for([6, 8, 20])
    assert "slot_jam_share" in day and "dev_now" not in day and set(day) <= set(FEATURES + ALL_EXTRA)
    print("ok: features (incl. the candidate extras) use only data up to the origin slot (h=1,2,4 and 6 h, 10 h)")


def test_serving_matches_training():
    """predict_v2 forecasts from the LAST observed slot, so the target lies beyond the
    matrix; after extend() its features must equal those training saw for the same moment."""
    p = synthetic_panel(n_units=60, days=10)
    T = p.S.shape[1]
    for h in (1, 2, 4, 12, 20):
        t = T - 1 - h                                    # target still inside the full panel
        ref = build_rows(p, h, [t], with_target=False, hist=_slot_hist(p.S, p.slots))
        now = Panel(p.S[:, :t + 1], p.units, p.slots[:t + 1], p.weather.iloc[:t + 1], p.adj)
        live = extend(now, 20 if h > 4 else 4)           # what predict_v2 does: max horizon of the model set
        got = build_rows(live, h, [t], with_target=False, hist=_slot_hist(live.S, live.slots))
        cols = FEATURES + ALL_EXTRA
        pd.testing.assert_frame_equal(ref[cols].reset_index(drop=True), got[cols].reset_index(drop=True))
        assert got["slot_hist_mean"].notna().mean() > 0.5
        # predict_v2 loads only the last HISTORY_DAYS: every feature the model uses must come out the same
        from predict_v2 import HISTORY_DAYS
        s0 = t + 1 - HISTORY_DAYS * 48
        short = extend(Panel(p.S[:, s0:t + 1], p.units, p.slots[s0:t + 1], p.weather.iloc[s0:t + 1].reset_index(drop=True),
                             p.adj), 20 if h > 4 else 4)
        got2 = build_rows(short, h, [t - s0], with_target=False)
        pd.testing.assert_frame_equal(ref[FEATURES].reset_index(drop=True), got2[FEATURES].reset_index(drop=True))
        # the window bounds slot history: at most 5 weekdays / 2 weekend days in 7 days
        assert got["slot_hist_n"].max() <= 5
    assert SLOT_HIST_DAYS == 7
    print("ok: live-forecast features == training features (h=1,2,4 and 6 h, 10 h; also from HISTORY_DAYS only)")


def test_serving_choice():
    from predict_v2 import choose
    m = lambda x, n: {"xgboost": {"mae": x}, "naive_now": {"mae": n}}
    f = lambda x, n: {"xgboost": {"f1": x}, "naive_now": {"f1": n}}
    rep = {"horizons": {"1": {"regression": m(0.588, 0.379), "classification": None},   # half a day of data
                        "2": {"regression": m(0.30, 0.40), "classification": f(0.7, 0.6)},
                        "4": {"regression": m(0.50, 0.60), "classification": f(0.5, 0.6)}}}
    assert choose(rep, 1) == (False, False)
    assert choose(rep, 2) == (True, True)
    assert choose(rep, 4) == (True, False)
    assert choose(None, 1) == (False, False) and choose(rep, 8) == (False, False)
    # beyond 2 h the alternative on the map is the typical week: the model must beat it too
    mp = lambda x, n, pr: {**m(x, n), "time_profile": {"mae": pr}}
    day = {"horizons": {"12": {"regression": mp(0.40, 0.60, 0.38), "classification": None},
                        "14": {"regression": mp(0.36, 0.60, 0.38), "classification": None},
                        "16": {"regression": m(0.36, 0.60), "classification": None}}}
    assert choose(day, 12) == (False, False)     # beats "as now" but not the typical week
    assert choose(day, 14) == (True, False)
    assert choose(day, 16) == (False, False)     # no typical-week baseline in the report: not served
    # with the stored 3-week forecast on the same test rows, that is the yardstick (what the map shows)
    lf = lambda mp_, lng: {"long_forecast": {"mae": lng, "mae_map_same_rows": mp_, "n": 10_000}}
    day["horizons"]["18"] = {"regression": {**mp(0.387, 0.63, 0.385), **lf(0.390, 0.394)}, "classification": None}
    day["horizons"]["20"] = {"regression": {**mp(0.380, 0.63, 0.385), **lf(0.399, 0.394)}, "classification": None}
    assert choose(day, 18) == (True, False)      # loses to "typical" but beats the 3-week forecast shown
    assert choose(day, 20) == (False, False)
    # with jam F1 in the report: up to +3% MAE for clearly better jams, like the short-term lifts
    jf = lambda mp_, lng, jm, jl: {"long_forecast": {"mae": lng, "mae_map_same_rows": mp_, "jam_f1": jl,
                                                     "jam_f1_map_same_rows": jm, "n": 10_000}}
    for h, args, ok in ((6, (0.397, 0.388, 0.50, 0.34), True), (8, (0.406, 0.388, 0.50, 0.34), False),
                        (10, (0.380, 0.388, 0.35, 0.34), False)):
        day["horizons"][str(h)] = {"regression": {**mp(0.36, 0.6, 0.38), **jf(*args)}, "classification": None}
        assert choose(day, h) == (ok, False), h
    # judged per day type of the target when the report has it: wins on weekdays, loses on weekends
    both = jf(0.400, 0.388, 0.45, 0.40)["long_forecast"]           # overall: loses
    both["by_day_type"] = {
        "weekday": {"mae": 0.40, "mae_map_same_rows": 0.37, "jam_f1": 0.40, "jam_f1_map_same_rows": 0.50, "n": 5000},
        "weekend": {"mae": 0.30, "mae_map_same_rows": 0.36, "jam_f1": 0.30, "jam_f1_map_same_rows": 0.31, "n": 5000}}
    day["horizons"]["22"] = {"regression": {**mp(0.36, 0.6, 0.38), "long_forecast": both}, "classification": None}
    assert choose(day, 22, "weekday") == (True, False)
    assert choose(day, 22, "weekend") == (False, False)
    assert choose(day, 22) == (False, False)                       # no day type: the overall numbers
    from features_v2 import day_type
    assert day_type(pd.Timestamp("2026-12-07 03:00", tz="UTC")) == "weekday"   # Monday 08:00 Almaty
    assert day_type(pd.Timestamp("2026-12-06 20:00", tz="UTC")) == "weekday"   # = Monday 01:00 Almaty
    assert day_type(pd.Timestamp("2026-12-06 18:00", tz="UTC")) == "weekend"   # Sunday 23:00 Almaty
    assert day_type(pd.Timestamp("2026-12-16 06:00", tz="UTC")) == "weekend"   # Independence Day, a Wednesday
    print("ok: model served only where it beats the naive forecast (beyond 2 h: what the map shows otherwise)")


def test_long_forecast_baseline():
    """The 3-week forecast as the map showed it: one run per Almaty day, from its start until local
    midnight, hourly values spread over the half-hour slots."""
    from train_v2 import fill_long
    p = synthetic_panel(n_units=5, days=3)
    L = np.full(p.S.shape, np.nan, dtype=np.float32)
    start = p.slots[0] + pd.Timedelta(hours=20)          # 01:00 Almaty
    u = p.units.iloc[[0, 3]]
    scores = np.tile(100 * np.arange(1, 31, dtype=np.float32), (2, 1))   # hour k -> score k
    fill_long(L, p, start, u["edge_id"].values, u["dir"].values, scores, 1)
    j = int(np.where(p.slots == start + pd.Timedelta(hours=2, minutes=30))[0][0])
    assert L[0, j] == 3.0 and L[3, j] == 3.0 and np.isnan(L[1, j])
    day_end = (start + pd.Timedelta(hours=5)).normalize() + pd.Timedelta(days=1) - pd.Timedelta(hours=5)
    assert np.isnan(L[:, p.slots < start]).all() and np.isnan(L[:, p.slots >= day_end]).all()
    assert np.isfinite(L[0, (p.slots >= start) & (p.slots < day_end)]).all()
    print("ok: 3-week forecast as shown on the map — its own Almaty day, hourly values per half-hour")


def test_training():
    p = synthetic_panel()
    with tempfile.TemporaryDirectory() as d:
        rep = run(p, [1, 2], out=Path(d))
        for h, r in rep["horizons"].items():
            x, n = r["regression"]["xgboost"]["mae"], r["regression"]["naive_now"]["mae"]
            assert x < n, f"h={h}: model ({x}) should beat naive ({n}) on synthetic rush hours"
            assert (Path(d) / f"xgb_reg_h{h}.json").exists()
    print("ok: end-to-end training on synthetic data, model beats naive")


def test_residual_score():
    class Const:                                       # stands in for a trained regressor
        def predict(self, X):
            return np.full(len(X), 0.5)
    X = pd.DataFrame({"cur": [3.0, np.nan, np.nan, 9.4], "slot_hist_mean": [5.0, 4.0, np.nan, 2.0]})
    np.testing.assert_allclose(naive_forecast(X), [3.0, 4.0, FREE, 9.4])
    np.testing.assert_allclose(model_score(Const(), X, ["cur"], TARGET_RESIDUAL), [3.5, 4.5, 2.0, 9.5])
    np.testing.assert_allclose(model_score(Const(), X, ["cur"], TARGET_ABSOLUTE), [FREE] * 4)
    # hours ahead: change vs "typical for this time" (then now, then free)
    np.testing.assert_allclose(model_score(Const(), X, ["cur"], TARGET_PROFILE), [5.5, 4.5, 2.0, 2.5])
    # predict_v2 reads models trained before the change (no "target" in meta.json) as absolute
    src = (Path(__file__).parent / "predict_v2.py").read_text()
    assert 'meta.get("target", TARGET_ABSOLUTE)' in src and 'attr("target")' in src
    print("ok: residual score = naive (or typical, for hours ahead) + model output (clipped); old models stay absolute")


def sticky_panel(n_units=3000, days=3, seed=11, p_change=0.3) -> Panel:
    """Synthetic city where a unit's score changes only in ~30% of slots (in steps of 0.5)
    and otherwise repeats — like real Yandex colours, which mostly stay the same."""
    p = synthetic_panel(n_units=n_units, days=days, seed=seed)
    rng = np.random.default_rng(seed)
    S = p.S.copy()
    x = S[:, 0].copy()
    for j in range(1, S.shape[1]):
        v = p.S[:, j]
        x = np.where((rng.random(n_units) < p_change) & ~np.isnan(v), np.round(v * 2) / 2, x)
        S[:, j] = np.where(np.isnan(v), np.nan, x)
    return Panel(S, p.units, p.slots, p.weather, p.adj)


class _Booster:
    def __init__(self, attrs):
        self.attrs = attrs

    def attr(self, k):
        return self.attrs.get(k)


class _FakeReg:                                        # stands in for a trained XGBRegressor
    def __init__(self, out, attrs):
        self.out, self.b = out, _Booster(attrs)

    def predict(self, X):
        return np.full(len(X), self.out)

    def get_booster(self):
        return self.b


class _FakeCls(_FakeReg):
    def predict_proba(self, X):
        p = np.asarray(self.out, dtype=float)
        return np.column_stack([1 - p, p])


def test_jam_lift_serving():
    from predict_v2 import serve_scores
    np.testing.assert_array_equal(color_level([1.5, 2.5, 4.4, 4.5, 6.5, 8.4, 9.5]), [0, 1, 1, 2, 3, 3, 4])
    np.testing.assert_allclose(jam_lift(np.array([2.0, 2.0, 7.0]), np.array([0.9, 0.2, 0.9]), 0.5, 6.5),
                               [6.5, 2.0, 7.0])
    X = pd.DataFrame({"cur": [2.0, 2.0, 3.0], "slot_hist_mean": [2.0, 2.0, 3.0]})
    reg = _FakeReg(0.0, {"target": TARGET_RESIDUAL})
    lift = {"jam_lift_threshold": "0.5", "jam_lift_level": "6.5"}
    s, p, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.9, 0.1, 0.6], lift))
    np.testing.assert_allclose(s, [6.5, 2.0, 6.5])         # target from the model file, lift applied
    assert info == {"score": "xgboost", "target": TARGET_RESIDUAL, "p_congested": "xgboost",
                    "jam_lift": {"threshold": 0.5, "level": 6.5, "group": "all"}}   # pre-split models
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.9, 0.1, 0.6], {}))
    np.testing.assert_allclose(s, [2.0, 2.0, 3.0])
    assert info["jam_lift"] is None                          # classifier without a lift: no change
    s, p, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, None, _FakeCls([0.9, 0.1, 0.6], lift))
    np.testing.assert_allclose(s, [2.0, 2.0, 3.0])          # naive score is never lifted
    s, p, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, _FakeReg(1.0, {}), None)
    np.testing.assert_allclose(s, [FREE] * 3)
    np.testing.assert_allclose(p, [0, 0, 0])                 # old model (no target attr) read as absolute
    # peak / off-peak settings, picked by the target time (Almaty = UTC+5; 02.12.2026 is a Wednesday)
    import json
    split = {"jam_lift": json.dumps({"peak_hours": [18], "peak": {"threshold": 0.5, "level": 7.5}, "offpeak": None})}
    ts = lambda x: pd.Timestamp(x, tz="UTC")
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.9, 0.1, 0.6], split),
                              target_ts=ts("2026-12-02 13:30"))   # 18:30 Almaty, weekday -> peak
    np.testing.assert_allclose(s, [7.5, 2.0, 7.5])
    assert info["jam_lift"] == {"threshold": 0.5, "level": 7.5, "group": "peak"}
    for off in ("2026-12-02 03:00", "2026-12-05 13:30"):    # 08:00 weekday; 18:30 on a Saturday
        s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.9, 0.1, 0.6], split),
                                  target_ts=ts(off))
        np.testing.assert_allclose(s, [2.0, 2.0, 3.0])
        assert info["jam_lift"] is None
    print("ok: jam lift — only with a served model; peak / off-peak settings from the classifier file")


def test_peak_hours():
    """Rush hours are found from the training period: the synthetic city peaks at 08:30 and 18:30."""
    from train_v2 import find_peak_hours
    p = synthetic_panel(n_units=400, days=12)               # 04.11 (Wed) .. 15.11 (Sun)
    peaks = find_peak_hours(p, np.ones(400, bool), 48 * 8)
    assert 8 in peaks and 18 in peaks and 3 not in peaks and 13 not in peaks, peaks
    from train_v2 import validation_cut
    rows = pd.DataFrame({"t": np.arange(5, 48 * 12 - 1)})  # one row per origin
    def val_peak_days(df, c):
        loc = p.slots[0] + pd.to_timedelta((df["t"].values[c:] + 1) * 30, unit="min") + pd.Timedelta(hours=5)
        pk = (loc.day_of_week < 5) & np.isin(loc.hour, peaks)
        return len(set(loc[pk].date))
    for end in (48 * 9 + 20, 48 * 11 + 14):                 # ends Fri 13.11 morning; ends Sun 15.11 (weekend tail)
        df = rows[rows["t"] < end]
        c = validation_cut(df, p, 1, peaks)
        assert int(len(df) * 0.65) <= c <= int(len(df) * 0.85)   # never shorter, never over 35%
        assert val_peak_days(df, c) >= 2, (end, c)          # two weekdays' rush hours are held out
    print(f"ok: peak hours found from data: {peaks}; a weekend validation tail is stretched to weekday peaks")


def _closure(units, posted, d1, d2=None, t1=None, t2=None):
    from datetime import date, time as dtime
    from features_v2 import Closure
    tt = lambda x: dtime(*map(int, x.split(":"))) if x else None
    return Closure(np.array(units), date.fromisoformat(d1), date.fromisoformat(d2) if d2 else None,
                   tt(t1), tt(t2), pd.Timestamp(posted, tz="UTC"))


def test_closure_features():
    from features_v2 import CLOSURE_FEATURES, closure_active, closures_in
    ts = lambda x: pd.Timestamp(x, tz="UTC")                # Almaty = UTC+5
    night = _closure([0], "2026-11-01", "2026-11-05", "2026-11-06", "23:00", "06:00")
    assert closure_active(night, ts("2026-11-05 19:00"))     # 00:00 Almaty on the 6th, window from the 5th
    assert closure_active(night, ts("2026-11-07 00:30"))     # 05:30 Almaty on the 7th, window from the 6th
    assert not closure_active(night, ts("2026-11-07 02:00")) # 07:00 Almaty
    assert not closure_active(night, ts("2026-11-04 17:00")) # 22:00 Almaty on the 4th: before the dates
    day = _closure([0], "2026-11-01", "2026-11-05")
    assert closure_active(day, ts("2026-11-05 18:00")) and not closure_active(day, ts("2026-11-05 19:30"))

    p = synthetic_panel(n_units=60, days=9)                 # slots from 2026-11-04 00:00 UTC
    known = _closure([10, 11], "2026-11-05 00:00", "2026-11-06", "2026-11-06")       # posted before
    late = _closure([30], "2026-11-06 06:00", "2026-11-06", "2026-11-06")           # posted after origin
    pc = Panel(p.S, p.units, p.slots, p.weather, p.adj, [known, late])
    t = 48 * 2 + 6                                          # origin 2026-11-06 03:00 UTC (08:00 Almaty)
    X = build_rows(pc, 2, [t], with_target=False, hist=_slot_hist(p.S, p.slots))
    assert set(X.loc[X["closed"] == 1, "unit"]) == {10, 11}  # unit 30's post is not known yet
    assert X.loc[X["unit"] == 9, "nb_closed"].item() == 1 and X.loc[X["unit"] == 12, "nb_closed"].item() == 1
    assert X.loc[X["unit"] == 30, "closed"].item() == 0
    X2 = build_rows(pc, 2, [t + 8], with_target=False, hist=_slot_hist(p.S, p.slots))  # 07:00 UTC: known
    assert X2.loc[X2["unit"] == 30, "closed"].item() == 1
    plain = build_rows(p, 2, [t], with_target=False, hist=_slot_hist(p.S, p.slots))
    pd.testing.assert_frame_equal(plain[FEATURES], X[FEATURES])   # other features unchanged
    assert (plain[CLOSURE_FEATURES] == 0).all().all()               # no closures -> zeros
    assert closures_in(pc, range(48 * 9)) == 2 and closures_in(p, range(48 * 9)) == 0
    print("ok: closure features — causal (post time), day / overnight windows, neighbours")


def test_closure_gate():
    """Closure features join the model only with enough closures in the train period."""
    import json
    from features_v2 import CLOSURE_FEATURES
    p = synthetic_panel(n_units=200, days=6, seed=4)
    few = [_closure([i], "2026-11-01", "2026-11-05") for i in range(2)]
    many = [_closure([i, i + 1], "2026-11-01", f"2026-11-0{5 + i % 3}") for i in range(0, 60, 6)]
    for cl, used in ((few, False), (many, True)):
        with tempfile.TemporaryDirectory() as d:
            rep = run(Panel(p.S, p.units, p.slots, p.weather, p.adj, cl), [1], out=Path(d))
            meta = json.load(open(Path(d) / "meta.json"))
        assert rep["closure_features"]["used"] is used
        assert all(f in meta["features"] for f in CLOSURE_FEATURES) is used
    print("ok: closure features used only with >= 5 closures in the train period")


def test_directed_neighbours():
    """Road 1 -> 2 -> 3 -> 4: edge 10 = 1-2 (both directions seen), 11 = 2-3 (both), 12 = 3-4 one-way."""
    from features_v2 import _directed, _hop2
    units = pd.DataFrame({"edge_id": [10, 10, 11, 11, 12], "dir": [1, -1, 1, -1, 0],
                          "source": [1, 1, 2, 2, 3], "target": [2, 2, 3, 3, 4], "oneway": [0, 0, 0, 0, 1]})
    down, up = _directed(units)
    D = lambda u: set(down[u].indices)
    U = lambda u: set(up[u].indices)
    assert D(0) == {2} and U(0) == set()          # 1->2 flows into 2->3; nothing enters at node 1
    assert D(2) == {4} and U(2) == {0}            # 2->3 flows into one-way 3->4; fed by 1->2
    assert D(3) == {1} and U(3) == set()          # 3->2 flows into 2->1 (the one-way 3->4 cannot feed it)
    assert D(4) == set() and U(4) == {2}          # one-way 3->4: fed by 2->3 only, own edge never counts
    adj = _adjacency(units.assign(dir=0))
    h2 = _hop2(adj)
    assert set(h2[0].indices) == {4} and 2 not in set(h2[0].indices)   # edge 12 is two junctions from edge 10
    print("ok: downstream / upstream neighbours follow the direction of travel; 2-hop ring")


def test_interval():
    """90% interval: quantile model + conformal offset from the model file; coverage on synthetic test."""
    from features_v2 import interval_bounds

    class _Q(_FakeReg):
        def predict(self, X):
            return np.column_stack([np.full(len(X), -0.5), np.full(len(X), 1.0)])
    X = pd.DataFrame({"cur": [3.0, np.nan, 9.0], "slot_hist_mean": [3.0, 4.0, 9.0]})
    lo, hi = interval_bounds(_Q(0, {"conformal_qhat": "0.25"}), X, ["cur"])
    np.testing.assert_allclose(lo, [2.25, 3.25, 8.25])
    np.testing.assert_allclose(hi, [4.25, 5.25, 9.5])           # clipped to the scale
    p = sticky_panel(n_units=1500)
    with tempfile.TemporaryDirectory() as d:
        rep = run(p, [1], out=Path(d))
        iv = rep["horizons"]["1"]["interval"]
        cov = iv["test"]["all"]["coverage"]
        assert 0.85 <= cov <= 0.97, iv                         # conformal: ~90% on held-out time
        assert iv["serve"] == (Path(d) / "xgb_q_h1.json").exists()
    print(f"ok: 90% interval — conformal offset from the model file; synthetic test coverage {cov}, "
          f"mean width {iv['test']['all']['mean_width']}")


def test_incidents():
    """Unusual jams: far above the forecast and its interval, not red at this time on most days."""
    from incidents import episodes, flag_units
    df = pd.DataFrame({"obs": [8.0, 8.0, 8.0, 8.0, 6.0, 8.0],
                       "fc": [3.0, 6.0, 3.0, 3.0, 2.0, 3.0],
                       "hi": [np.nan, np.nan, 8.5, 5.0, np.nan, 5.0],
                       "red_days": [0, 0, 0, 3, 0, np.nan]})
    # ok | jump too small | inside the interval | everyday jam | not red | no history = not recurrent
    np.testing.assert_array_equal(flag_units(df), [True, False, False, False, False, True])
    edges = pd.DataFrame({"edge_id": [1, 2, 3, 4], "source": [10, 11, 20, 12], "target": [11, 12, 21, 13]})
    assert sorted(episodes(edges)) == [[1, 2, 4], [3]]   # 1-2-4 share nodes, 3 is elsewhere
    print("ok: unusual jams — rule per segment and grouping of adjacent segments")


def test_red_share():
    """3-week forecast: a segment red on 3 of the last 4 Tuesdays at 18:00 has a mean that is only
    orange, but its (recency-weighted, shrunk) red share is over 0.5, so it is shown red; a single
    red Tuesday three weeks ago is not."""
    from long_profile import fit_profile, fit_red_share, predict_hours, red_lift
    slots = pd.date_range("2026-11-02 19:00", periods=48 * 28, freq="30min", tz="UTC")   # 4 weeks
    S = np.full((3, len(slots)), 1.5, np.float32)
    loc = slots + pd.Timedelta(hours=5)
    tue18 = np.flatnonzero((loc.day_of_week == 1) & (loc.hour == 18))
    weeks = np.asarray((loc[tue18] - loc[0]).days // 7)
    S[0, tue18[np.isin(weeks, [1, 2, 3])]] = 8.0          # unit 0: red on the 3 most recent Tuesdays
    S[1, tue18[weeks == 0]] = 8.0                          # unit 1: red on the oldest Tuesday only
    asof = slots[-1]
    P, R = fit_profile(S, slots, asof=asof), fit_red_share(S, slots, asof=asof)
    start = pd.Timestamp("2026-12-01 13:00", tz="UTC")     # Tuesday 18:00 Almaty
    F, Rh = predict_hours(P, start, 1)[:, 0], predict_hours(R, start, 1)[:, 0]
    assert 3.5 < F[0] < 6.5 and Rh[0] >= 0.5 and Rh[1] < 0.5 and Rh[2] == 0
    lifted = red_lift(F[:, None], Rh[:, None])[:, 0]
    assert lifted[0] >= 6.5 and lifted[1] == F[1] and lifted[2] == F[2]
    print(f"ok: 3-week forecast — mean {F[0]:.1f} (orange) but red share {Rh[0]:.2f} -> shown red")


def test_closures_llm_mapping():
    """Claude's JSON (closures_llm) -> closures matched to graph streets; no API call."""
    from datetime import date, time as dtime
    from closures import Closure, StreetKey, find_streets
    from closures_llm import SCHEMA, to_closures
    index = {"абай|avenue": StreetKey("абай", "avenue", ["проспект Абая"], 9000.0),
             "абай|street": StreetKey("абай", "street", ["улица Абая"], 900.0),
             "сейфуллин|avenue": StreetKey("сейфуллин", "avenue", ["проспект Сейфуллина"], 7000.0),
             "достык|avenue": StreetKey("достык", "avenue", ["проспект Достык"], 6000.0)}
    res = {"closures": [
        {"street": "Абая", "street_type": "avenue", "from_street": "Сейфуллина", "to_street": "Достык",
         "at_junction_with": "", "starts_on": "2026-12-05", "ends_on": "2026-12-07", "time_from": "23:00",
         "time_to": "06:00", "kind": "full", "evidence": "проспект Абая от Сейфуллина до Достык"},
        {"street": "Сейфуллина", "street_type": "avenue", "from_street": "Абая", "to_street": "",
         "at_junction_with": "", "starts_on": "", "ends_on": "", "time_from": "", "time_to": "",
         "kind": "partial", "evidence": "сужение"},
        {"street": "Несуществующая", "street_type": "street", "from_street": "", "to_street": "",
         "at_junction_with": "", "starts_on": "2026-12-05", "ends_on": "", "time_from": "", "time_to": "",
         "kind": "full", "evidence": "?"}]}
    cs = to_closures(res, index, find_streets, Closure)
    assert len(cs) == 2                                      # an unknown street is dropped
    a, b = cs
    assert a.street.best.names[0] == "проспект Абая"        # the type word picks the avenue
    assert a.from_street.best.key == "сейфуллин" and a.to_street.best.key == "достык"
    assert (a.starts_on, a.ends_on, a.time_from, a.time_to) == (date(2026, 12, 5), date(2026, 12, 7),
                                                                dtime(23, 0), dtime(6, 0))
    assert a.confidence == 0.9 and a.kind == "full"
    assert b.from_street is None and b.to_street is None    # half a section is not a section
    assert b.kind == "partial" and b.starts_on is None and b.confidence == 0.55
    assert SCHEMA["properties"]["closures"]["items"]["additionalProperties"] is False
    print("ok: Claude's closure JSON -> graph streets, section only with both ends, dates and hours parsed")


def test_long_correction_applies_48h():
    """The 1-2 day correction changes only the first CORRECT_HOURS hours of the 3-week forecast."""
    import long_ml
    from long_profile import fit_profile, predict_hours

    class Plus:                                            # stands in for the nightly model: +0.5
        def predict(self, X):
            return np.full(len(X), 0.5)
    p = synthetic_panel(n_units=40, days=9)
    start = (p.slots[-1] + pd.Timedelta(minutes=30)).ceil("h")
    P = fit_profile(p.S, p.slots, asof=p.slots[-1])
    F = predict_hours(P, start, 72)
    G = long_ml.apply_correction(Plus(), p.S, p.slots, p.units["highway"].values.astype(int), start, P, F)
    # the nightly run passes times from the DB (datetime.timezone.utc, not pandas' UTC): must not fail
    from datetime import timezone as _tz
    model, rep = long_ml.fit_correction(p.S, p.slots, p.units["highway"].values.astype(int),
                                        start.to_pydatetime().replace(tzinfo=_tz.utc))
    assert "serve" in rep
    h = long_ml.CORRECT_HOURS
    np.testing.assert_allclose(G[:, :h], np.clip(F[:, :h] + 0.5, 1.5, 9.5), rtol=1e-6)
    np.testing.assert_array_equal(G[:, h:], F[:, h:])
    print(f"ok: 1-2 day correction touches only the first {h} hours of the 3-week forecast")


def test_orange_keep_red_and_groups():
    """Map steps on top of the regressor + Mondrian (per-group) conformal intervals."""
    import json
    from features_v2 import interval_bounds, interval_group, keep_red, orange_lift
    from predict_v2 import serve_scores
    score, p = np.array([3.0, 3.0, 7.0, 4.0]), np.array([0.4, 0.2, 0.9, 0.6])
    np.testing.assert_allclose(orange_lift(score, p, 0.3), [5.5, 3.0, 7.0, 5.5])
    cur = np.array([7.0, 7.0, np.nan, 6.0])
    np.testing.assert_allclose(keep_red(score, p, cur, 0.3), [6.5, 3.0, 7.0, 4.0])   # red now and p >= 0.3
    X = pd.DataFrame({"cur": [7.0, 2.0, 3.0], "slot_hist_mean": [7.0, 2.0, 3.0]})
    jl = {"jam_lift": json.dumps({"peak_hours": [], "peak": None, "offpeak": None,
                                  "orange_threshold": 0.3, "keep_red_p": 0.5})}
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, _FakeReg(-2.0, {"target": TARGET_RESIDUAL}),
                              _FakeCls([0.6, 0.35, 0.1], jl), target_ts=pd.Timestamp("2026-12-02 03:00", tz="UTC"))
    np.testing.assert_allclose(s, [6.5, 5.5, FREE])        # kept red / lifted to orange / plain
    assert info["orange_lift"] == 0.3 and info["keep_red"] == 0.5
    g = interval_group(X, np.array([True, False, False]))
    assert list(g) == ["jam|1", "free|0", "mid|0"]

    class _Q(_FakeReg):
        def predict(self, X):
            return np.column_stack([np.zeros(len(X)), np.zeros(len(X))])
    q = _Q(0, {"conformal_qhat": "0.1", "conformal_qhat_groups": json.dumps({"jam|1": 2.0}),
               "conformal_peak_hours": "[8]"})
    lo, hi = interval_bounds(q, X, ["cur"], peak=np.array([True, False, False]))
    np.testing.assert_allclose(hi - lo, [4.0, 0.2, 0.2])    # the jammed-at-peak group gets its own offset
    lo2, hi2 = interval_bounds(q, X, ["cur"], target_ts=pd.Timestamp("2026-12-02 03:00", tz="UTC"))  # 08:00 Wed
    np.testing.assert_allclose(hi2 - lo2, [4.0, 0.2, 0.2])
    print("ok: orange lift / keep red in serving; per-group conformal offsets (from peak or target time)")


def test_orange_per_group():
    """Orange lift threshold per group: chosen under the jam-share cap, served by the target time."""
    import json
    from predict_v2 import serve_scores
    from train_v2 import choose_orange
    # 10 jams among 100 rows; p ranks them first but a low threshold also lifts 15 free rows
    y = np.r_[np.full(10, 7.0), np.full(90, 2.0)]
    p = np.r_[np.full(10, 0.7), np.full(15, 0.32), np.full(75, 0.05)]
    score = np.full(100, 2.0)
    assert choose_orange(y, score, p, 0.25) == 0.35            # 0.25 / 0.3 draw 2.5x the jams; 0.35 exact
    p2 = np.r_[np.full(10, 0.9), np.full(30, 0.9), np.full(60, 0.05)]            # cap never met:
    assert choose_orange(y, score, p2, 0.25) == 0.25                               # best F1 (all equal: first)
    X = pd.DataFrame({"cur": [2.0, 2.0], "slot_hist_mean": [2.0, 2.0]})
    jl = {"jam_lift": json.dumps({"peak_hours": [8], "peak": None, "offpeak": None, "orange_threshold": 0.25,
                                  "orange_thresholds": {"peak": 0.4, "offpeak": 0.25}})}
    reg = _FakeReg(0.0, {"target": TARGET_RESIDUAL})
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.3, 0.5], jl),
                              target_ts=pd.Timestamp("2026-12-02 03:00", tz="UTC"))       # 08:00 Wed: peak
    np.testing.assert_allclose(s, [2.0, 5.5])
    assert info["orange_lift"] == 0.4
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.3, 0.5], jl),
                              target_ts=pd.Timestamp("2026-12-02 08:00", tz="UTC"))       # 13:00: off-peak
    np.testing.assert_allclose(s, [5.5, 5.5])
    assert info["orange_lift"] == 0.25
    old = {"jam_lift": json.dumps({"peak_hours": [8], "orange_threshold": 0.25})}     # models before 14.12
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.3, 0.5], old),
                              target_ts=pd.Timestamp("2026-12-02 03:00", tz="UTC"))
    assert info["orange_lift"] == 0.25
    print("ok: orange lift threshold per group (peak 0.4 / off-peak 0.25), old single-threshold models still served")


def test_bootstrap_ci():
    """Block bootstrap over forecast moments: a clearly better model gets a CI above zero."""
    from train_v2 import bootstrap_ci
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(200), 50)
    y = rng.uniform(1.5, 9.5, len(t))
    naive = y + rng.normal(0, 1.0, len(t))
    pred = y + rng.normal(0, 0.7, len(t))
    ci = bootstrap_ci(t, y, pred, naive, pred, b=300)
    assert ci["blocks"] == 200 and ci["gain_vs_naive"][0] > 0.2 and ci["p_no_gain"] == 0.0
    assert ci["mae_model"][0] < ci["mae_model"][1] < ci["mae_naive"][0]
    same = bootstrap_ci(t, y, naive, naive, naive, b=300)
    assert same["gain_vs_naive"][0] <= 0 <= same["gain_vs_naive"][1]
    print(f"ok: block bootstrap — gain CI {ci['gain_vs_naive']}, identical models straddle 0")


def test_reasons():
    """Why-this-forecast: TreeSHAP groups for notable forecasts of a real (small) trained model."""
    import json
    import xgboost as xgb
    from predict_v2 import REASON_GROUPS, reasons
    p = synthetic_panel(n_units=300, days=10)
    with tempfile.TemporaryDirectory() as d:
        run(p, [1], out=Path(d))
        reg = xgb.XGBRegressor()
        reg.load_model(Path(d) / "xgb_reg_h1.json")
        feats = json.load(open(Path(d) / "meta.json"))["features"]
    X = build_rows(p, 1, [48 * 9 + 6], with_target=False, hist=_slot_hist(p.S, p.slots))   # a morning rush origin
    score = model_score(reg, X, feats, TARGET_RESIDUAL)
    score[:3] = 9.0                                        # pretend the map lifted three segments
    pos, txt = reasons(reg, X, feats, TARGET_RESIDUAL, score, X["cur"].values)
    assert len(pos) == len(txt) > 0 and set(pos[:0]) <= set(range(len(X)))
    keys = set(REASON_GROUPS) | {"lift"}
    for t in txt:
        for part in t.split("|"):
            k, _, v = part.partition(":")
            assert k in keys and (k == "lift" or abs(float(v)) >= 0.05), t
    assert any("lift:" in t for t in txt)
    print(f"ok: reasons for {len(pos)} notable forecasts, e.g. {txt[0]!r}")


def test_calendar():
    """Public holidays built in; school holidays / events / moved days off from the CSV."""
    from datetime import date
    import calendar_kz as cal
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "calendar.csv"
        f.write_text("# comment\ndate_from,date_to,kind,name\n2026-12-29,2027-01-02,school_break,winter\n"
                     "2026-12-20,2026-12-20,event,match\n2027-01-03,,holiday,moved day off\n", encoding="utf-8")
        old, cal.CALENDAR_CSV = cal.CALENDAR_CSV, f
        try:
            assert cal.flags(date(2026, 12, 16)) == (1, 0, 0)      # Independence Day, built in
            assert cal.flags(date(2026, 12, 30)) == (0, 1, 0)
            assert cal.flags(date(2027, 1, 1)) == (1, 1, 0)        # New Year inside the school break
            assert cal.flags(date(2026, 12, 20)) == (0, 0, 1)
            assert cal.flags(date(2027, 1, 3)) == (1, 0, 0)        # date_to empty = one day
            assert cal.flags(date(2026, 12, 21)) == (0, 0, 0)
        finally:
            cal.CALENDAR_CSV = old
    print("ok: calendar — fixed holidays + school breaks / events / moved days off from the CSV")


def test_weather_frame():
    """Real weather rows (float64 / Decimal from the DB) must fit the float32 frame."""
    from decimal import Decimal
    from features_v2 import weather_frame
    slots = pd.date_range("2026-12-02 05:00", periods=8, freq="30min", tz="UTC")
    obs = pd.DataFrame({"ts": [pd.Timestamp("2026-12-02 06:30", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC")],
                        "temp_c": [9.32, 1.0], "precip_1h": [Decimal("0.25"), 0.0]})
    w = weather_frame(slots, obs)
    assert w["temp_c"].dtype == np.float32 and len(w) == len(slots)
    assert np.isnan(w["temp_c"].iloc[2]) and abs(w["temp_c"].iloc[3] - 9.32) < 1e-5   # 06:30 = row 3
    assert abs(w["temp_c"].iloc[5] - 9.32) < 1e-5 and np.isnan(w["temp_c"].iloc[6])   # ffill 2 slots
    assert abs(w["precip_1h"].iloc[3] - 0.25) < 1e-6
    assert weather_frame(slots, obs.iloc[:0])["temp_c"].isna().all()
    # snow: 2 cm per hour from 06:00 to 08:30 UTC (6 half-hour slots = 3 hours), then dry
    sl = pd.date_range("2026-12-04 00:00", periods=48, freq="30min", tz="UTC")
    sn = pd.DataFrame({"ts": sl, "temp_c": -5.0, "precip_1h": 0.0,
                       "snow_1h": np.where((sl.hour >= 6) & (sl.hour < 9), 2.0, 0.0)})
    ws = weather_frame(sl, sn)
    i9 = list(sl).index(pd.Timestamp("2026-12-04 09:00", tz="UTC"))
    assert abs(ws["snow_6h"].iloc[i9] - 6.0) < 1e-6         # 3 snowy hours x 2 cm inside the last 6 h
    assert abs(ws["snow_6h"].iloc[i9 + 12] - 0.0) < 1e-6     # 6 h later: gone from the 6 h window
    assert np.isnan(ws["snow_24h"].iloc[i9]) and abs(ws["snow_24h"].iloc[47] - 6.0) < 1e-6   # 24 h needs 12 h of data
    i6 = list(sl).index(pd.Timestamp("2026-12-04 06:00", tz="UTC"))
    assert ws["snow_6h"].iloc[i6 - 1] == 0.0 and abs(ws["snow_6h"].iloc[i6] - 1.0) < 1e-6   # trailing only
    print("ok: weather rows (float64 / Decimal) fit the float32 weather frame; trailing snow sums")


def test_training_residual_vs_absolute():
    """--compare trains the other setups on the same rows; meta.json records target/objective."""
    import json
    p = synthetic_panel(seed=3)
    with tempfile.TemporaryDirectory() as d:
        rep = run(p, [1], out=Path(d), compare=True)
        r = rep["horizons"]["1"]["regression"]
        meta = json.load(open(Path(d) / "meta.json"))
        assert rep["target"] == meta["target"] == TARGET_RESIDUAL
        assert rep["objective"] == meta["objective"] == "reg:absoluteerror"
        assert set(r["variants"]) == {"residual_naive/reg:absoluteerror", "absolute/reg:squarederror",
                                      "residual_naive/reg:squarederror"}
        assert r["variants"]["residual_naive/reg:absoluteerror"] == r["xgboost"]
        assert r["xgboost"]["mae"] < r["naive_now"]["mae"]
        import xgboost as xgb                          # the saved model carries its own target
        m = xgb.XGBRegressor()
        m.load_model(Path(d) / "xgb_reg_h1.json")
        assert m.get_booster().attr("target") == TARGET_RESIDUAL
        assert m.get_booster().attr("objective") == "reg:absoluteerror"
    print("ok: --compare reports the previous setup, meta.json records target + objective")


def test_sticky_city():
    """Reproduces the server problem and checks the fix (h=1: 30 min, h=4: 2 h)."""
    with tempfile.TemporaryDirectory() as d:
        rep = run(sticky_panel(), [1, 4], out=Path(d), compare=True)
    for h, r in rep["horizons"].items():
        v, nv = r["regression"]["variants"], r["regression"]["naive_now"]
        new, old = v["residual_naive/reg:absoluteerror"], v["absolute/reg:squarederror"]
        print(f"   sticky h={h}: MAE new {new['mae']} | previous {old['mae']} | naive {nv['mae']}"
              f"   (R² new {new['r2']} | previous {old['r2']} | naive {nv['r2']})")
        assert new["mae"] < nv["mae"], f"h={h}: new setup should beat naive on MAE"
        assert new["mae"] < old["mae"], f"h={h}: new setup should beat the previous one on MAE"
    h1 = rep["horizons"]["1"]["regression"]
    old, nv = h1["variants"]["absolute/reg:squarederror"], h1["naive_now"]
    assert old["mae"] > nv["mae"] and old["r2"] > nv["r2"], "sticky city should reproduce the server problem"
    for h, r in rep["horizons"].items():
        j = r["jam_lift"]
        assert j is not None and "plain" in j["test"] and "naive_now" in j["test"]
        pl, li = j["test"]["plain"], j["test"]["lifted"]
        assert set(j["groups"]) == {"peak", "offpeak"}
        if j["serve"]:
            assert li["mae"] <= pl["mae"] * 1.02 and li["same_color"] >= pl["same_color"] - 0.01
            assert any(g["serve"] for g in j["groups"].values())
        print(f"   sticky h={h}: jam lift serve={j['serve']} peak hours {j['peak_hours']} | colour "
              f"{pl['same_color']} -> {li['same_color']} | red F1 {pl['red_f1']} -> {li['red_f1']}"
              f" | red forecast {pl['red_forecast']} -> {li['red_forecast']} (observed {pl['red_observed']})")
    print("ok: sticky city — previous setup loses to naive on MAE (as on the server), new one wins")


def test_red_source_serving():
    """Red steps may take the red classifier (xgb_red_h*.json); without that file they are skipped,
    and the jam classifier's own steps stay as they are."""
    import json
    from predict_v2 import serve_scores, uses_red
    X = pd.DataFrame({"cur": [7.0, 2.0, 3.0], "slot_hist_mean": [7.0, 2.0, 3.0]})
    reg = _FakeReg(-2.0, {"target": TARGET_RESIDUAL})                     # -> [5.0, 1.5, 1.5]
    ts = pd.Timestamp("2026-12-02 03:00", tz="UTC")                       # 08:00 Wed, no peak hours -> offpeak
    jl = {"jam_lift": json.dumps({"peak_hours": [], "peak": None,
                                  "offpeak": {"threshold": 0.35, "level": 6.5, "source": "red"},
                                  "orange_threshold": None, "keep_red_p": None})}
    cls, red = _FakeCls([0.1, 0.1, 0.1], jl), _FakeCls([0.6, 0.4, 0.1], {})
    assert uses_red(cls) and not uses_red(_FakeCls([0.1] * 3, {}))
    s, p, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, cls, target_ts=ts, red=red)
    np.testing.assert_allclose(s, [6.5, 6.5, FREE])                       # lifted by p_red, not p_jam
    np.testing.assert_allclose(p, [0.1, 0.1, 0.1])                        # p_congested stays the jam one
    assert info["jam_lift"]["source"] == "red"
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, cls, target_ts=ts)   # file missing
    np.testing.assert_allclose(s, [5.0, FREE, FREE])
    assert info["jam_lift"] is None
    kr = {"jam_lift": json.dumps({"peak_hours": [], "peak": None, "offpeak": None, "orange_threshold": None,
                                  "keep_red_p": 0.5, "keep_red_source": "red"})}
    s, _, info = serve_scores(X, ["cur"], TARGET_ABSOLUTE, 5.5, reg, _FakeCls([0.1] * 3, kr), target_ts=ts, red=red)
    np.testing.assert_allclose(s, [6.5, FREE, FREE])                      # red now + p_red 0.6 >= 0.5
    assert info["keep_red_source"] == "red"
    print("ok: red steps from the red classifier when trained for them; skipped without its file")



def test_transfer():
    """Another city's models (transfer_v2): checked on this city's panel, which they never saw; the
    folder it writes is one predict_v2 serves (the city's own active units, meta naming the source)."""
    import json
    import transfer_v2
    from predict_v2 import choose
    src_p, city_p = synthetic_panel(seed=0), synthetic_panel(n_units=300, seed=5)
    with tempfile.TemporaryDirectory() as d_src, tempfile.TemporaryDirectory() as d_out:
        src, out = Path(d_src), Path(d_out)
        run(src_p, [1, 2], out=src)
        meta = json.load(open(src / "meta.json"))
        active = transfer_v2.active_units(city_p.S)
        assert 0 < active.sum() <= len(active)
        hs, files = transfer_v2.evaluate(city_p, active, transfer_v2.slot_stats(city_p.S, city_p.slots), src, meta, [])
        assert set(hs) == {"1", "2"}
        for h, r in hs.items():
            x, n = r["regression"]["xgboost"]["mae"], r["regression"]["naive_now"]["mae"]
            assert x < n, f"h={h}: transferred model ({x}) should beat naive ({n}) on the same kind of rush hours"
            assert f"xgb_reg_h{h}.json" in files[h]
            assert r["rows"]["origins"] <= transfer_v2.EVAL_DAYS * 48
        rep = transfer_v2.build_report(city_p, active, hs, meta, json.load(open(src / "report.json")), src,
                                       "almaty", transfer_v2.EVAL_DAYS, [])
        transfer_v2.save(out, src, "almaty", meta, rep, files, city_p.units, active)
        m2 = json.load(open(out / "meta.json"))
        assert m2["transfer_from_city"] == "almaty" and m2["horizons"] == [1, 2] and m2["features"] == meta["features"]
        au = pd.read_csv(out / "active_units.csv")
        assert len(au) == len(city_p.units) and au["active"].sum() == active.sum()
        r2 = json.load(open(out / "report.json"))
        assert all(choose(r2, h)[0] for h in (1, 2)), "served where it beat naive here"
        assert not (out / ".staging").exists()
        assert {f.name for f in out.glob("xgb_*")} == {n for v in files.values() for n in v}
    print("ok: transferred models checked on another city's data; the folder predict_v2 serves")


def test_compare_models():
    """compare_models: the transferred and the own model scored on the same rows (the own model's test
    period, its segments); paired interval of the difference; the own one is default only if it wins
    everywhere. A model's schema goes into the connection's search_path."""
    import json
    import compare_models
    import db
    src_p, city_p = synthetic_panel(seed=0), synthetic_panel(n_units=300, seed=5)
    with tempfile.TemporaryDirectory() as d_a, tempfile.TemporaryDirectory() as d_b:
        a_dir, b_dir = Path(d_a), Path(d_b)
        run(src_p, [1, 2], out=a_dir)                      # "another city's" models
        rep_b = run(city_p, [1, 2], out=b_dir)              # the city's own
        a, b = compare_models.model_set(a_dir), compare_models.model_set(b_dir)
        split = int(np.searchsorted(city_p.slots, pd.Timestamp(rep_b["data"]["test_from"])))
        au = pd.read_csv(b_dir / "active_units.csv")
        active = au["active"].values.astype(bool)
        hs = compare_models.compare(city_p, active, split, a, b)
        assert set(hs) == {"1", "2"}
        for h, r in hs.items():
            assert r["winner"] in ("own", "transfer", "tie")
            lo, hi = r["diff"]["ci95"]
            assert lo <= r["diff"]["b_minus_a"] <= hi
            assert r["winner"] == ("own" if hi < 0 else "transfer" if lo > 0 else "tie")
            # the own model on its own test rows = its training report's numbers (same rows, same model)
            assert abs(r["own"]["model_mae"] - rep_b["horizons"][h]["regression"]["xgboost"]["mae"]) < 1e-3, h
        # identical models -> difference exactly 0, a tie
        same = compare_models.paired_ci(np.repeat(np.arange(5), 4), np.ones(20), np.full(20, 2.0), np.full(20, 2.0))
        assert same["b_minus_a"] == 0 and same["ci95"] == [0.0, 0.0]
    seen = {}
    real = db.psycopg.connect
    db.psycopg.connect = lambda **kw: seen.update(kw) or kw
    try:
        db.connect()
        assert "options" not in seen
        tok = db.use_model("own")
        db.connect()
        assert seen["options"] == "-c search_path=own,public"
        db.reset_model(tok)
        try:
            db.use_model("own; drop table x")
            raise AssertionError("unknown model accepted")
        except ValueError:
            pass
    finally:
        db.psycopg.connect = real
    print("ok: two models compared on the same rows (own model = its training numbers); schema via search_path")


def test_city_param():
    """?city= picks that city's database for the whole request (sync endpoints run in worker
    threads); the default city keeps PG_DB; an unknown city is a 400 and nothing leaks after."""
    from fastapi.testclient import TestClient
    import api
    import db

    @api.app.get("/api/_test_city")
    def _tc():
        return {"city": db.current_city(), "db": db.db_name()}
    c = TestClient(api.app)
    assert c.get("/api/_test_city").json() == {"city": "almaty", "db": os.getenv("PG_DB", "traffic")}
    assert c.get("/api/_test_city?city=astana").json() == {"city": "astana", "db": "traffic_astana"}
    assert c.get("/api/_test_city?city=almaty").json()["db"] == os.getenv("PG_DB", "traffic")
    assert c.get("/api/_test_city?city=astana&model=").json()["db"] == "traffic_astana"   # "" = default model
    r = c.get("/api/_test_city?city=paris")
    assert r.status_code == 400 and "astana" in r.json()["detail"]
    assert db.current_city() == "almaty"
    # model files: the API's own city from MODELS, another one only from its mounted folder
    import json
    with tempfile.TemporaryDirectory() as d:
        json.dump({"transfer": {"source_city": "almaty"}}, open(Path(d) / "report.json", "w"))
        old = os.environ.pop("MODELS_DIR_ASTANA", None)
        try:
            assert c.get("/api/report?city=astana").json()["report"] is None      # not mounted
            os.environ["MODELS_DIR_ASTANA"] = d
            assert c.get("/api/report?city=astana").json()["report"]["transfer"]["source_city"] == "almaty"
            (Path(d) / "report.json").write_text('{"half-written')
            assert c.get("/api/report?city=astana").json()["report"] is None      # mid-rewrite: no 500
            # ?model=own: the own model's folder; the comparison lives next to the default model
            (Path(d) / "own").mkdir()
            json.dump({"own": True}, open(Path(d) / "own" / "report.json", "w"))
            json.dump({"default": "transfer"}, open(Path(d) / "compare.json", "w"))
            assert c.get("/api/report?city=astana&model=own").json()["report"] == {"own": True}
            assert c.get("/api/model_compare?city=astana&model=own").json() == {"default": "transfer"}
            assert c.get("/api/report?city=astana&model=x").status_code == 400
        finally:
            os.environ.pop("MODELS_DIR_ASTANA", None)
            if old is not None:
                os.environ["MODELS_DIR_ASTANA"] = old
    print("ok: ?city= -> that city's database per request; unknown city 400; its model files if mounted")


def test_health_backups():
    """/api/health looks for a city's dumps in that city's own folder: another city's folder is mounted into the
    API (BACKUPS_DIR_<CITY>); not mounted = the check is skipped, not a false "no backups"."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import api
    import db
    import health

    @contextmanager
    def empty_db():                               # no tables: the other checks are skipped or say "no data"
        yield SimpleNamespace(info=SimpleNamespace(dbname=db.db_name()),
                              execute=lambda *a: SimpleNamespace(fetchone=lambda: (None,), fetchall=list))

    client, var = TestClient(api.app), "BACKUPS_DIR_ASTANA"

    def backup(city):
        api._cache.clear()
        checks = client.get(f"/api/health?city={city}").json()["checks"]
        return next((c for c in checks if c["name"] == "backup"), None)

    real, old = (api.connect, health.BACKUPS), os.environ.pop(var, None)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        try:
            api.connect, health.BACKUPS = empty_db, Path(a)
            (Path(a) / f"{db.db_name()}-2026-12-25.dump").write_bytes(b"x")
            assert backup("almaty")["status"] == "ok"
            assert backup("astana") is None
            os.environ[var] = b
            assert backup("astana")["status"] == "fail", "mounted and empty: a real problem"
            (Path(b) / "traffic_astana-2026-12-25.dump").write_bytes(b"x")
            assert backup("astana")["status"] == "ok" and "traffic_astana-2026-12-25" in backup("astana")["detail"]
        finally:
            api.connect, health.BACKUPS = real
            api._cache.clear()
            os.environ.pop(var, None)
            if old is not None:
                os.environ[var] = old
    print("ok: a city's database dumps are looked for in its own folder")


if __name__ == "__main__" and "--db" not in __import__("sys").argv:
    test_city_param()
    test_health_backups()
    test_transfer()
    test_compare_models()
    test_red_source_serving()
    test_no_leakage()
    test_serving_matches_training()
    test_serving_choice()
    test_long_forecast_baseline()
    test_training()
    test_residual_score()
    test_training_residual_vs_absolute()
    test_jam_lift_serving()
    test_peak_hours()
    test_weather_frame()
    test_interval()
    test_incidents()
    test_red_share()
    test_closures_llm_mapping()
    test_long_correction_applies_48h()
    test_orange_keep_red_and_groups()
    test_orange_per_group()
    test_bootstrap_ci()
    test_reasons()
    test_calendar()
    test_directed_neighbours()
    test_closure_features()
    test_closure_gate()
    test_sticky_city()


def test_db_end_to_end():
    """
    Separate DB `traffic_test` in the same container: real graph + synthetic observations
    on 1 500 real edges -> train_v2 -> predict_v2 -> forecast rows. Never touches `traffic`.
    """
    import subprocess
    import sys
    from datetime import timedelta

    env = dict(os.environ, PG_DB="traffic_test")
    dex = ["docker", "exec", "-i", "traffic_db"]
    subprocess.run(dex + ["dropdb", "-U", "traffic", "--if-exists", "traffic_test"], check=True)
    subprocess.run(dex + ["createdb", "-U", "traffic", "traffic_test"], check=True)
    root = Path(__file__).resolve().parents[2]
    for f in ("db/schema.sql", "db/functions.sql"):
        subprocess.run(dex + ["psql", "-q", "-U", "traffic", "-d", "traffic_test"],
                       stdin=open(root / f), check=True, stdout=subprocess.DEVNULL)
    py = sys.executable
    subprocess.run([py, "load_graph_db.py"], env=env, check=True)

    os.environ["PG_DB"] = "traffic_test"
    from db import connect
    with connect() as conn:
        ids = [r[0] for r in conn.execute(
            "SELECT edge_id FROM road_edge WHERE highway IN ('primary','secondary') ORDER BY edge_id LIMIT 1500")]
    p = synthetic_panel(n_units=len(ids), days=9)
    with connect() as conn, conn.cursor() as cur:
        with cur.copy("COPY traffic_obs (ts, edge_id, dir, score, n_px) FROM STDIN") as cp:
            for j, ts in enumerate(p.slots):
                for i in np.flatnonzero(~np.isnan(p.S[:, j])):
                    cp.write_row((ts.to_pydatetime(), ids[i], 0, float(p.S[i, j]), 50))
        for ts in p.slots:
            cur.execute("INSERT INTO scrape_run (ts, zoom, finished_at) VALUES (%s, 16, now())", (ts.to_pydatetime(),))
    out = root / "data" / "v2" / "test_models"
    subprocess.run([py, "-c", f"import train_v2 as t; t.OUT = __import__('pathlib').Path('{out}'); "
                    "import sys; sys.argv=['x','--horizons','1','2']; t.main()"], env=env, check=True)
    subprocess.run([py, "-c", f"import predict_v2 as p; p.MODELS = __import__('pathlib').Path('{out}'); p.main()"],
                   env=env, check=True)
    with connect() as conn:
        n, hs = conn.execute("SELECT count(*), array_agg(DISTINCT target_ts - made_at) FROM forecast").fetchone()
    assert n > 0 and len(hs) == 2, (n, hs)
    print(f"ok: DB end-to-end — {n} forecast rows for horizons {sorted(h // timedelta(minutes=30) for h in hs)}")


if __name__ == "__main__" and "--db" in __import__("sys").argv:
    test_db_end_to_end()
