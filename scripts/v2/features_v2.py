"""
V2 features for (edge, direction) "units", built as a dense matrix S[unit, slot].

Why a matrix: ~87k units x 48 slots/day. Long format with groupby/shift would be tens of
millions of rows; S is float32 (NaN = no observation), and every feature is a vectorised
shift / window / sparse-matrix product over it. All features at forecast origin t use
only slots <= t (no leakage); calendar features describe the target slot t+h.

Main entry points:
  load_matrix(conn, start, end)   -> Panel (S, units, slots, static, weather)
  build_rows(panel, h, t_idx)     -> DataFrame of features (+ target) for origins t_idx
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone

import numpy as np
import pandas as pd
import scipy.sparse as sp

from calendar_kz import flags as cal_flags

SLOT = timedelta(minutes=30)
PER_DAY = 48
SLOT_HIST_DAYS = 7  # window of slot_hist_mean; must fit in predict_v2.HISTORY_DAYS
GOOD_SLOT_SHARE = 0.8  # a slot counts for training/statistics if >= this share of tiles was fetched
FREE = 1.5
ALMATY_UTC_OFFSET = 5  # hours; Almaty is UTC+5 all year

HIGHWAY_CODE = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4,
                "unclassified": 5, "residential": 6, "living_street": 7, "service": 8}

FEATURES = [
    # recent history at origin t
    "cur", "lag_1", "lag_2", "lag_3", "diff_1", "roll_mean_6", "roll_std_6", "roll_max_6", "obs_6",
    # same time as the TARGET on previous days
    "day_ago", "week_ago", "slot_hist_mean", "slot_hist_n",
    # neighbours (edges sharing a node) at origin t
    "nb_mean", "nb_max", "nb_mean_lag_1",
    # (direction-aware / 2-hop neighbour features were tried on 2026-12-02 — downstream / upstream
    #  mean and max, their change, neighbours' change, 2 intersections away: A/B on the same split
    #  gave MAE 0.2922 vs 0.2920 at 30 min and 0.3164 vs 0.3164 at 2 h, so they are not used.
    #  _directed / _hop2 stay for the graph neural network experiment, gnn_v2.py)
    # calendar of the target slot (Almaty local time)
    "hour_sin", "hour_cos", "dow", "is_weekend", "minutes_ahead",
    # calendar of the target day (calendar_kz: public holidays + data/v2/calendar.csv)
    "holiday", "school_break", "event",
    # static road attributes
    "highway", "dir", "oneway", "lanes", "length_m", "lat", "lon",
    # weather at origin
    "temp_c", "precip_1h",
    # snow (Open-Meteo snowfall, cm): in the last hour / 6 h (roads stay slippery after it stops) / 24 h
    "snow_1h", "snow_6h", "snow_24h",
]
# Accuracy round 2026-12-09 (exp_accuracy.py, data/v2/exp9): candidate features, all known at the origin t,
# "typical" values from previous days only. build_rows always computes them; the model uses those in FEATURES.
EXTRA_FEATURES = {
    "anom": ["hist_now", "dev_now", "dev_mean_6", "nb_dev", "prof_delta"],      # how unusual the road is now
    "city": ["city_dev", "city_dev_lag2", "area_dev"],                         # ... the whole city / ~2 km area
    "jamfreq": ["slot_jam_share", "slot_red_share", "slot_hist_std"],          # how often the target slot jams
    "trend": ["diff_3", "roll_mean_12", "roll_max_12"],                        # longer trend (6 h)
    "dow": ["dow_hist_mean"],                                                  # same weekday 1-3 weeks ago
}
ALL_EXTRA = [f for g in EXTRA_FEATURES.values() for f in g]
# Taken into the model (same split, 4M training rows, test 05-09.12, 11.4M rows): all four together cut
# MAE 0.2915 -> 0.2890 at 30 min and 0.3252 -> 0.3206 at 2 h and raised jam average precision
# 0.582 -> 0.595 / 0.525 -> 0.536. "dow" is left out: no gain at 30 min, worse at 2 h (0.3271), and it
# would need 3 weeks of history in every live forecast instead of 8 days.
USED_EXTRA = ["anom", "city", "jamfreq", "trend"]
BASE_FEATURES = list(FEATURES)
FEATURES = BASE_FEATURES + [f for g in USED_EXTRA for f in EXTRA_FEATURES[g]]
# The "today" models (3-10 h, models_v2/day) take only "jamfreq": at 6 h it cut MAE 0.3539 -> 0.3410 and the
# map MAE 0.3665 -> 0.3575; with all groups the model stopped after 28 trees and was no better (0.3541) —
# hours ahead, "how unusual it is right now" says little and only adds noise to early stopping.
DAY_EXTRA = ["jamfreq"]
FEATURES_DAY = BASE_FEATURES + [f for g in DAY_EXTRA for f in EXTRA_FEATURES[g]]


def features_for(horizons) -> list[str]:
    """Feature list of a model set: short-term (30 min .. 2 h) or the "today" models (3 .. 10 h)."""
    return list(FEATURES_DAY if max(horizons) > max(SHORT_HORIZONS) else FEATURES)
JAM_SCORE, RED_SCORE = 5.5, 6.5           # orange+ / red (= train_v2 CONGESTED / RED)
AREA_CELL_DEG = (0.02, 0.025)             # ~2.2 x 2.1 km cells in Almaty
# Road closures from the city's Telegram channel (closures.py): the unit's own edge is closed at
# the TARGET time / how many neighbouring units are. Only closures whose post was published by the
# ORIGIN time count (no leakage). train_v2 uses them only once the training period holds enough
# closures (MIN_CLOSURES_FOR_FEATURE); until then they stay out of the model.
CLOSURE_FEATURES = ["closed", "nb_closed"]
CLOSURE_MIN_CONF = 0.6     # = closures.ROUTING_MIN_CONF: the closures routing avoids and the map greys out


@dataclass
class Panel:
    S: np.ndarray            # float32 [n_units, n_slots]
    units: pd.DataFrame      # edge_id, dir + static columns, index = unit row
    slots: pd.DatetimeIndex  # UTC, regular 30-min grid
    weather: pd.DataFrame    # indexed by slot position
    adj: sp.csr_matrix       # unit x unit neighbour matrix (0/1)
    closures: list | None = None   # [Closure]: confident full closures mapped to unit rows


@dataclass
class Closure:
    units: np.ndarray            # unit rows (all directions of the closed edges present in the panel)
    starts_on: date | None
    ends_on: date | None
    time_from: dtime | None
    time_to: dtime | None
    known_at: pd.Timestamp       # UTC time the post was published


def closure_active(c: Closure, ts: pd.Timestamp) -> bool:
    """Same rule as api._active_closures_where: Almaty date within [starts_on, ends_on]; a daily
    window, possibly over midnight (a night window that started the evening before counts)."""
    if c.starts_on is None:
        return False
    loc = ts.tz_convert("UTC") + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    d, tm, prev = loc.date(), loc.time(), loc.date() - timedelta(days=1)
    end = c.ends_on or c.starts_on
    in_d, in_prev = c.starts_on <= d <= end, c.starts_on <= prev <= end
    if c.time_from is None:
        return in_d
    if c.time_to is None:
        return False
    if c.time_from < c.time_to:
        return in_d and c.time_from <= tm < c.time_to
    return (in_d and tm >= c.time_from) or (in_prev and tm < c.time_to)


def closed_units(p: "Panel", origin: pd.Timestamp, target: pd.Timestamp) -> np.ndarray:
    """0/1 per unit: closed at `target` by a closure already announced at `origin`."""
    out = np.zeros(p.S.shape[0], np.float32)
    for c in p.closures or []:
        if c.known_at <= origin and closure_active(c, target):
            out[c.units] = 1
    return out


def load_closures(conn, units: pd.DataFrame) -> list:
    """Confident full closures (or confirmed by a person), not rejected, mapped to unit rows."""
    if conn.execute("SELECT to_regclass('road_closure')").fetchone()[0] is None:
        return []
    rows = _sql(f"""SELECT c.edge_ids, c.starts_on, c.ends_on, c.time_from, c.time_to, p.posted_at
                    FROM road_closure c JOIN closure_post p USING (source, post_id)
                    WHERE c.kind = 'full' AND c.status <> 'rejected'
                      AND (c.status = 'confirmed' OR c.confidence >= {CLOSURE_MIN_CONF})""", conn)
    rows_of = pd.Series(np.arange(len(units)), index=units["edge_id"].values).groupby(level=0).agg(list)
    out = []
    for r in rows.itertuples(index=False):
        u = [i for e in r.edge_ids if e in rows_of.index for i in rows_of[e]]
        if u and r.posted_at is not None:
            out.append(Closure(np.array(u), r.starts_on, r.ends_on, r.time_from, r.time_to,
                               pd.Timestamp(r.posted_at).tz_convert("UTC")))
    return out


def closures_in(p: "Panel", target_idx) -> int:
    """How many closures were active (and already announced) at any of these target slots."""
    n = 0
    for c in p.closures or []:
        if any(c.known_at <= p.slots[0] + SLOT * int(j) and closure_active(c, p.slots[0] + SLOT * int(j))
               for j in target_idx):
            n += 1
    return n


def _sql(q, conn, params=None) -> pd.DataFrame:
    """psycopg3 query -> DataFrame (pd.read_sql warns on non-SQLAlchemy connections)."""
    with conn.cursor() as cur:
        cur.execute(q, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _floor_slot(t: datetime) -> datetime:
    t = t.astimezone(timezone.utc).replace(second=0, microsecond=0)
    return t - timedelta(minutes=t.minute % 30)


def good_slots_sql(min_ok_share: float) -> str:
    """Subquery of slot times whose scrape fetched at least min_ok_share of the tiles.
    A partial run (blocked / network errors) drops the tail of the tile list, i.e. the
    outskirts, so its slot is biased; runs without tile counters (tests) are kept."""
    return ("SELECT ts FROM scrape_run WHERE finished_at IS NOT NULL AND (coalesce(tiles_total, 0) = 0 "
            f"OR coalesce(tiles_ok, 0) + coalesce(tiles_empty, 0) >= {float(min_ok_share)} * tiles_total)")


def load_matrix(conn, start: datetime, end: datetime, min_ok_share: float | None = None) -> Panel:
    """Load traffic_obs in [start, end] into the dense matrix + static info.
    min_ok_share: skip slots whose scrape got fewer tiles (they stay all-NaN columns);
    used for training / statistics, not for live forecasting."""
    start, end = _floor_slot(start), _floor_slot(end)
    slots = pd.date_range(start, end, freq="30min", tz="UTC")
    good = "" if min_ok_share is None else f" AND ts IN ({good_slots_sql(min_ok_share)})"
    obs = _sql(
        "SELECT ts, edge_id, dir, score FROM traffic_obs WHERE ts BETWEEN %(a)s AND %(b)s" + good,
        conn, params={"a": start, "b": end})
    units = (obs[["edge_id", "dir"]].drop_duplicates()
             .sort_values(["edge_id", "dir"]).reset_index(drop=True))
    uidx = pd.Series(np.arange(len(units)), index=pd.MultiIndex.from_frame(units))
    S = np.full((len(units), len(slots)), np.nan, np.float32)
    if len(obs):
        r = uidx.loc[pd.MultiIndex.from_frame(obs[["edge_id", "dir"]])].values
        c = ((pd.to_datetime(obs["ts"], utc=True) - slots[0]) // pd.Timedelta(minutes=30)).values
        S[r, c] = obs["score"].values

    static = _sql(
        """SELECT edge_id, source, target, highway, oneway, length_m, lanes,
                  ST_Y(ST_Centroid(geom)) AS lat, ST_X(ST_Centroid(geom)) AS lon
           FROM road_edge WHERE edge_id = ANY(%(ids)s)""",
        conn, params={"ids": units["edge_id"].unique().tolist()})
    units = units.merge(static, on="edge_id", how="left")
    units["lanes"] = units["lanes"].astype(np.float32)
    units["highway"] = units["highway"].str.replace("_link", "").map(HIGHWAY_CODE).fillna(9).astype(np.int8)

    has_snow = conn.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = 'weather_obs' "
                            "AND column_name = 'snow_1h'").fetchone()[0] > 0      # migrate_006
    weather = _sql("SELECT ts, temp_c, precip_1h" + (", snow_1h" if has_snow else "")
                   + " FROM weather_obs WHERE ts BETWEEN %(a)s AND %(b)s", conn, params={"a": start, "b": end})
    w = weather_frame(slots, weather)

    return Panel(S, units, slots, w, _adjacency(units), load_closures(conn, units))


def weather_frame(slots: pd.DatetimeIndex, weather: pd.DataFrame) -> pd.DataFrame:
    """Weather per slot (row = slot position), gaps of up to 2 slots forward-filled. Values are cast
    to float32 first: pandas refuses to put float64 values like 9.32 into a float32 column
    (lossy setitem) — that broke live forecasting the moment weather started to arrive."""
    cols = ["temp_c", "precip_1h", "snow_1h"]
    w = pd.DataFrame(index=slots, columns=cols, dtype=np.float32)
    if len(weather):
        ts = pd.to_datetime(weather["ts"], utc=True)
        ok = ts.isin(slots).values
        have = [c for c in cols if c in weather.columns]
        w.loc[ts[ok], have] = weather.loc[ok, have].astype(np.float64).values.astype(np.float32)
    w = w.ffill(limit=2).reset_index(drop=True)
    # trailing snow sums up to and including each slot (hourly values sit in two half-hour slots: / 2)
    s = w["snow_1h"]
    w["snow_6h"] = (s.rolling(12, min_periods=6).sum() / 2).astype(np.float32)
    w["snow_24h"] = (s.rolling(48, min_periods=24).sum() / 2).astype(np.float32)
    return w


def _directed(units: pd.DataFrame) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(down, up) unit x unit 0/1 matrices. A unit travels source->target (dir +1, or dir 0 on a
    one-way edge), target->source (dir -1), or either way (dir 0 on a two-way edge: direction not
    separable in the pixels). down[u, v] = v starts where u ends; up[u, v] = v ends where u starts;
    the unit's own edge (U-turn) is excluded."""
    n = len(units)
    d, ow = units["dir"].values, units["oneway"].fillna(0).values.astype(bool)
    s, t, e = units["source"].values, units["target"].values, units["edge_id"].values
    fwd, rev = (d == 1) | ((d == 0) & ow), d == -1
    both = (d == 0) & ~ow
    trips = pd.concat([
        pd.DataFrame({"u": np.flatnonzero(fwd | both), "start": s[fwd | both], "end": t[fwd | both]}),
        pd.DataFrame({"u": np.flatnonzero(rev | both), "start": t[rev | both], "end": s[rev | both]})])
    trips["edge"] = e[trips["u"].values]

    def pairs(a, b):
        m = trips[["u", a, "edge"]].merge(trips[["u", b, "edge"]], left_on=a, right_on=b, suffixes=("", "_v"))
        m = m[m["edge"] != m["edge_v"]].drop_duplicates(["u", "u_v"])
        return sp.csr_matrix((np.ones(len(m), np.float32), (m["u"], m["u_v"])), shape=(n, n))
    return pairs("end", "start"), pairs("start", "end")


def _hop2(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Units exactly two intersections away (neighbours of neighbours, not neighbours, not self)."""
    a = (adj > 0).astype(np.float32)
    a2 = ((a @ a) > 0).astype(np.float32)
    a2 = a2 - a2.multiply(a)
    a2.setdiag(0)
    a2.eliminate_zeros()
    return a2.tocsr()


def _adjacency(units: pd.DataFrame) -> sp.csr_matrix:
    """Units are neighbours if their edges share a node (excluding the unit itself)."""
    n = len(units)
    node_unit = pd.concat([units[["source"]].rename(columns={"source": "node"}).assign(u=np.arange(n)),
                           units[["target"]].rename(columns={"target": "node"}).assign(u=np.arange(n))])
    pairs = node_unit.merge(node_unit, on="node")
    pairs = pairs[pairs.u_x != pairs.u_y].drop_duplicates(["u_x", "u_y"])
    return sp.csr_matrix((np.ones(len(pairs), np.float32), (pairs.u_x, pairs.u_y)), shape=(n, n))


# ------------------------------------------------------------------ helpers
def _col(S, j):
    """Column j of S, all-NaN if out of range (works for vector j)."""
    j = np.asarray(j)
    ok = (j >= 0) & (j < S.shape[1])
    out = np.full((S.shape[0], j.size), np.nan, np.float32)
    out[:, ok] = S[:, j[ok]]
    return out


def _slot_hist(S: np.ndarray, slots: pd.DatetimeIndex, days: float | None = SLOT_HIST_DAYS):
    """
    Causal "typical value" per unit for each slot: mean of S over the same local
    time-of-day and same weekday/weekend type on PREVIOUS days only, limited to the
    last `days` days (None = all history). A fixed window keeps the feature identical
    in training (28 days of data) and in live forecasting (HISTORY_DAYS of data).
    Assumes `slots` is a regular 30-min grid (as built by load_matrix / extend).
    Returns (mean, count) arrays shaped like S.
    """
    local = slots + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    key = np.asarray((local.hour * 2 + local.minute // 30) * 2 + (local.dayofweek >= 5))
    win = None if days is None else int(round(days * PER_DAY))
    mean = np.full(S.shape, np.nan, np.float32)
    cnt = np.zeros(S.shape, np.float32)
    zero = np.zeros((S.shape[0], 1))
    for k in np.unique(key):
        cols = np.flatnonzero(key == k)
        X = S[:, cols]
        cv = np.hstack([zero, np.cumsum(np.nan_to_num(X), axis=1, dtype=np.float64)])
        cm = np.hstack([zero, np.cumsum(~np.isnan(X), axis=1, dtype=np.float64)])
        cur = np.arange(len(cols))
        # earlier occurrences inside the window: positions [lo, cur)
        lo = np.zeros_like(cur) if win is None else np.searchsorted(cols, cols - win, side="left")
        s, n = cv[:, cur] - cv[:, lo], cm[:, cur] - cm[:, lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[:, cols] = np.where(n > 0, s / n, np.nan)
        cnt[:, cols] = n
    return mean, cnt


def slot_stats(S: np.ndarray, slots: pd.DatetimeIndex) -> tuple:
    """_slot_hist plus, over the same causal window, how often the slot was orange+ / red and how
    much the score varies there: (mean, count, jam share, red share, std). Pass as build_rows(hist=)."""
    hm, hn = _slot_hist(S, slots)
    miss = np.isnan(S)
    jam, _ = _slot_hist(np.where(miss, np.nan, S >= JAM_SCORE).astype(np.float32), slots)
    red, _ = _slot_hist(np.where(miss, np.nan, S >= RED_SCORE).astype(np.float32), slots)
    sq, _ = _slot_hist(S * S, slots)
    with np.errstate(invalid="ignore"):
        std = np.sqrt(np.maximum(sq - hm * hm, 0)).astype(np.float32)
    return hm, hn, jam, red, std


def _area_mean(cell: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mean of x (NaN-aware) over the units of each cell, given back per unit (NaN: no cell / data)."""
    m = (cell >= 0) & ~np.isnan(x)
    n_cells = int(cell.max()) + 1 if (cell >= 0).any() else 0
    s = np.bincount(cell[m], weights=x[m], minlength=n_cells)
    c = np.bincount(cell[m], minlength=n_cells)
    out = np.full(len(x), np.nan, np.float32)
    ok = cell >= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = np.where(c[cell[ok]] > 0, s[cell[ok]] / np.maximum(c[cell[ok]], 1), np.nan)
    return out


def area_cells(units: pd.DataFrame) -> np.ndarray:
    """~2 km grid cell of each unit (from its centroid), -1 without coordinates. The cell is a function
    of the coordinates only, so the same road gets the same neighbours in training and live."""
    lat, lon = units["lat"].values.astype(float), units["lon"].values.astype(float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    code = np.floor(lat[ok] / AREA_CELL_DEG[0]).astype(np.int64) * 100_000 + np.floor(lon[ok] / AREA_CELL_DEG[1]).astype(np.int64)
    cell = np.full(len(lat), -1, np.int64)
    if ok.any():
        cell[ok] = np.unique(code, return_inverse=True)[1]
    return cell


def naive_forecast(df: pd.DataFrame) -> np.ndarray:
    """Baseline "traffic in h slots = traffic now" (now -> typical for the slot -> free).
    Used as the yardstick in training and served instead of the model where it loses."""
    return df["cur"].fillna(df["slot_hist_mean"]).fillna(FREE).values


# What the regressor is trained to predict (stored in models_v2/meta.json -> "target"):
#   "absolute"       — the score itself (models trained before the residual change have no
#                      "target" key and are treated as this)
#   "residual_naive" — the CHANGE relative to the naive forecast: y - naive_forecast(X).
#                      Traffic is highly persistent, so learning the deviation from "as now"
#                      is easier; with early stopping the model shrinks to ~0 where it has
#                      nothing to add, i.e. it falls back to the naive forecast by itself.
#   "residual_profile" — the change relative to "typical for this time" (slot_hist_mean, else now):
#                      for hours ahead "as now" is a poor anchor, the typical value of the target
#                      slot is a good one, and the model learns how today's deviation carries over.
TARGET_ABSOLUTE = "absolute"
TARGET_RESIDUAL = "residual_naive"
TARGET_PROFILE = "residual_profile"

# Horizons in half-hour steps. Short-term models (models_v2/) cover 30 min .. 2 h; the "today"
# models (models_v2/day/) forecast 3 .. 10 h ahead from the current state, so that this evening is a
# forecast for today and not the typical-week mean. Even steps only: runs every 30 min alternate
# :00 / :30 origins, so together they still reach every half-hour target.
SHORT_HORIZONS = [1, 2, 3, 4]
DAY_HORIZONS = [6, 8, 10, 12, 14, 16, 18, 20]


def target_base(df: pd.DataFrame, target: str) -> np.ndarray:
    """What the model output is added to: naive forecast, the typical value, or 0."""
    if target == TARGET_RESIDUAL:
        return naive_forecast(df).astype(np.float64)
    if target == TARGET_PROFILE:
        return df["slot_hist_mean"].fillna(df["cur"]).fillna(FREE).values.astype(np.float64)
    if target == TARGET_ABSOLUTE:
        return np.zeros(len(df))
    raise ValueError(f"unknown model target {target!r}")


def model_score(reg, df: pd.DataFrame, features: list[str], target: str) -> np.ndarray:
    """Score forecast of a trained regressor — the ONE place where the model output is turned
    into a score, shared by training (evaluation) and predict_v2 (serving)."""
    return np.clip(target_base(df, target) + reg.predict(df[features]), FREE, 9.5)


def interval_group(df: pd.DataFrame, peak) -> np.ndarray:
    """Calibration group of each row, known at forecast time: the naive level now (free / mid / jam)
    x peak hour of the target (1 / 0). One conformal offset per group (Mondrian conformal) keeps
    ~90% coverage for segments jammed now too, not just on average."""
    base = naive_forecast(df)
    level = np.where(base >= 5.5, "jam", np.where(base >= 2.5, "mid", "free"))
    pk = np.broadcast_to(np.asarray(peak, dtype=bool), len(df)).astype(int).astype(str)
    return np.char.add(np.char.add(level.astype(str), "|"), pk)


def interval_bounds(qmod, df: pd.DataFrame, features: list[str], peak=None, target_ts=None) -> tuple[np.ndarray, np.ndarray]:
    """90% prediction interval of the score from the quantile model (xgb_q_h*.json): its 5% / 95%
    quantiles of the change vs its base (naive, or the typical value for "residual_profile" models),
    widened by the conformal offset stored in the model file — per calibration group when the file
    has them (peak: bool or array; or target_ts to derive it)."""
    b = qmod.get_booster()
    qhat = float(b.attr("conformal_qhat") or 0.0)
    base = target_base(df, b.attr("target") or TARGET_RESIDUAL)
    q = np.asarray(qmod.predict(df[features])).reshape(len(df), -1)
    groups = json.loads(b.attr("conformal_qhat_groups")) if b.attr("conformal_qhat_groups") else None
    if groups:
        if peak is None:
            ph = json.loads(b.attr("conformal_peak_hours") or "[]")
            peak = target_ts is not None and lift_group(target_ts, ph) == "peak"
        qhat = pd.Series(interval_group(df, peak)).map(groups).fillna(qhat).values.astype(np.float64)
    lo, hi = base + q[:, 0] - qhat, base + q[:, -1] + qhat
    return np.clip(np.minimum(lo, hi), FREE, 9.5), np.clip(np.maximum(lo, hi), FREE, 9.5)


# Map colours (api.py LEVELS / _level and the map's scoreColor): green < 2.5 <= yellow < 4.5 <=
# orange < 6.5 <= red < 8.5 <= dark red
COLOR_BOUNDS = [2.5, 4.5, 6.5, 8.5]


def color_level(score) -> np.ndarray:
    """0..4 = green, yellow, orange, red, dark red — the colour a score gets on the map."""
    return np.digitize(np.asarray(score, dtype=float), COLOR_BOUNDS)


def day_type(target_ts) -> str:
    """'weekend' for a Saturday / Sunday / public holiday in Almaty, else 'weekday'. Traffic on such
    days follows another rhythm; the "today" models are judged and served separately for each."""
    loc = pd.Timestamp(target_ts).tz_convert("UTC") + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    return "weekend" if loc.day_of_week >= 5 or cal_flags(loc.date())[0] else "weekday"


def lift_group(target_ts, peak_hours) -> str:
    """'peak' for a weekday target time (Almaty) whose hour is one of peak_hours, else 'offpeak'."""
    loc = pd.Timestamp(target_ts).tz_convert("UTC") + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
    return "peak" if loc.day_of_week < 5 and loc.hour in set(peak_hours) else "offpeak"


def orange_lift(score: np.ndarray, p_congested: np.ndarray, threshold: float) -> np.ndarray:
    """Where the jam classifier says "jam" (p >= its F1-tuned threshold) show at least orange (5.5):
    the median regressor alone drew 2.3x fewer jams than there were (live check 03-05.12)."""
    return np.where(p_congested >= threshold, np.maximum(score, 5.5), score)


def keep_red(score: np.ndarray, p_congested: np.ndarray, cur: np.ndarray, p_min: float) -> np.ndarray:
    """A segment red now stays red when the classifier is at least p_min sure of a jam."""
    with np.errstate(invalid="ignore"):
        m = (np.nan_to_num(cur) >= 6.5) & (p_congested >= p_min)
    return np.where(m, np.maximum(score, 6.5), score)


def jam_lift(score: np.ndarray, p_congested: np.ndarray, threshold: float, level: float) -> np.ndarray:
    """The regressor (absolute error = median) is cautious with rare, sharp jams; where the jam
    classifier is confident (p >= threshold) the score is raised to at least `level`."""
    return np.where(p_congested >= threshold, np.maximum(score, level), score)


def extend(p: Panel, k: int) -> Panel:
    """Append k empty future slots. Live forecasting builds features at the last observed
    slot for targets up to k slots ahead; without the padding the target slot is outside
    the matrix and slot_hist_mean / slot_hist_n come out empty (unlike in training)."""
    if k <= 0:
        return p
    S = np.hstack([p.S, np.full((p.S.shape[0], k), np.nan, np.float32)])
    slots = p.slots.append(pd.date_range(p.slots[-1] + SLOT, periods=k, freq="30min"))
    return Panel(S, p.units, slots, p.weather, p.adj, p.closures)


def _nanmean(x, axis=None):
    with warnings.catch_warnings():                 # all-NaN rows -> NaN, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def _nanmax(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(x, axis=axis)


def _nb_mean(adj: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Neighbour mean of vector x (NaN-aware)."""
    m = ~np.isnan(x)
    s = adj @ np.where(m, x, 0)
    c = adj @ m.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan).astype(np.float32)


def _nb(adj: sp.csr_matrix, x: np.ndarray):
    """Neighbour mean and max of vector x (NaN-aware)."""
    m = ~np.isnan(x)
    mean = _nb_mean(adj, x)
    # max via sparse: replace missing with -inf
    xx = np.where(m, x, -np.inf)
    A = adj.tocoo()
    mx = np.full(len(x), -np.inf, np.float32)
    np.maximum.at(mx, A.row, xx[A.col])
    mx[np.isinf(mx)] = np.nan
    return mean, mx


def build_rows(p: Panel, h: int, t_idx, with_target: bool = True,
               hist: tuple | None = None, unit_mask: np.ndarray | None = None,
               frac: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """
    Feature rows for every unit at each origin slot index in t_idx, forecasting t+h.
    If with_target, rows whose target is missing are dropped.
    hist = precomputed slot_stats(S, slots) (or the older (mean, count) of _slot_hist) to avoid
    recomputation. unit_mask = only these units get rows (neighbour / city features still use all
    units). frac < 1 = random subsample of rows (memory cap for training).
    """
    rng = np.random.default_rng(seed)
    S, n = p.S, p.S.shape[0]
    if hist is None:
        hist = slot_stats(S, p.slots)
    elif len(hist) < 5:
        hist = tuple(hist[:2]) + slot_stats(S, p.slots)[2:]
    hm, hn, jam, red, sd = hist
    static = p.units
    cell = area_cells(static)
    frames = []
    for t in np.atleast_1d(t_idx):
        tgt = t + h
        y = _col(S, [tgt])[:, 0] if with_target else None
        keep = ~np.isnan(y) if with_target else np.ones(n, bool)
        if unit_mask is not None:
            keep &= unit_mask
        if frac < 1:
            keep &= rng.random(n) < frac
        if not keep.any():
            continue
        W = _col(S, np.arange(t - 5, t + 1))       # last 6 slots incl. t
        cur = W[:, -1]
        with np.errstate(invalid="ignore"):
            rm, rs, rx = np.nanmean(W, 1), np.nanstd(W, 1), np.nanmax(W, 1)
        nbm, nbx = _nb(p.adj, cur)
        nbm1, _ = _nb(p.adj, W[:, -2])
        # how unusual the road / area / city is now: deviation from the typical value of each slot
        Hw = _col(hm, np.arange(t - 5, t + 1))
        Dw = W - Hw
        dev = Dw[:, -1]
        W12 = _col(S, np.arange(t - 11, t + 1))
        lag2 = _col(S, [t - 2])[:, 0] - _col(hm, [t - 2])[:, 0]
        hm_t = _col(hm, [tgt])[:, 0]
        extra = {
            "hist_now": Hw[:, -1], "dev_now": dev, "dev_mean_6": _nanmean(Dw, 1),
            "nb_dev": _nb_mean(p.adj, dev), "prof_delta": hm_t - Hw[:, -1],
            "city_dev": np.float32(_nanmean(dev)), "city_dev_lag2": np.float32(_nanmean(lag2)),
            "area_dev": _area_mean(cell, dev),
            "slot_jam_share": _col(jam, [tgt])[:, 0], "slot_red_share": _col(red, [tgt])[:, 0],
            "slot_hist_std": _col(sd, [tgt])[:, 0],
            "diff_3": cur - W[:, -4], "roll_mean_12": _nanmean(W12, 1), "roll_max_12": _nanmax(W12, 1),
            "dow_hist_mean": _nanmean(_col(S, [tgt - 7 * PER_DAY * k for k in (1, 2, 3)]), 1),
        }
        ts_t = p.slots[0] + pd.Timedelta(minutes=30 * tgt)
        local = ts_t + pd.Timedelta(hours=ALMATY_UTC_OFFSET)
        closed = closed_units(p, p.slots[0] + pd.Timedelta(minutes=30 * int(t)), ts_t)
        hour = local.hour + local.minute / 60
        in_range = 0 <= tgt < S.shape[1]
        f = pd.DataFrame({
            "cur": cur, "lag_1": W[:, -2], "lag_2": W[:, -3], "lag_3": W[:, -4],
            "diff_1": cur - W[:, -2], "roll_mean_6": rm, "roll_std_6": rs, "roll_max_6": rx,
            "obs_6": (~np.isnan(W)).sum(1).astype(np.int8),
            "day_ago": _col(S, [tgt - PER_DAY])[:, 0], "week_ago": _col(S, [tgt - 7 * PER_DAY])[:, 0],
            "slot_hist_mean": hm[:, tgt] if in_range else np.nan,
            "slot_hist_n": hn[:, tgt] if in_range else 0,
            "nb_mean": nbm, "nb_max": nbx, "nb_mean_lag_1": nbm1,
            "hour_sin": np.float32(np.sin(2 * np.pi * hour / 24)),
            "hour_cos": np.float32(np.cos(2 * np.pi * hour / 24)),
            "dow": np.int8(local.dayofweek), "is_weekend": np.int8(local.dayofweek >= 5),
            **dict(zip(("holiday", "school_break", "event"), map(np.int8, cal_flags(local.date())))),
            "minutes_ahead": np.int16(30 * h),
            "highway": static["highway"].values, "dir": static["dir"].values.astype(np.int8),
            "oneway": static["oneway"].values.astype(np.int8), "lanes": static["lanes"].values,
            "length_m": static["length_m"].values, "lat": static["lat"].values, "lon": static["lon"].values,
            "temp_c": p.weather["temp_c"].iloc[t] if t < len(p.weather) else np.nan,
            "precip_1h": p.weather["precip_1h"].iloc[t] if t < len(p.weather) else np.nan,
            **{c: (p.weather[c].iloc[t] if c in p.weather and t < len(p.weather) else np.nan)
               for c in ("snow_1h", "snow_6h", "snow_24h")},
            "closed": closed.astype(np.int8), "nb_closed": (p.adj @ closed).astype(np.float32),
            **extra,
        })
        f["unit"] = np.arange(n)
        f["t"] = t
        if with_target:
            f["y"] = y
        frames.append(f[keep])
    if not frames:
        return pd.DataFrame(columns=list(dict.fromkeys(FEATURES + CLOSURE_FEATURES + ALL_EXTRA)) + ["unit", "t"]
                            + (["y"] if with_target else []))
    out = pd.concat(frames, ignore_index=True)
    # slot_hist_mean is the typical value for the target slot; when there is no history
    # yet, leave NaN (XGBoost handles missing natively — no leaky fill)
    return out
