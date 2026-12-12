"""
A city's two models on the SAME forecasts (env CITY): another city's models checked here
(transfer_v2 -> models_v2, forecasts in public.forecast) and the city's own model trained on its
own data (train_v2 --out models_v2/own, forecasts in own.forecast). The rows are every forecast
whose target lies in the own model's test period or later — data it did not train on — for the
segments it models; the transferred model never saw this city at all, so on these rows both are out
of sample and the comparison is fair.

Each model is scored as the map would show it (predict_v2's rules: the model only where its own
report says it beats "as now", its jam lifts) and as the plain regressor. Per horizon: MAE and
jam / red F1 of both, "as now" on the same rows, and a 95% block-bootstrap interval (resampling
forecast moments) of the map MAE difference own - transferred.
Winner per horizon: the one whose interval excludes 0, else a tie. The map's default model is the
own one only when it wins at every horizon; otherwise the transferred one, the simpler choice while
in doubt (docs/ASTANA.md). Writes models_v2/compare.json (API /api/model_compare, "Models" tab).

    CITY=astana python compare_models.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from city import CITY
from common import ROOT
from db import connect
from features_v2 import (GOOD_SLOT_SHARE, SHORT_HORIZONS, SLOT_HIST_DAYS, TARGET_ABSOLUTE, build_rows, load_matrix,
                         model_score, naive_forecast, slot_stats)
from predict_v2 import choose, uses_red
from train_v2 import BOOTSTRAP_B, map_metrics, reg_metrics
from transfer_v2 import load, served_map

MODELS = ROOT / "models_v2"
MIN_ROWS = 1000


def model_set(d: Path) -> dict | None:
    if not (d / "meta.json").exists():
        return None
    rep = d / "report.json"
    return {"dir": d, "meta": json.load(open(d / "meta.json")), "report": json.load(open(rep)) if rep.exists() else {}}


def scores(m: dict, X: pd.DataFrame, h: int, slots) -> tuple[np.ndarray | None, np.ndarray, str]:
    """(plain regressor score or None, the score the map shows, "xgboost" / "naive_now")."""
    d, meta, rep = m["dir"], m["meta"], m["report"]
    feats, target = meta["features"], meta.get("target", TARGET_ABSOLUTE)
    reg_f = d / f"xgb_reg_h{h}.json"
    if h not in meta["horizons"] or not reg_f.exists():
        return None, np.clip(naive_forecast(X), 1.5, 9.5), "naive_now"
    reg = load(reg_f, xgb.XGBRegressor)
    plain = model_score(reg, X, feats, target)
    use_reg, use_cls = choose(rep, h)
    cls = red = None
    if use_cls and str(h) in meta.get("thresholds", {}) and (d / f"xgb_cls_h{h}.json").exists():
        cls = load(d / f"xgb_cls_h{h}.json", xgb.XGBClassifier)
        if uses_red(cls) and (d / f"xgb_red_h{h}.json").exists():
            red = load(d / f"xgb_red_h{h}.json", xgb.XGBClassifier)
    shown, _ = served_map(X, feats, target, reg if use_reg else None, cls, red, slots, h)
    return plain, shown, "xgboost" if use_reg else "naive_now"


def paired_ci(t, y, a, b, n_boot=BOOTSTRAP_B, seed=0) -> dict:
    """95% interval of MAE(b) - MAE(a), resampling forecast moments (all segments of one moment together)."""
    g = (pd.DataFrame({"t": t, "ea": np.abs(a - y), "eb": np.abs(b - y)})
         .groupby("t").agg(n=("ea", "size"), ea=("ea", "sum"), eb=("eb", "sum")).to_numpy(float))
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    n, ea, eb = g[idx].sum(1).T
    d = eb / n - ea / n
    return {"b_minus_a": round(float(np.abs(b - y).mean() - np.abs(a - y).mean()), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "p_b_not_better": round(float(np.mean(d >= 0)), 4), "blocks": int(len(g))}


def compare(panel, active: np.ndarray, split: int, a: dict, b: dict) -> dict:
    """Per horizon: both models on the rows whose target is at or after slot `split`."""
    T = panel.S.shape[1]
    hist = slot_stats(panel.S, panel.slots)
    out = {}
    for h in SHORT_HORIZONS:
        if h not in a["meta"]["horizons"] and h not in b["meta"]["horizons"]:
            continue
        X = build_rows(panel, h, np.arange(max(0, split - h), T - h), hist=hist, unit_mask=active)
        if len(X) < MIN_ROWS:
            continue
        y, naive, t = X["y"].values, naive_forecast(X), X["t"].values
        res = {"rows": int(len(X)), "origins": int(len(np.unique(t))), "naive_now": map_metrics(y, naive)}
        shown = {}
        for k, m in (("transfer", a), ("own", b)):
            plain, shown[k], served = scores(m, X, h, panel.slots)
            res[k] = {"model_mae": reg_metrics(y, plain)["mae"] if plain is not None else None,
                      "served": served, "map": map_metrics(y, shown[k])}
        res["diff"] = paired_ci(t, y, shown["transfer"], shown["own"])
        lo, hi = res["diff"]["ci95"]
        res["winner"] = "own" if hi < 0 else "transfer" if lo > 0 else "tie"
        out[str(h)] = res
        print(f"h={h}: {len(X):,} rows | map MAE transfer {res['transfer']['map']['mae']} vs own {res['own']['map']['mae']}"
              f" vs naive {res['naive_now']['mae']} | own - transfer {res['diff']['b_minus_a']} {res['diff']['ci95']}"
              f" -> {res['winner']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transfer", type=Path, default=MODELS, help="the transferred models (transfer_v2)")
    ap.add_argument("--own", type=Path, default=MODELS / "own", help="the city's own models (train_v2 --out)")
    ap.add_argument("--out", type=Path, default=MODELS / "compare.json")
    args = ap.parse_args()
    t0 = time.time()
    a, b = model_set(args.transfer), model_set(args.own)
    if a is None or b is None:
        raise SystemExit("need both model folders (transfer_v2 and train_v2 --out models_v2/own) — nothing compared")
    test_from = pd.Timestamp(b["report"]["data"]["test_from"])
    if test_from.tzinfo is None:
        test_from = test_from.tz_localize("UTC")
    with connect() as conn:
        lo_ts, hi_ts = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        # + the history the "typical for this time" features of the first test day need
        lo_ts = max(lo_ts, test_from.to_pydatetime() - timedelta(days=SLOT_HIST_DAYS + 1))
        panel = load_matrix(conn, lo_ts, hi_ts, min_ok_share=GOOD_SLOT_SHARE)
    split = int(np.searchsorted(panel.slots, test_from))
    au = pd.read_csv(args.own / "active_units.csv")
    au = au[au.active]
    active = pd.MultiIndex.from_frame(panel.units[["edge_id", "dir"]]).isin(pd.MultiIndex.from_frame(au[["edge_id", "dir"]]))
    print(f"{CITY}: rows with targets from {test_from:%m-%d %H:%M} UTC (own model's test period) to "
          f"{panel.slots[-1]:%m-%d %H:%M}; {int(active.sum()):,} segments the own model forecasts")
    hs = compare(panel, active, split, a, b)
    if not hs:
        raise SystemExit("too few rows in the own model's test period — nothing compared")
    default = "own" if all(r["winner"] == "own" for r in hs.values()) else "transfer"
    tr = a["report"].get("transfer") or {}
    res = {"made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "city": CITY,
           "test_from": test_from.isoformat(), "test_to": panel.slots[-1].isoformat(),
           "models": {"transfer": {"schema": None, "source_city": tr.get("source_city"),
                                   "trained_at": tr.get("source_trained_at")},
                      "own": {"schema": "own", "trained_at": b["report"].get("trained_at"),
                              "train_from": b["report"]["data"]["from"], "test_from": b["report"]["data"]["test_from"],
                              "slots_with_data": b["report"]["data"].get("slots_with_data")}},
           "horizons": hs, "default": default,
           "rule": "winner per horizon: 95% interval of the map MAE difference excludes 0; the own model "
                   "becomes the map's default only when it wins at every horizon"}
    tmp = args.out.with_suffix(".json.tmp")      # atomic: the API may read it at any moment
    json.dump(res, open(tmp, "w"), indent=2, ensure_ascii=False)
    os.replace(tmp, args.out)
    print(f"default on the map: {default}; saved {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
