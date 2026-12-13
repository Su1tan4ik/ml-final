"""
Monthly forecast of Kazakhstan rail freight (teacher's task: rail freight for companies, forecast a month).

Data: Bureau of National Statistics (stat.gov.kz, dynamic tables "Транспорт", sheet «Железнодорожный»):
  * freight carried, thousand tonnes, monthly since 2007  (element 445258)
  * freight turnover, million tonne-km, monthly since 2007 (element 3885)
Break in the series: from 2025 (rows marked "*") empty wagons are no longer counted, the level drops
~15-25 %. Models therefore work on the month-to-month change in log (d = log y_t - log y_{t-1}), where the
break is a single jump (January 2025), flagged as a feature, instead of a level shift over every month.

Models, all forecasting the next month from data strictly before it:
  naive           y_{t-1}
  seasonal_naive  y_{t-12}                                      (wrong across the break)
  seasonal_ratio  y_{t-1} * y_{t-12} / y_{t-13}                 (last month's level, last year's change)
  month_mean      y_{t-1} * exp(mean d of this calendar month over the last 5 years)
  ridge           y_{t-1} * exp(ridge on month dummies, d_{t-1}, d_{t-2}, d_{t-12}, break flags)
  xgb             same features, XGBoost (small: ~200 rows of history)
Evaluation: rolling origin, each month of 2022-01 .. last, refit on everything before it.
90% interval: empirical 5/95% quantiles of the model's own earlier out-of-sample errors in log
(at least 24 of them), so coverage is measured honestly on months after those errors.

    python rail_monthly.py fetch       # download -> data/rail/rail_monthly.csv (needs openpyxl)
    python rail_monthly.py evaluate    # backtest table -> data/rail/backtest.json
    python rail_monthly.py forecast    # next months with the best model -> data/rail/forecast.json
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "rail"
RAW = DATA / "raw"
CSV = DATA / "rail_monthly.csv"
SOURCES = {"tonnes_kt": 445258, "tkm_mln": 3885}
URL = "https://stat.gov.kz/api/iblock/element/{}/file/ru/"
SHEET = "Железнодорожный"
MONTHS = ["январь", "февраль", "март", "апрель", "май", "июнь",
          "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь"]
TEST_FROM = "2022-01"
MIN_ERRS = 24                      # earlier out-of-sample errors needed for an interval
MODELS = ["naive", "seasonal_naive", "seasonal_ratio", "month_mean", "ridge", "xgb"]


# ---------------------------------------------------------------- data
def fetch() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cols = {}
    for name, el in SOURCES.items():
        f = RAW / f"stat_{el}.xlsx"
        req = urllib.request.Request(URL.format(el), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
        cols[name] = parse(f)
    df = pd.concat(cols, axis=1).dropna(how="all")
    df.columns = list(cols)
    df["new_method"] = [int(m in NEW_METHOD_MONTHS) for m in df.index]
    df.index.name = "month"
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV)
    print(f"{len(df)} months {df.index[0]} .. {df.index[-1]} -> {CSV}")
    return df


NEW_METHOD_MONTHS: set[str] = set()


def parse(path: Path) -> pd.Series:
    """Sheet «Железнодорожный»: a row per year (2025* = without empty wagons), a column per month."""
    raw = pd.read_excel(path, sheet_name=SHEET, header=None)
    out = {}
    for _, row in raw.iterrows():
        vals = [v for v in row.tolist() if not (isinstance(v, float) and np.isnan(v))]
        if not vals:
            continue
        year = str(vals[0]).strip()
        star = year.endswith("*")
        year = year.rstrip("*")
        if not (year.isdigit() and len(year) == 4):
            continue
        for m, v in enumerate(vals[1:13], start=1):
            key = f"{year}-{m:02d}"
            try:
                out[key] = float(v)
            except (TypeError, ValueError):          # "х" / "-" = no data
                continue
            if star:
                NEW_METHOD_MONTHS.add(key)
    return pd.Series(out).sort_index()


def load(target: str) -> pd.DataFrame:
    df = pd.read_csv(CSV, index_col="month")
    df = df[[target, "new_method"]].dropna().rename(columns={target: "y"})
    df["ly"] = np.log(df["y"])
    df["d"] = df["ly"].diff()
    df["m"] = [int(k[5:7]) for k in df.index]
    df["jump"] = df["new_method"].diff().fillna(0).clip(lower=0)      # first month of the new method
    return df


# ---------------------------------------------------------------- features / models
def features(df: pd.DataFrame) -> pd.DataFrame:
    """Row t: what is known before month t, to explain d_t."""
    X = pd.DataFrame(index=df.index)
    for m in range(2, 13):
        X[f"m{m}"] = (df["m"] == m).astype(float)
    X["d1"] = df["d"].shift(1)
    X["d2"] = df["d"].shift(2)
    X["d12"] = df["d"].shift(12)
    X["jump"] = df["jump"]                         # the break happens in month t itself
    X["jump12"] = df["jump"].shift(12).fillna(0)    # last year's same-month change was the break
    X["jump1"] = df["jump"].shift(1).fillna(0)
    return X


def predict_one(df: pd.DataFrame, i: int, model: str) -> float:
    """Forecast of y at position i from rows < i (log space)."""
    hist = df.iloc[:i]
    ly1 = hist["ly"].iloc[-1]
    if model == "naive":
        return ly1
    if model == "seasonal_naive":
        return hist["ly"].iloc[-12]
    if model == "seasonal_ratio":
        jump_cross = df["jump"].iloc[i - 12]       # last year's same-month change was the break: skip it
        return ly1 + (0.0 if jump_cross else hist["ly"].iloc[-12] - hist["ly"].iloc[-13])
    if model == "month_mean":
        m = df["m"].iloc[i]
        past = hist[(hist["m"] == m) & (hist["jump"] == 0)]["d"].dropna().tail(5)
        return ly1 + (past.mean() if len(past) else 0.0) + df["jump"].iloc[i] * jump_size(hist)
    X = features(df)
    tr = X.iloc[:i].join(df["d"].iloc[:i]).dropna()
    xt = X.iloc[[i]].fillna(0.0)
    if model == "ridge":
        from sklearn.linear_model import Ridge
        r = Ridge(alpha=1.0).fit(tr.drop(columns="d"), tr["d"])
        return ly1 + float(r.predict(xt)[0])
    if model == "xgb":
        import xgboost as xgb
        r = xgb.XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                             min_child_weight=3, objective="reg:absoluteerror", random_state=0)
        r.fit(tr.drop(columns="d"), tr["d"])
        return ly1 + float(r.predict(xt)[0])
    raise ValueError(model)


def jump_size(hist: pd.DataFrame) -> float:
    """Size of the method break in log (known once January 2025 is observed; 0 before)."""
    j = hist[hist["jump"] == 1]
    if j.empty:
        return 0.0
    k = hist.index.get_loc(j.index[0])
    past = hist[(hist["m"] == hist["m"].iloc[k]) & (hist["jump"] == 0)]["d"].dropna().tail(5)
    return float(hist["d"].iloc[k] - (past.mean() if len(past) else 0.0))


# ---------------------------------------------------------------- backtest
def backtest(df: pd.DataFrame) -> pd.DataFrame:
    start = df.index.get_loc(TEST_FROM) if TEST_FROM in df.index else 36
    rows = []
    for i in range(start, len(df)):
        r = {"month": df.index[i], "y": df["y"].iloc[i], "new_method": int(df["new_method"].iloc[i]),
             "jump": int(df["jump"].iloc[i])}
        for mdl in MODELS:
            r[mdl] = float(np.exp(predict_one(df, i, mdl)))
        rows.append(r)
    return pd.DataFrame(rows).set_index("month")


def interval_errors(df: pd.DataFrame, model: str, upto: int, n: int = 120) -> np.ndarray:
    """Out-of-sample log errors of `model` on the n months before position `upto` (each refit)."""
    errs = []
    for i in range(max(36, upto - n), upto):
        if df["jump"].iloc[i]:
            continue                                # the break itself is not a forecast error to repeat
        errs.append(df["ly"].iloc[i] - predict_one(df, i, model))
    return np.array(errs)


def metrics(bt: pd.DataFrame, mask=None) -> dict:
    b = bt if mask is None else bt[mask]
    out = {}
    for mdl in MODELS:
        e = (b[mdl] - b["y"]).abs()
        out[mdl] = {"mae": round(float(e.mean()), 1), "mape": round(float((e / b["y"]).mean() * 100), 2)}
    return out


def evaluate(target: str) -> dict:
    df = load(target)
    bt = backtest(df)
    no_jump = bt["jump"] == 0
    res = {"target": target, "months": len(bt), "from": bt.index[0], "to": bt.index[-1],
           "all": metrics(bt, no_jump),
           "old_method_2022_2024": metrics(bt, no_jump & (bt["new_method"] == 0)),
           "new_method_2025_on": metrics(bt, no_jump & (bt["new_method"] == 1)),
           "break_month": {m: round(float(bt.loc[bt["jump"] == 1, m].iloc[0] - bt.loc[bt["jump"] == 1, "y"].iloc[0]), 1)
                           for m in MODELS} if bt["jump"].any() else None}
    best = min(MODELS, key=lambda m: res["all"][m]["mape"])
    res["best"] = best
    # interval coverage of the best model on 2024-01 .. last (errors from months before each)
    cov, width = [], []
    for i in range(df.index.get_loc("2024-01"), len(df)):
        if df["jump"].iloc[i]:
            continue
        e = interval_errors(df, best, i)
        if len(e) < MIN_ERRS:
            continue
        lo, hi = np.quantile(e, [0.05, 0.95])
        p = predict_one(df, i, best)
        cov.append((int(df["new_method"].iloc[i]), p + lo <= df["ly"].iloc[i] <= p + hi))
        width.append(float(np.exp(p + hi) - np.exp(p + lo)))
    part = lambda k: [c for nm, c in cov if nm == k]
    res["interval90"] = {"months": len(cov), "coverage": round(float(np.mean([c for _, c in cov])), 3) if cov else None,
                         "coverage_2024": round(float(np.mean(part(0))), 3) if part(0) else None,
                         "coverage_2025_on": round(float(np.mean(part(1))), 3) if part(1) else None,
                         "mean_width": round(float(np.mean(width)), 1) if width else None}
    bt.round(1).to_csv(DATA / f"backtest_{target}.csv")
    return res


def forecast(target: str, model: str, horizon: int = 3) -> dict:
    """Next `horizon` months: recursive (each forecast fed back as if observed)."""
    df = load(target)
    e = interval_errors(df, model, len(df))
    lo, hi = np.quantile(e, [0.05, 0.95])
    out = []
    for h in range(1, horizon + 1):
        last = df.index[-1]
        y, mth = int(last[:4]), int(last[5:7]) + 1
        if mth == 13:
            y, mth = y + 1, 1
        key = f"{y}-{mth:02d}"
        df.loc[key] = {"y": np.nan, "new_method": 1, "ly": np.nan, "d": np.nan, "m": mth, "jump": 0}
        p = predict_one(df, len(df) - 1, model)
        s = np.sqrt(h)                                     # wider further ahead (errors add up)
        out.append({"month": key, "forecast": round(float(np.exp(p)), 1),
                    "lo90": round(float(np.exp(p + lo * s)), 1), "hi90": round(float(np.exp(p + hi * s)), 1)})
        df.loc[key, ["ly", "y"]] = [p, np.exp(p)]
        df.loc[key, "d"] = df["ly"].iloc[-1] - df["ly"].iloc[-2]
    return {"target": target, "model": model, "made_from": str(df.index[-horizon - 1]), "months": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "evaluate", "forecast"])
    ap.add_argument("--target", default="all", choices=["all", *SOURCES])
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch()
        return
    targets = list(SOURCES) if a.target == "all" else [a.target]
    if a.cmd == "evaluate":
        res = [evaluate(t) for t in targets]
        for r in res:
            print(f"\n== {r['target']}: {r['months']} months {r['from']} .. {r['to']} (1 month ahead)")
            print(f"{'model':16} {'MAPE all':>9} {'2022-24':>8} {'2025+':>7} {'MAE all':>9}  break month error")
            for m in MODELS:
                print(f"{m:16} {r['all'][m]['mape']:8.2f}% {r['old_method_2022_2024'][m]['mape']:7.2f}% "
                      f"{r['new_method_2025_on'][m]['mape']:6.2f}% {r['all'][m]['mae']:9.1f}  "
                      f"{(r['break_month'] or {}).get(m, '')}")
            print(f"best: {r['best']}; 90% interval on 2024+: {r['interval90']}")
        (DATA / "backtest.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        return
    bt = json.loads((DATA / "backtest.json").read_text()) if (DATA / "backtest.json").exists() else []
    best = {r["target"]: r["best"] for r in bt}
    res = [forecast(t, best.get(t, "seasonal_ratio")) for t in targets]
    for r in res:
        print(f"\n== {r['target']} ({r['model']}), data up to {r['made_from']}")
        for m in r["months"]:
            print(f"  {m['month']}: {m['forecast']:.0f}  [90%: {m['lo90']:.0f} .. {m['hi90']:.0f}]")
    (DATA / "forecast.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
