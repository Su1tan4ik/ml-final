"""
Model comparison for V1 (tile-level) data — experiment only, the main pipeline is untouched.

Uses exactly the same data, features and out-of-time 80/20 split as train.py
(train.load_and_split), so XGBoost here reproduces models/report.json.

  1. Hold-out comparison: naive / Ridge / Logistic / RandomForest / XGBoost / LightGBM / CatBoost
     (regression: R2, MAE, RMSE; classification: F1, precision, recall, ROC-AUC, PR-AUC; fit time).
     Boosters get comparable settings (300 trees, depth 6, lr 0.05) — no tuning for any model.
     Classifier thresholds are tuned like in train.py (last 15% of train, time-ordered).
  2. XGBoost importance: gain vs weight vs mean |SHAP|.
  3. Time-series CV: expanding window over snapshots (TimeSeriesSplit on unique timestamps, 5 folds).
  4. Block bootstrap over test snapshots (rows of one snapshot are resampled together, because they
     are correlated): 95% CI of metrics and of the XGBoost-vs-naive difference; Wilcoxon test on
     per-snapshot MAE.

Run from the repo root:
    venv/bin/python experiments/model_comparison.py
Needs: pip install -r experiments/requirements.txt   (lightgbm, catboost on top of requirements.txt)
Writes experiments/results/model_comparison.{json,md}
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import catboost as cb  # noqa: E402
import lightgbm as lgb  # noqa: E402
import shap  # noqa: E402
import xgboost as xgb  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,  # noqa: E402
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import train as T  # noqa: E402  (same FEATURES, split and threshold tuning as the main pipeline)

OUT = ROOT / "experiments" / "results"
SEED = 42
N_BOOT = 2000
F, TGT, THR = T.FEATURES, T.TARGET, T.CONGESTION_THRESHOLD

REGRESSORS = {
    "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                                  random_state=SEED, n_jobs=-1),
    "XGBoost": lambda: xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                        colsample_bytree=0.8, min_child_weight=5,
                                        random_state=SEED, n_jobs=-1),          # = train.py
    "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=300, max_depth=6, num_leaves=63, learning_rate=0.05,
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                          random_state=SEED, n_jobs=-1, verbose=-1),
    "CatBoost": lambda: cb.CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05,
                                             random_seed=SEED, verbose=0, thread_count=-1),
}
CLASSIFIERS = {
    "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=12,
                                                   random_state=SEED, n_jobs=-1),  # = train.py
    "XGBoost": lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                         random_state=SEED, n_jobs=-1),           # = train.py
    "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=200, max_depth=6, num_leaves=63, learning_rate=0.05,
                                           random_state=SEED, n_jobs=-1, verbose=-1),
    "CatBoost": lambda: cb.CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05,
                                              random_seed=SEED, verbose=0, thread_count=-1),
}


def reg_m(y, p):
    return {"R2": round(r2_score(y, p), 4), "MAE": round(mean_absolute_error(y, p), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 4)}


def cls_m(y, pred, proba=None):
    d = {"F1": round(f1_score(y, pred), 4), "precision": round(precision_score(y, pred, zero_division=0), 4),
         "recall": round(recall_score(y, pred, zero_division=0), 4)}
    if proba is not None:
        d["ROC_AUC"] = round(roc_auc_score(y, proba), 4)
        d["PR_AUC"] = round(average_precision_score(y, proba), 4)
    return d


def holdout(tr, te):
    Xtr, Xte, ytr, yte = tr[F], te[F], tr[TGT], te[TGT].values
    reg = {"Naive (last value)": {**reg_m(yte, te["lag_1"].values), "fit_s": 0.0},
           "Time profile (slot_hist_mean)": {**reg_m(yte, te["slot_hist_mean"].values), "fit_s": 0.0}}
    preds = {"naive": te["lag_1"].values}
    for name, make in REGRESSORS.items():
        t0 = time.time()
        m = make().fit(Xtr, ytr)
        fit_s = time.time() - t0
        p = m.predict(Xte)
        reg[name] = {**reg_m(yte, p), "fit_s": round(fit_s, 1)}
        preds[name] = p
        if name == "XGBoost":
            preds["_xgb_model"] = m
        print(f"  reg {name:<14s} {reg[name]}")

    ytr_c, yte_c = (ytr > THR).astype(int), (yte > THR).astype(int)
    cls = {"Naive (congested now)": {**cls_m(yte_c, (te["lag_1"].values > THR).astype(int), te["lag_1"].values),
                                     "threshold": None, "fit_s": 0.0}}
    for name, make in CLASSIFIERS.items():
        t0 = time.time()
        m, th = T._tune_threshold(make, Xtr, ytr_c)       # val tail of train -> threshold, refit on full train
        fit_s = time.time() - t0
        pp = m.predict_proba(Xte)[:, 1]
        cls[name] = {**cls_m(yte_c, (pp >= th).astype(int), pp), "threshold": round(th, 3),
                     "fit_s": round(fit_s, 1)}
        if name == "XGBoost":
            preds["_xgb_cls_pred"] = (pp >= th).astype(int)
        print(f"  cls {name:<14s} {cls[name]}")
    return reg, cls, preds


def importance(model, X_te):
    b = model.get_booster()
    gain = pd.Series(b.get_score(importance_type="gain")).reindex(F).fillna(0)
    weight = pd.Series(b.get_score(importance_type="weight")).reindex(F).fillna(0)
    Xs = X_te.sample(min(3000, len(X_te)), random_state=SEED)
    sv = np.abs(shap.TreeExplainer(model).shap_values(Xs)).mean(0)
    df = pd.DataFrame({"gain": gain / gain.sum(), "weight": weight / weight.sum(),
                       "shap": pd.Series(sv, index=F) / sv.sum()})
    for c in ["gain", "weight", "shap"]:
        df[c + "_rank"] = df[c].rank(ascending=False).astype(int)
    df = df.sort_values("shap", ascending=False)
    top = {c: df.sort_values(c, ascending=False).index[:5].tolist() for c in ["gain", "weight", "shap"]}
    spear = df[["gain", "weight", "shap"]].corr(method="spearman").round(3).to_dict()
    return df.round(4), top, spear


def time_cv(df, n_splits=5):
    """Expanding-window CV over snapshots: fold k trains on all snapshots before its test block."""
    ts = np.sort(df["timestamp"].unique())
    rows = []
    for k, (tr_i, te_i) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(ts)):
        tr = df[df["timestamp"].isin(ts[tr_i])]
        te = df[df["timestamp"].isin(ts[te_i])]
        y = te[TGT].values
        r = {"fold": k + 1, "train_rows": len(tr), "test_rows": len(te),
             "test_from": str(pd.Timestamp(ts[te_i[0]]))[:16], "test_to": str(pd.Timestamp(ts[te_i[-1]]))[:16]}
        for name, p in [("naive", te["lag_1"].values), ("profile", te["slot_hist_mean"].values)]:
            m = reg_m(y, p); r[f"{name}_MAE"], r[f"{name}_R2"] = m["MAE"], m["R2"]
        for name in ["XGBoost", "LightGBM"]:
            m = reg_m(y, REGRESSORS[name]().fit(tr[F], tr[TGT]).predict(te[F]))
            r[f"{name}_MAE"], r[f"{name}_R2"] = m["MAE"], m["R2"]
        rows.append(r)
        print(f"  fold {k + 1}: {r}")
    cv = pd.DataFrame(rows)
    summary = {c: {"mean": round(float(cv[c].mean()), 4), "std": round(float(cv[c].std()), 4)}
               for c in cv.columns if c.endswith(("_MAE", "_R2"))}
    return cv, summary


def bootstrap(te, p_model, p_base, cls_model, cls_base):
    """Block bootstrap over test snapshots. Returns 95% CIs and one-sided p-values for 'model better'."""
    y = te[TGT].values
    yc = (y > THR).astype(int)
    g = pd.DataFrame({
        "snap": te["timestamp"].values, "n": 1, "y": y, "y2": y ** 2,
        "ae_m": np.abs(y - p_model), "ae_b": np.abs(y - p_base),
        "se_m": (y - p_model) ** 2, "se_b": (y - p_base) ** 2,
        "tp_m": cls_model & yc, "fp_m": cls_model & (1 - yc), "fn_m": (1 - cls_model) & yc,
        "tp_b": cls_base & yc, "fp_b": cls_base & (1 - yc), "fn_b": (1 - cls_base) & yc,
    }).groupby("snap").sum()
    A = g.values.astype(float)
    col = {c: i for i, c in enumerate(g.columns)}
    rng = np.random.default_rng(SEED)
    S = len(g)

    def stats(s):
        n, sy, sy2 = s[col["n"]], s[col["y"]], s[col["y2"]]
        sst = sy2 - sy ** 2 / n
        f1 = lambda tp, fp, fn: 2 * tp / max(2 * tp + fp + fn, 1)  # noqa: E731
        return {"MAE_model": s[col["ae_m"]] / n, "MAE_naive": s[col["ae_b"]] / n,
                "R2_model": 1 - s[col["se_m"]] / sst, "R2_naive": 1 - s[col["se_b"]] / sst,
                "F1_model": f1(s[col["tp_m"]], s[col["fp_m"]], s[col["fn_m"]]),
                "F1_naive": f1(s[col["tp_b"]], s[col["fp_b"]], s[col["fn_b"]])}

    point = stats(A.sum(0))
    boot = pd.DataFrame([stats(A[rng.integers(0, S, S)].sum(0)) for _ in range(N_BOOT)])
    boot["dMAE (naive - model)"] = boot["MAE_naive"] - boot["MAE_model"]
    boot["dR2 (model - naive)"] = boot["R2_model"] - boot["R2_naive"]
    boot["dF1 (model - naive)"] = boot["F1_model"] - boot["F1_naive"]
    point["dMAE (naive - model)"] = point["MAE_naive"] - point["MAE_model"]
    point["dR2 (model - naive)"] = point["R2_model"] - point["R2_naive"]
    point["dF1 (model - naive)"] = point["F1_model"] - point["F1_naive"]
    res = {}
    for c in boot.columns:
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        res[c] = {"point": round(float(point[c]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
        if c.startswith("d"):
            res[c]["p_one_sided"] = round(float((boot[c] <= 0).mean()), 4)
    # Wilcoxon signed-rank on per-snapshot MAE (paired by snapshot)
    snap_mae_m = g["ae_m"] / g["n"]
    snap_mae_b = g["ae_b"] / g["n"]
    w = wilcoxon(snap_mae_b, snap_mae_m, alternative="greater")
    res["wilcoxon_snapshot_MAE"] = {"snapshots": int(S), "model_better_share": round(float((snap_mae_m < snap_mae_b).mean()), 3),
                                    "statistic": float(w.statistic), "p_value": float(w.pvalue)}
    return res


def to_md(r):
    L = ["# Model comparison (V1 data, out-of-time 80/20 split from train.py)", "",
         f"Data: {r['data']}", "", "## Regression (test)", "",
         "| Model | R2 | MAE | RMSE | fit, s |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['R2']} | {v['MAE']} | {v['RMSE']} | {v['fit_s']} |" for k, v in r["regression"].items()]
    L += ["", "## Classification (target > 2.0; threshold tuned on train tail)", "",
          "| Model | F1 | precision | recall | ROC-AUC | PR-AUC | threshold | fit, s |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['F1']} | {v['precision']} | {v['recall']} | {v.get('ROC_AUC')} | {v.get('PR_AUC')} | "
          f"{v['threshold']} | {v['fit_s']} |" for k, v in r["classification"].items()]
    L += ["", "## XGBoost importance: gain vs weight vs SHAP (share, rank)", "",
          "| feature | gain | weight | SHAP |", "|---|---|---|---|"]
    for f, v in list(r["importance"]["table"].items())[:12]:
        L.append(f"| {f} | {v['gain']:.3f} (#{v['gain_rank']}) | {v['weight']:.3f} (#{v['weight_rank']}) | "
                 f"{v['shap']:.3f} (#{v['shap_rank']}) |")
    L += ["", f"Top-5: {r['importance']['top5']}", f"Spearman: {r['importance']['spearman']}", "",
          "## Time-series CV (expanding window, 5 folds over snapshots)", "",
          "| fold | test period | naive MAE | profile MAE | XGB MAE | LGBM MAE | naive R2 | XGB R2 | LGBM R2 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f in r["time_cv"]["folds"]:
        L.append(f"| {f['fold']} | {f['test_from']} → {f['test_to']} | {f['naive_MAE']} | {f['profile_MAE']} | "
                 f"{f['XGBoost_MAE']} | {f['LightGBM_MAE']} | {f['naive_R2']} | {f['XGBoost_R2']} | {f['LightGBM_R2']} |")
    L += ["", f"mean ± std: {r['time_cv']['summary']}", "",
          f"## Block bootstrap over test snapshots ({N_BOOT} reps), XGBoost vs naive", "",
          "| metric | point | 95% CI | p (one-sided) |", "|---|---|---|---|"]
    for k, v in r["bootstrap"].items():
        if "ci95" in v:
            L.append(f"| {k} | {v['point']} | {v['ci95']} | {v.get('p_one_sided', '')} |")
    L += ["", f"Wilcoxon (per-snapshot MAE): {r['bootstrap']['wilcoxon_snapshot_MAE']}", ""]
    return "\n".join(L)


def main():
    t0 = time.time()
    df, tr, te, segs = T.load_and_split(T.DATA_PATH)
    data = {"rows": len(df), "train_rows": len(tr), "test_rows": len(te), "segments": segs,
            "train": f"{tr.timestamp.min():%Y-%m-%d} → {tr.timestamp.max():%Y-%m-%d}",
            "test": f"{te.timestamp.min():%Y-%m-%d} → {te.timestamp.max():%Y-%m-%d}",
            "test_snapshots": int(te.timestamp.nunique()), "features": len(F)}
    print("\n[1] hold-out"); reg, cls, preds = holdout(tr, te)
    print("\n[2] importance"); imp, top, spear = importance(preds["_xgb_model"], te[F])
    print(imp.head(10)); print(top)
    print("\n[3] time-series CV"); cv, cv_sum = time_cv(df)
    print("\n[4] bootstrap")
    boot = bootstrap(te, preds["XGBoost"], preds["naive"], preds["_xgb_cls_pred"],
                     (te["lag_1"].values > THR).astype(int))
    for k, v in boot.items():
        print(f"  {k}: {v}")
    r = {"data": data, "regression": reg, "classification": cls,
         "importance": {"table": imp.to_dict(orient="index"), "top5": top, "spearman": spear},
         "time_cv": {"folds": cv.to_dict(orient="records"), "summary": cv_sum},
         "bootstrap": boot, "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_comparison.json").write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str))
    (OUT / "model_comparison.md").write_text(to_md(r))
    print(f"\nsaved {OUT}/model_comparison.{{json,md}}  ({r['runtime_s']} s)")


if __name__ == "__main__":
    main()
