# Model comparison (V1 data, out-of-time 80/20 split from train.py)

Data: {'rows': 231575, 'train_rows': 186359, 'test_rows': 45216, 'segments': {'active': 410, 'total': 594}, 'train': '2026-04-05 → 2026-05-07', 'test': '2026-05-07 → 2026-06-12', 'test_snapshots': 155, 'features': 25}

## Regression (test)

| Model | R2 | MAE | RMSE | fit, s |
|---|---|---|---|---|
| Naive (last value) | 0.7066 | 0.0765 | 0.1715 | 0.0 |
| Time profile (slot_hist_mean) | 0.7277 | 0.0776 | 0.1652 | 0.0 |
| Ridge | 0.7406 | 0.0834 | 0.1612 | 0.0 |
| RandomForest | 0.774 | 0.0734 | 0.1505 | 12.7 |
| XGBoost | 0.7727 | 0.0729 | 0.1509 | 0.8 |
| LightGBM | 0.7733 | 0.073 | 0.1507 | 2.0 |
| CatBoost | 0.7742 | 0.0731 | 0.1504 | 1.3 |

## Classification (target > 2.0; threshold tuned on train tail)

| Model | F1 | precision | recall | ROC-AUC | PR-AUC | threshold | fit, s |
|---|---|---|---|---|---|---|---|
| Naive (congested now) | 0.6905 | 0.728 | 0.6567 | 0.9433 | 0.749 | None | 0.0 |
| Logistic | 0.6942 | 0.6589 | 0.7335 | 0.9535 | 0.7747 | 0.3 | 0.2 |
| RandomForest | 0.7253 | 0.6923 | 0.7617 | 0.9643 | 0.8231 | 0.3 | 5.6 |
| XGBoost | 0.7305 | 0.7395 | 0.7218 | 0.9654 | 0.8217 | 0.375 | 1.2 |
| LightGBM | 0.7283 | 0.7229 | 0.7337 | 0.9655 | 0.822 | 0.35 | 3.7 |
| CatBoost | 0.7337 | 0.7722 | 0.6988 | 0.9639 | 0.8197 | 0.425 | 2.9 |

## XGBoost importance: gain vs weight vs SHAP (share, rank)

| feature | gain | weight | SHAP |
|---|---|---|---|
| lag_1 | 0.365 (#1) | 0.103 (#2) | 0.331 (#1) |
| slot_hist_mean | 0.268 (#2) | 0.112 (#1) | 0.254 (#2) |
| rolling_mean_6 | 0.136 (#3) | 0.100 (#3) | 0.151 (#3) |
| lag_2 | 0.016 (#5) | 0.076 (#5) | 0.054 (#4) |
| hour_cos | 0.013 (#10) | 0.031 (#16) | 0.031 (#5) |
| day_of_week | 0.014 (#9) | 0.039 (#11) | 0.029 (#6) |
| hour_sin | 0.014 (#8) | 0.037 (#12) | 0.021 (#7) |
| weather_humidity | 0.009 (#19) | 0.050 (#8) | 0.016 (#8) |
| weather_temp_c | 0.009 (#18) | 0.064 (#6) | 0.014 (#9) |
| lat | 0.011 (#11) | 0.052 (#7) | 0.014 (#10) |
| dist_from_center | 0.008 (#21) | 0.044 (#9) | 0.011 (#11) |
| is_rush_hour | 0.017 (#4) | 0.011 (#18) | 0.011 (#12) |

Top-5: {'gain': ['lag_1', 'slot_hist_mean', 'rolling_mean_6', 'is_rush_hour', 'lag_2'], 'weight': ['slot_hist_mean', 'lag_1', 'rolling_mean_6', 'rolling_std_6', 'lag_2'], 'shap': ['lag_1', 'slot_hist_mean', 'rolling_mean_6', 'lag_2', 'hour_cos']}
Spearman: {'gain': {'gain': 1.0, 'weight': 0.372, 'shap': 0.638}, 'weight': {'gain': 0.372, 'weight': 1.0, 'shap': 0.836}, 'shap': {'gain': 0.638, 'weight': 0.836, 'shap': 1.0}}

## Time-series CV (expanding window, 5 folds over snapshots)

| fold | test period | naive MAE | profile MAE | XGB MAE | LGBM MAE | naive R2 | XGB R2 | LGBM R2 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-04-11 11:53 → 2026-04-17 17:02 | 0.0493 | 0.0511 | 0.0523 | 0.051 | 0.5884 | 0.6081 | 0.6024 |
| 2 | 2026-04-17 17:26 → 2026-04-23 07:51 | 0.0762 | 0.0851 | 0.0888 | 0.0848 | 0.6753 | 0.6911 | 0.7003 |
| 3 | 2026-04-23 09:13 → 2026-04-29 15:12 | 0.079 | 0.0823 | 0.0792 | 0.0788 | 0.6883 | 0.751 | 0.7528 |
| 4 | 2026-04-29 17:07 → 2026-05-06 14:08 | 0.0782 | 0.0805 | 0.0753 | 0.0754 | 0.6963 | 0.7641 | 0.7641 |
| 5 | 2026-05-06 15:51 → 2026-06-12 21:02 | 0.0764 | 0.0771 | 0.0723 | 0.0726 | 0.7042 | 0.7725 | 0.7725 |

mean ± std: {'naive_MAE': {'mean': 0.0718, 'std': 0.0126}, 'naive_R2': {'mean': 0.6705, 'std': 0.0471}, 'profile_MAE': {'mean': 0.0752, 'std': 0.0138}, 'profile_R2': {'mean': 0.6705, 'std': 0.0639}, 'XGBoost_MAE': {'mean': 0.0736, 'std': 0.0134}, 'XGBoost_R2': {'mean': 0.7174, 'std': 0.0689}, 'LightGBM_MAE': {'mean': 0.0725, 'std': 0.0129}, 'LightGBM_R2': {'mean': 0.7184, 'std': 0.0707}}

## Block bootstrap over test snapshots (2000 reps), XGBoost vs naive

| metric | point | 95% CI | p (one-sided) |
|---|---|---|---|
| MAE_model | 0.0729 | [0.0702, 0.0757] |  |
| MAE_naive | 0.0765 | [0.0733, 0.0797] |  |
| R2_model | 0.7727 | [0.762, 0.7829] |  |
| R2_naive | 0.7066 | [0.6906, 0.7226] |  |
| F1_model | 0.7305 | [0.7165, 0.7428] |  |
| F1_naive | 0.6905 | [0.6748, 0.7048] |  |
| dMAE (naive - model) | 0.0036 | [0.0016, 0.0056] | 0.0005 |
| dR2 (model - naive) | 0.0662 | [0.0529, 0.0793] | 0.0 |
| dF1 (model - naive) | 0.04 | [0.0292, 0.0513] | 0.0 |

Wilcoxon (per-snapshot MAE): {'snapshots': 155, 'model_better_share': 0.619, 'statistic': 7900.0, 'p_value': 0.0004599995189536281}
