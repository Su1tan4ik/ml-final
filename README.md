---
title: Almaty Traffic Prediction
emoji: 🚦
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Almaty Traffic: road-level congestion forecasting and routing

Students: Demessinov Rakhymzhan (23B031273), Kuantayev Sultan (23B031521)

A system that collects live traffic for **every street segment of Almaty** every 30 minutes,
forecasts congestion **30 min … 2 h**, **3–10 h (today, from the current state)** and **3 weeks** ahead, plans **A → B routes around
current and forecast jams and announced road closures**, and checks its own forecasts against
what actually happened. It runs 24/7 on a server: collector, PostgreSQL/PostGIS/pgRouting,
model retraining and the web dashboard.

## Results

All numbers are from the running system: the model trained on 2026-12-06 02:58 UTC on all data
collected so far (17.11 – 06.12, 902 half-hour snapshots, 103 807 segment × direction units, of
which 58 764 are "active", not free 99% of the time). The test set is the **last part of the period**
(02.12 13:00 – 06.12 07:30 Almaty, 9.34 million forecasts per horizon, including the first snowy
days). The model never saw it. Scores are congestion points: 1.5 = free … 9.5 = standstill.
Every training run is logged to MLflow (section 11).

### 1. Short-term forecast, test set

| Horizon | MAE model | MAE naive "as now" | MAE "typical for this time" | Gain vs naive (95% CI) | R² model / naive | RMSE model / naive |
|---|---|---|---|---|---|---|
| 30 min | **0.324** | 0.367 | 0.397 | −11.8% (10.9 … 12.6%) | 0.540 / 0.352 | 0.786 / 0.933 |
| 1 h | **0.348** | 0.430 | 0.398 | −19.2% (18.0 … 20.4%) | 0.513 / 0.229 | 0.809 / 1.017 |
| 1.5 h | **0.358** | 0.461 | 0.398 | −22.2% (20.7 … 24.0%) | 0.500 / 0.153 | 0.819 / 1.066 |
| 2 h | **0.375** | 0.486 | 0.398 | −23.0% (20.9 … 25.2%) | 0.477 / 0.088 | 0.838 / 1.106 |

- The model beats both baselines on every horizon. It is shown on the map only where it beats the
  naive forecast; it does on all four.
- **95% CI:** block bootstrap with 1 000 resamples over the 182 forecast moments of the test period.
  Moments are resampled, not rows, because all segments at one moment share the weather and the rush
  hour. The model lost to naive in none of the resamples.
- Errors are higher than in the previous training (0.292 at 30 min) for the naive forecast too
  (0.344 → 0.367). This test period is harder: it holds the first snowy days and has more jams
  (2.96% of cases against 2.6%).

### 2. Jam classifier: will the segment be congested (score ≥ 5.5, 2.96% of cases)?

| Horizon | F1 | Precision | Recall | ROC-AUC | F1 naive |
|---|---|---|---|---|---|
| 30 min | **0.553** | 0.617 | 0.501 | 0.967 | 0.505 |
| 1 h | **0.537** | 0.576 | 0.503 | 0.961 | 0.446 |
| 1.5 h | **0.526** | 0.579 | 0.482 | 0.958 | 0.399 |
| 2 h | **0.529** | 0.526 | 0.532 | 0.956 | 0.364 |

The probability threshold is tuned for F1 on the validation tail (0.275–0.325), never on the test set.

### 3. Jams on the map (orange ≥ 5.5, red ≥ 6.5)

A median model is cautious with rare, sharp jams. On its own it drew 0.8% of segments as jammed
against 3.0% in reality. Three serving steps fix that. Each one is chosen on validation and kept only
if the test confirms it: a higher F1, MAE at most +2–3%, and still below naive.
1. **Red lift.** Where the classifier is very sure (p ≥ 0.7 in rush hours, ≥ 0.5 otherwise), the
   score is lifted to red. Rush hours are weekday hours with ≥ 1.5× the usual share of red, found
   from the data: 8–9 and 16–19 Almaty. The validation tail is stretched back to hold two weekdays'
   rush hours.
2. **Orange lift.** Where p reaches the classifier's own F1 threshold, the score is lifted to at
   least orange (5.5). This puts the classifier's jam signal on the map.
3. **Keep red.** A segment that is red now stays red if p ≥ a tuned value. The test confirmed it
   only for 1.5 h (p ≥ 0.4).

| Horizon | Jam F1: model alone → map | Jam F1 naive | Jams: alone → map (reality 2.96%) | Red F1: alone → map | Red F1 naive | Red: alone → map (reality 1.89%) | MAE cost |
|---|---|---|---|---|---|---|---|
| 30 min | 0.308 → **0.553** | 0.505 | 0.77% → 2.41% | 0.176 → 0.312 | **0.391** | 0.28% → 0.95% | +0.3% |
| 1 h | 0.325 → **0.537** | 0.446 | 0.84% → 2.59% | 0.196 → 0.295 | **0.349** | 0.32% → 0.87% | +0.7% |
| 1.5 h | 0.325 → **0.526** | 0.399 | 0.85% → 2.47% | 0.204 → **0.364** | 0.314 | 0.34% → 1.29% | +0.8% |
| 2 h | 0.305 → **0.529** | 0.364 | 0.79% → 3.00% | 0.181 → **0.316** | 0.285 | 0.30% → 1.03% | +1.3% |

- **Jams (≥ 5.5): the map beats naive on every horizon.** The 95% CI of the map's jam F1 at 30 min
  is 0.536 … 0.568 against 0.490 … 0.519 for naive, so the intervals do not overlap.
- **Colour matches Yandex:** 85.7 / 84.9 / 84.8 / 83.9% on the map against 83.9 / 81.2 / 80.1 /
  79.2% for naive.
- **Red (≥ 6.5)** beats naive from 1.5 h on. At 30 min and 1 h "as now" is still better: a segment
  red now is usually still red half an hour later.
- **Rush hours:** red goes from 0.8–1.1% to 2.2–2.5%, against 4.5% in reality.

### 4. Live check: daily monitoring

Every stored forecast is compared with the snapshot taken at its target time.
- **Storage:** one row per day and horizon in `live_quality` (`monitoring.py`, runs nightly, about
  2.4 M checks per horizon and day). The naive forecast is the snapshot at the moment the forecast
  was made.
- **Display:** a chart in the "Check" tab.
- **Alert:** Telegram, if the model loses to naive on MAE or the 90% interval covers < 80%.
- **Period:** the days below are before the orange lift went live (06.12).

| Day | MAE 30 min, model / naive | MAE 2 h, model / naive | Jam F1 30 min: map / classifier / naive | 90% interval coverage, 30 min / 2 h |
|---|---|---|---|---|
| Wed 02.12 | **0.319** / 0.371 | **0.353** / 0.509 | 0.443 / **0.568** / 0.512 | — |
| Thu 03.12 | **0.329** / 0.374 | **0.378** / 0.507 | 0.456 / **0.565** / 0.503 | 94.5% / 93.2% |
| Fri 04.12 (snow) | **0.356** / 0.398 | **0.419** / 0.545 | 0.453 / **0.578** / 0.518 | 94.1% / 93.0% |
| Sat 05.12 | **0.286** / 0.314 | **0.349** / 0.404 | 0.358 / **0.508** / 0.473 | 94.9% / 93.7% |

- **MAE:** the model beats naive every day since the current model went live on 02.12, by 9–14% at
  30 min and 14–31% at 2 h.
- **Jams:** the monitoring showed the gap behind section 3. The classifier caught jams better than
  both naive and the map, but its signal did not reach the map. The orange lift fixes that.

### 5. Previous model against the current one (same rows, test period ending 01.12)

| Horizon | Current (change vs "as now", absolute error) | Previous (score, squared error) | Naive |
|---|---|---|---|
| 30 min | **0.262** | 0.334 | 0.307 |
| 1 h | **0.276** | 0.355 | 0.358 |
| 2 h | **0.284** | 0.367 | 0.399 |

The previous model lost to the naive forecast at 30 min and drew almost no red. That is why the map
used to show "as now".

### 5a. Forecast for today, 3–10 h ahead (`models_v2/day`)

Beyond 2 h the map used to show the 3-week forecast: a typical week, the same for every Sunday at
18:00. Separate models now forecast **3, 4, … 10 h ahead from the current state of the roads**. At
noon they forecast this evening: 18:00 is today's 18:00, not the average one.

- **Models:** one XGBoost per hourly horizon.
- **Runs:** every 30 min, alternating :00 and :30 origins, so together they reach every half-hour
  target. The map takes the latest forecast for that exact half-hour.
- **Training:** nightly after the short-term models, on 2 M rows.
- **Storage:** the rows are kept for 48 h.

**What the model learns matters here.** A/B at 6 h ahead, the same rows:

| Target | MAE |
|---|---|
| change vs "as now" (the short-term setup) | 0.420 |
| the score itself | 0.423 |
| **change vs "typical for this time"** (`--target residual_profile`) | **0.387** |
| "typical for this time" alone | 0.385 |

Six hours ahead "as now" is a poor anchor: the model has to relearn the whole daily curve. Anchored
on the typical value, it only learns how today's deviation carries over.

**Against what the map would otherwise show.** Training loads the stored 3-week forecast as the map
showed it, and compares both on the same 5.5 M test half-hours (03.12–06.12).

| Ahead | MAE model alone | MAE map (with jam lifts) | MAE 3-week forecast | Jam F1: map / 3-week | On the map |
|---|---|---|---|---|---|
| 3 h | 0.366 | 0.402 | 0.387 | 0.50 / 0.34 | no (+3.7%) |
| 4 h | 0.364 | 0.393 | 0.387 | 0.49 / 0.34 | yes |
| 5 h | 0.384 | 0.404 | 0.387 | 0.49 / 0.34 | no (+4.2%) |
| 6 h | 0.375 | 0.390 | 0.387 | 0.47 / 0.34 | yes |
| 7 h | 0.372 | 0.394 | 0.387 | 0.48 / 0.34 | yes |
| 8 h | 0.361 | 0.387 | 0.387 | 0.47 / 0.34 | yes |
| 9 h | 0.358 | 0.385 | 0.387 | 0.47 / 0.34 | yes |
| 10 h | 0.369 | 0.397 | 0.387 | 0.48 / 0.34 | yes |

- **Model alone:** 1–7% more accurate than the 3-week forecast on most horizons (column measured on
  the whole test period).
- **Jams:** the map finds them much better. The 3-week forecast draws 1.0% of segments jammed
  against 2.8% in reality; the map draws 2.0–2.9%.
- **The rule:** a horizon goes on the map when the map costs at most +3% MAE against the 3-week
  forecast and its jam F1 is higher by ≥ 0.02. This is the trade the short-term jam lifts are
  allowed (section 3).
  - It was extended to these horizons after seeing the results above.
  - A strict "lower MAE" rule would serve 2–3 of the 8 horizons.
- **Not on the map:** horizons that fail the rule write nothing, and the map keeps the 3-week
  forecast there.
- **Live check:** monitoring compares these forecasts with the 3-week forecast every night, and a
  Telegram alert fires when they lose.

### 5b. Accuracy round (09–10.12): new features and a red classifier

**Why.** On the live map the model found about 6 jams of 10, but only **1 red jam of 4**. Red
was drawn from the classifier "will there be a jam at all (≥ 5.5)", a wider target than red (≥ 6.5).

**How it was tested.** `exp_accuracy.py` uses the same out-of-time split as training. Test: 05.12
11:00 – 09.12 23:00 Almaty, two weekend days and 2.5 weekdays, 11.4 M forecasts per horizon. Every
variant is trained on the same rows: 3 M fit + 0.5 M validation for 30 min and 2 h, 1.5 M + 0.26 M for 6 h.
Map = regressor + "at least orange" where the jam classifier is sure + "red" where a classifier is
sure. Thresholds are tuned on validation.

Candidate features. All of them are known at the forecast moment, and "typical" values come from
previous days only.

| Group | Features | What it tells the model |
|---|---|---|
| anom | typical value now, now − typical, its mean over 3 h, neighbours' deviation, typical change to the target | how unusual the road is right now |
| city | mean deviation of the whole city now and 1 h ago, of the ~2 km area | a bad day for the city / district |
| jamfreq | share of orange+ / red at this half-hour on previous days, spread of the score | how often this place jams at this time |
| trend | change over 1.5 h, mean / max over 6 h | the longer trend |
| dow | the same weekday 1–3 weeks ago | weekly rhythm |

| Variant | MAE 30 min | MAE 2 h | MAE 6 h | Jam AP 30 min / 2 h | Red F1 on the map 30 min / 2 h |
|---|---|---|---|---|---|
| "as now" (naive) | 0.341 | 0.446 | 0.561 | — | 0.379 / 0.274 |
| current features, red from the jam classifier | 0.2915 | 0.3252 | 0.3539 | 0.582 / 0.525 | 0.446 / 0.422 |
| current features + **red classifier** | 0.2915 | 0.3252 | 0.3539 | 0.582 / 0.525 | 0.482 / 0.451 |
| + anom | 0.2892 | 0.3225 | 0.3538 | 0.588 / 0.530 | 0.488 / 0.454 |
| + city | 0.2913 | 0.3265 | 0.3574 | 0.584 / 0.524 | 0.483 / 0.452 |
| + jamfreq | 0.2904 | 0.3223 | **0.3410** | 0.587 / 0.533 | 0.486 / 0.457 |
| + trend | 0.2913 | 0.3254 | — | 0.583 / 0.525 | 0.485 / 0.453 |
| + dow | 0.2913 | 0.3271 | — | 0.585 / 0.529 | 0.484 / 0.453 |
| + all five | 0.2890 | 0.3206 | 0.3541 | 0.595 / 0.536 | 0.492 / 0.462 |
| **+ all but dow** (served, 30 min – 2 h) | **0.2895** | **0.3193** | — | 0.593 / 0.535 | **0.490 / 0.459** |
| same, 12 M training rows | 0.2881 | 0.3192 | — | 0.597 / 0.537 | 0.494 / 0.460 |
| same, 12 M rows, depth 10 | 0.2872 | 0.3170 | — | 0.596 / 0.539 | 0.494 / 0.463 |

- **The red classifier is the largest single gain.** Red F1 on the map rises 0.446 → 0.482 at
  30 min and 0.422 → 0.451 at 2 h with no other change. Training now fits it next to the jam
  classifier (`xgb_red_h*.json`). The red steps ("raise to red", "red now stays red") take whichever
  classifier finds red better on validation.
- **Features, 30 min – 2 h:** the groups add up. All but dow give −0.7% MAE at 30 min and −1.8% at
  2 h. Jam average precision rises +0.012 / +0.011.
- **dow is left out.** It gives no gain at 30 min and is worse at 2 h. Every live forecast would also
  need 3 weeks of history instead of 8 days.
- **"Today" models (3–10 h) take only jamfreq.** At 6 h it cuts MAE by 3.6% (0.3539 → 0.3410).
  With all groups the model stops after 28 trees and is no better: hours ahead, "how unusual it is
  right now" mostly adds noise.
- **More rows / deeper trees are not taken.** 12 M rows and depth 10 give another 0.3–0.7% MAE, but
  nightly training takes 3–6× longer. Training stays at 4 M rows, depth 8.

**"Today" models judged per day type.** One Sunday in the test days used to switch the model off for
the whole week (live: lost on Sunday 06.12, won by 8–17% on Monday 07.12). Training now compares
map and 3-week forecast separately for weekdays and for weekends / holidays. `predict_v2` serves a
horizon only for the day type of the target where it passed the rule. With the features before this
round, on the 05–09.12 test, it still did not pass at 4 h and 8 h on either day type, for
example at 4 h on weekdays: MAE 0.403 vs 0.390, jam F1 0.529 vs 0.519.

**After the deploy (training 10.12 22:00 UTC, test 06.12 – 10.12, 9.5 M rows against the 3-week forecast).**
- **30 min – 2 h:** all four horizons take the red lift from the red classifier. MAE of the model:
  0.290 / 0.306 / 0.311 / 0.316 against 0.345 / 0.404 / 0.432 / 0.455 for "as now".
- **Today models:** with jamfreq the model alone is 0.319–0.340 against the 3-week forecast's
  0.381.
  - On the map, **3 h ahead now passes on both day types.** Weekdays: MAE 0.387 vs 0.393, jam F1 0.542
    vs 0.520. Weekends: 0.322 vs 0.321, jam F1 0.410 vs 0.384.
  - From 4 h on, the map has a similar or lower MAE on weekdays but finds fewer jams (jam F1
    0.44–0.45 against 0.52). The rule keeps the 3-week forecast there.
- **Live, first morning (11.12 00:00–09:30 Almaty, ~0.9 M forecasts per horizon)** against the same window
  on 08–10.12 with the previous models:

| | Previous models, 08–10.12 | New, 11.12 |
|---|---|---|
| Red F1, 30 min – 2 h | 0.415–0.460 | **0.496–0.511** |
| Red found (recall) | 36–41% | **45–47%** |
| Red drawn that was red (precision) | 48–53% | **55–57%** |
| MAE | 0.177–0.202 | 0.179–0.192 |
| Jam F1 | 0.58–0.61 | 0.58–0.60 |

One morning is not a verdict. The nightly monitoring (section 4) adds the full days.

### 6. 3-week forecast ("typical week")

A nightly check runs on a 10% sample of segments, comparing hourly forecasts with reality.

| Days ahead | MAE 3-week forecast | MAE "same as a week ago" | Jam F1, forecast / week ago |
|---|---|---|---|
| 1–3 | **0.200–0.205** | 0.221 | 0.45–0.47 / 0.48 |
| 4–6 | **0.197–0.200** | 0.211–0.221 | 0.46 / 0.47–0.48 |
| 7–9 | 0.214–0.227 | **0.199–0.207** | 0.38–0.41 / 0.45–0.47 |

Up to 6 days ahead it is 7–10% more accurate than "a week ago". From day 7 it is not, but only 3–5
days of checks exist for those leads. "A week ago" is better at catching single jams.

**Jams on future days.** A mean over past weeks smooths jams away: a segment red on 2 of 4 Tuesdays
becomes orange. The 3-week forecast drew 0.3–0.8% of segments red in rush hours, against 2–3% in
reality.
- For every segment we now also compute **how often** it was red (and jammed, ≥ 5.5) at that weekday
  and hour. Recent weeks weigh more, and rare observations are shrunk towards the segment's usual
  level.
- The segment is shown **red** when it was red on ≥ 50% of similar days.
- It is shown **at least orange** when it was jammed on ≥ 40% of similar days.
- Backtest of the red threshold over 8 forecast days (7 M unit-hours, `long_red_backtest.py`):

| Threshold on "was red in … of similar days" | Red in weekday peaks (reality 1.30%) | Red F1 in peaks | MAE cost |
|---|---|---|---|
| none (mean only) | 0.58% | 0.37 | — |
| ≥ 40% | 2.06% | 0.44 | +1.9% |
| **≥ 50%** | **1.37%** | **0.45** | **+0.6%** |
| ≥ 60% | 0.97% | 0.42 | +0.2% |

- **Jam threshold 40%** (same backtest, red fixed at 50%): jams forecast 0.74% → 1.40% (reality
  1.37%), jam F1 0.43 → 0.50 (weekday peaks 0.48 → 0.56), MAE +0.7%.
- **Example:** for Monday 07.12 at 18:00 the forecast now shows 4.3% of segments jammed instead of
  2.5%. The Monday before had 3.1% at 18:00, the snowy Friday 7.0%.

**Correction for the next 48 hours** (`long_ml.py`). A model learns how recent deviations from the
profile carry over. Example: the street was worse than usual yesterday (works, a new signal), so it
will probably stay worse tomorrow.
- It is retrained nightly and checked on the last two forecast days.
- It is used only if it beats the profile by ≥ 2%.
- Only 1–2 days ahead could be validated so far, so only the first 48 hours are corrected.
- The nightly training sample was halved to 1.5 M rows: the gain is a few percent, so the doubled
  time was not worth it.

| Ahead | Typical week | **With correction** | Same as a week ago |
|---|---|---|---|
| 1 day | 0.213 | **0.190** (−10.5%) | 0.251 |
| 2 days | 0.223 | **0.208** (−6.5%) | 0.256 |

Nightly live checks on the last two forecast days (`models_v2/long_ml_report.json`):
- 04.12, 0.46 M unit-hours: MAE 0.240 → **0.230 (−4.4%)**;
- 06.12, 0.30 M unit-hours: MAE 0.164 → **0.151 (−8.1%)**.

### 7. 90% prediction intervals

The forecast comes with an interval: "with 90% probability between 4.1 and 6.8".
- **Method:** a quantile XGBoost predicts the 5% and 95% of the change.
- **Calibration:** a split-conformal offset is calibrated on the validation tail **separately per
  group** (Mondrian conformal). Groups are the current level (free / medium / jammed) × rush hour or
  not, with ≥ 500 validation rows per group. One offset for all gave only 59–65% coverage on segments
  that were jammed at forecast time.
- **Use:** the map popup shows the interval; a route gets a time range from the same intervals.

| Horizon | Coverage on the test set (target 90%) | Mean width | Rush hours | Segments jammed at forecast time | Score changed by ≥ 0.5 |
|---|---|---|---|---|---|
| 30 min | 94.2% | 1.49 | 92.2% | 84.2% | 74% |
| 1 h | 93.4% | 1.62 | 91.4% | 83.5% | 77% |
| 1.5 h | 91.9% | 1.64 | 90.8% | 85.8% | 78% |
| 2 h | 92.1% | 1.75 | 90.7% | 87.1% | 79% |

Live coverage was 93–95% every day (section 4). The intervals are least reliable exactly where traffic
changes sharply, as expected.

### 8. Graph neural network (experiment, `gnn_v2.py`)

A spatio-temporal GNN on the road graph, trained on a shared A100 with a 6 GB memory cap.
- **Input:** the last 3 h of every segment, the typical value, the calendar and road attributes.
- **Layers:** two graph layers over all neighbours, downstream and upstream segments.
- **Output:** the change vs "as now" for all four horizons at once.
- **Comparison:** `gnn_v2.py --with-xgb` also trains XGBoost on the same panel and split. Both are
  scored on **the same 9.17 M test forecasts**, together with their average.

| Horizon | **GNN** | XGBoost | Average of both | Naive |
|---|---|---|---|---|
| 30 min | **0.327** | 0.338 | 0.329 | 0.385 |
| 1 h | **0.347** | 0.356 | 0.348 | 0.450 |
| 1.5 h | **0.354** | 0.373 | 0.360 | 0.482 |
| 2 h | **0.361** | 0.368 | 0.361 | 0.508 |

- **GNN vs XGBoost:** the GNN is 2–5% more accurate on every horizon.
- **Ensemble:** averaging the two does not beat the GNN alone, so there is no ensemble.
- **On the map:** still XGBoost. Serving the GNN needs PyTorch in production and nightly training on
  the shared GPU.

### 9. Ideas that did not help (A/B on the same split)

| Change | MAE 30 min | MAE 2 h | Decision |
|---|---|---|---|
| baseline | 0.2920 | 0.3164 | — |
| + direction-aware neighbours (downstream / upstream), their change, 2-hop ring | 0.2922 | 0.3164 | dropped: no gain |
| + up to 1500 trees (was 600) | 0.2915 | 0.3163 | kept (cap only; early stopping decides) |
| without weather | 0.2913 | 0.3165 | weather kept: no effect yet (15 days, little rain or snow) |
| GNN + XGBoost average (GNN split, section 8) | 0.329 vs GNN 0.327 | 0.361 vs 0.361 | not used: no gain over the GNN |
| keep red at 30 min, 1 h, 2 h (section 3) | — | — | off: not confirmed on the test |
| same weekday 1–3 weeks ago (section 5b, its own split) | 0.2913 vs 0.2915 | 0.3271 vs 0.3252 | dropped: no gain, needs 3 weeks of history live |
| 12 M training rows, depth 10 (section 5b) | 0.2872 vs 0.2895 | 0.3170 vs 0.3193 | not taken: 3–6× longer nightly training |

### 10. Where the model is still weak

- **When a segment really is congested** (score ≥ 5.5), the regressor alone underestimates it.
  - MAE on those cases is 2.53 at 30 min against 1.96 for naive, and 2.75 against 2.58 at 2 h.
  - The serving steps of section 3 exist because of this.
- **Red is still below reality:** 0.9–1.3% on the map against 1.9%, and 2.2–2.5% in rush hours
  against 4.5%. Jams overall (orange + red) are now close: 2.4–3.0% against 3.0%.
- **Snow** is recorded since 03.12: 97 snowy half-hours on 4 days. In this training all of them fell
  in the test part, so the model learns snow from the following nightly retrains. Weather, snow and
  calendar features are not in the top features yet.
- **Road closures:** only one confident closure fell into the data so far. The closure features
  switch on automatically at ≥ 5 closures.

### 11. Tools around the model

- **Experiment log (MLflow).**
  - **Logged for each training run:** parameters, per-horizon metrics (MAE, F1, interval coverage,
    bootstrap CIs) and `report.json`.
  - **Where:** the `mlflow` container (SQLite backend), UI on the server at `127.0.0.1:5001` through
    an SSH tunnel.
  - **Tests** log to a temporary folder, not to this log.
- **"Why this forecast".**
  - **Which forecasts:** notable ones only (score ≥ 4.5, or a change ≥ 1), about 12 700 per run.
  - **How:** TreeSHAP contributions of the regressor are grouped into readable reasons: now, usual
    for this time, neighbours, time and calendar, road, weather, closures. The top two are stored.
  - **On the map:** the popup shows "почему: …". When a serving step of section 3 changed the score,
    the popup also says that the jam classifier is sure of a jam (and, for "keep red", that the
    segment is red now).
- **Calendar.**
  - **Sources:** public holidays of Kazakhstan are built in. Moved days off, school breaks and events
    (matches, concerts) come from `data/v2/calendar.csv`.
  - **Use:** model features `holiday`, `school_break`, `event`. In the 3-week profile a holiday counts
    as a Sunday.
- **Daily monitoring and alert:** section 4.

### What made the difference (worth knowing for the defence)

1. **Loss function = evaluation metric.** The first model was trained on squared error but judged
   on MAE. It had a higher R² than "as now" (0.57 against 0.34) and still a *worse* MAE, so it was
   never shown on the map. Road colours often stay the same between snapshots. A squared-error model
   predicts the conditional **mean** and smears small changes over every segment. We switched to
   **absolute error** (the **median**) and to predicting the **change relative to "as now"**. Where
   nothing happens the model now keeps the current value, and it corrects only where it can.
   Squared error alone, even with the residual target, gives 0.335 (no gain). The objective is what
   mattered. We reproduced the effect on a synthetic city before deploying (`test_v2.py`).
2. **Honest evaluation.**
   - Out-of-time split by target time.
   - "Active" segments selected on the train period only.
   - Classifier threshold tuned on a validation tail, never on the test set.
   - Missing values stay NaN; no leaky fills.
   - A test that rewrites all data after the forecast moment with random values and checks that the
     features do not change.
   - The model is put on the map only for the horizons where it beat the naive forecast on its last
     test. Otherwise the naive forecast is served (`predict_v2.choose`).
3. **Yandex tiles use EPSG:3395, not Web Mercator.** Our first version (V1) computed tile indices
   with the Web Mercator formula. Its data was therefore ~21 km north of where it was labelled
   (northern outskirts instead of the centre). We found this by overlaying tiles on OpenStreetMap.
   V2 does all tile maths in EPSG:3395 and matches OSM roads 1:1.
4. **Check what the map shows, not only the model.** The jam classifier had F1 0.55, but the map's
   jam F1 was 0.31 and below naive: the classifier was computed and almost never drawn. Daily
   monitoring of the *served* score made this visible. Lifting confident segments to orange took the
   map to 0.55 for +0.3% MAE (section 3).

## How it works

```
every 30 min (collector)                                      daily / on demand
┌──────────────────────────────────────────────────────┐     ┌───────────────────────────────┐
│ 2 226 Yandex traffic tiles, z16 (1.7 m/pixel)         │     │ train_v2: XGBoost per horizon │
│  → pixel colour classes (vectorised numpy)            │     │  (change vs "as now", MAE)    │
│  → each pixel → nearest OSM road edge + direction     │     │  + jam classifier             │
│    (precomputed lookup, 25.5 M pixels)                │     │  + serving guard vs naive     │
│  → score per (edge, direction) → PostgreSQL           │     │ recommend_v2: TreeSHAP        │
│ weather (OpenWeatherMap)                              │     │ forecast_long: 3-week profile │
│ predict_v2 → forecast +30/+60/+90/+120 min            │     │ closures: Telegram channel    │
└──────────────────────────────────────────────────────┘     └───────────────────────────────┘
                     │                                                    │
                     ▼                                                    ▼
      PostgreSQL 17 + PostGIS + pgRouting (road graph: 80 592 edges, 5 873 km)
                     │
                     ▼
      FastAPI + MapLibre GL dashboard: map, forecasts, routing, forecast-vs-fact, closures
```

### Data

- **Traffic:** collected since 2026-11-17, every 30 minutes without gaps. Each snapshot is
  ~85 000 (segment, direction) rows, ~103 000 units in total, ~140 s per snapshot.
  - Two directions of a road are drawn separately from z16 on. We read the side of the axis,
    because Yandex draws traffic to the right of the direction of travel.
  - Snapshots with < 80% of tiles fetched are excluded from training.
- **Road graph:** OpenStreetMap, cut at intersections and into pieces ≤ 150 m.
- **Weather:** Open-Meteo hourly data, backfilled from 17.11 and fetched live with the same method,
  so training and forecasting see one definition of weather (OpenWeatherMap differed by 2.4 °C on the
  same hour and is only the fallback).
- **Road closures:** the city mobility office's public Telegram channel.
  - A rule-based parser extracts the street, the "from … to …" section (cut on the road graph with
    pgRouting), dates, daily time windows and the type (full / partial).
  - Each closure gets a confidence, and a person can confirm or reject it in the dashboard.

### Model features (per segment × direction)

| Group | Features |
|---|---|
| Recent history | current score, lags 30–90 min, change, mean / std / max over 3 h |
| Same time before | a day ago, a week ago, causal mean for this half-hour and day type |
| Neighbours | mean / max of adjacent segments (sharing a node) now and 30 min ago |
| How unusual now (09.12) | now − typical for this half-hour, over 3 h, at the neighbours, in the ~2 km area and the whole city; typical change to the target time; 1.5 h change, 6 h mean / max (short-term models only) |
| How often it jams here (09.12) | share of orange+ / red at the target half-hour on previous days, spread of the score (both model sets) |
| Calendar | time of day (sin / cos), weekday, weekend, horizon; public holiday, school break, event (calendar CSV) |
| Road | class, direction, one-way, lanes, length, location |
| Weather | temperature, precipitation, snowfall (last hour, 6 h, 24 h) |
| Closures | the segment / its neighbours are under an announced closure at the target time |

- **Closure features: causal and gated.** Only posts published before the forecast moment count.
  The model starts using these features once the train period holds ≥ 5 closures. So far the
  channel had only one high-confidence closure in the period, too little to learn from.
- **On the map,** a segment under an announced full closure is drawn **grey** in every forecast
  view, and routing avoids it.

### Recommendations

For the 40 most congested streets, TreeSHAP contributions of the model are grouped. The structural
part decides the type: time-of-day driven, neighbour spill-over (signal coordination), road capacity
or weather.

## Dashboard

| Tab | What it shows |
|---|---|
| Map | live traffic or forecast by segment and direction, with a 90% interval and **"почему"** (the top reasons) in the popup. Any date: past = what was, the next 2 h = the short-term model, 3–10 h = the "today" models where they passed their test, later = the 3-week forecast (red where usually red). Route A→B: shortest vs fastest with jams and closures, travel-time range, **"Когда выехать?"** (leave now or in 30–120 min). Layers: closures and **unusual jams** (purple: far above the forecast and not an everyday jam) |
| Forecast | a street's history, short-term and 3-week forecast, closures on it |
| Check | forecast vs reality: by horizon, by street and hour, **daily live quality** (MAE vs naive, jam F1, interval coverage), manual 2GIS checks |
| Closures | parsed closures with confidence; confirm / reject |
| Models | metrics, baselines, what is served on the map |
| Recommendations | hotspot streets with SHAP-based type |
| Data collection | snapshot health, timing |
| Architecture | the pipeline |

On the map, for any **past** hour you can switch between "what Yandex showed" and "our forecast
made 30 min / 1 h / 1.5 h / 2 h / weeks before". Tick "show forecast error" to colour segments by
(forecast − reality).

## Running it

```bash
docker compose up -d db                                         # PostgreSQL + PostGIS + pgRouting (local)
pip install -r requirements-v2.txt
python scripts/v2/download_osm_roads.py --out data/osm/almaty_roads.geojson   # OSM roads (Overpass)
python scripts/v2/build_graph.py && python scripts/v2/pixel_map.py
python scripts/v2/load_graph_db.py
python scripts/v2/scraper_v2.py                                 # one snapshot
python scripts/v2/train_v2.py --days 28 --compare               # needs ~7+ days of snapshots
python scripts/v2/predict_v2.py
cd scripts/v2 && uvicorn api:app --port 8002                    # dashboard: http://localhost:8002
```

- **Server:** `docker compose --profile server up -d --build` adds the `api`, `collector` and
  `mlflow` containers. `collector` runs `scrape_loop.sh`: snapshot → forecast → retraining → 3-week
  forecast → monitoring → closures. See [docs/DEPLOY_V2.md](docs/DEPLOY_V2.md).
- **Calendar:** moved days off, school breaks and events go to `data/v2/calendar.csv`
  (format in `scripts/v2/calendar_example.csv`); it is re-read at every run.
- **Tests:** `cd scripts/v2 && python test_v2.py` runs the offline checks: no leakage, live
  features = training features, serving guard, serving steps, intervals, bootstrap, reasons,
  calendar, closures, the synthetic "sticky" city. Add `--db` for
  end-to-end against a separate test database.

## Repository

```
scripts/v2/            V2 (current)
  scraper_v2.py          tiles → (edge, direction) scores → PostgreSQL; weather
  pixel_map.py           precomputed pixel → road edge / direction lookup (EPSG:3395)
  build_graph.py         OSM ways → routable graph (intersections, ≤150 m pieces, lanes)
  features_v2.py         features from a dense unit × slot matrix (+ neighbours, closures)
  train_v2.py            training, baselines, serving guard, report.json
  predict_v2.py          live forecasts every 30 min (--models models_v2/day: 3-10 h ahead)
  forecast_long.py       3-week hourly forecast (red where usually red) + nightly forecast-vs-fact evaluation
  long_ml.py             nightly correction of the next 48 h of the 3-week forecast (+ backtest)
  long_red_backtest.py   backtest of the "red share" threshold for future days
  closures.py            Telegram road-closure parser (rules; Claude via closures_llm.py when a key is set)
  weather.py             Open-Meteo weather: backfill + live, OpenWeatherMap fallback
  incidents.py           unusual jams: far above the forecast, not an everyday jam
  monitoring.py          daily live quality of the served forecast + Telegram alert
  calendar_kz.py         holidays of Kazakhstan + calendar CSV (school breaks, events)
  gnn_v2.py              experiment: graph neural network vs XGBoost on the same test rows
  exp_accuracy.py        experiment: candidate features and the red classifier on one split (section 5b)
  recommend_v2.py        SHAP-based street recommendations
  api.py, web/index.html FastAPI + MapLibre dashboard
  test_v2.py             offline / DB tests
db/                    schema, routing functions, migrations
deploy/, docker-compose.yml   (deploy/mlflow.Dockerfile: MLflow tracking server)
docs/V2_ROADMAP.md     full engineering log: decisions, experiments, metrics, incidents
experiments/           V1 model comparison (RF / XGBoost / LightGBM / CatBoost, bootstrap CIs)
train.py, app.py, scraper/   V1 (archived; git tag v1-tiles-z15)
```

## Limitations

- **Yandex tiles.** The traffic source is the Yandex Maps traffic layer, used here for a study
  project. Production use would need a licensed data source.
- **Closures.** With `ANTHROPIC_API_KEY` set, posts are read by Claude (`closures_llm.py`):
  - the output is structured JSON, and detour streets are excluded;
  - each post is sent once and the result is cached;
  - without the key, the rule parser is used, and many of its closures get low confidence. Those are
    only shown, not used for routing, until a person confirms them.
- **Weather.** Snow has been recorded only since 03.12 (4 snowy days), so its effect cannot be
  measured yet.
- **Sharp jams.** Jams overall are now close to reality (2.4–3.0% of segments against 3.0%), but
  red is still under-represented: 2.2–2.5% in rush hours against 4.5%. The lifts are tuned
  conservatively, so that a busier day does not turn the map red by mistake.

## V1 (archived)

The first version averaged traffic over whole map tiles (~0.9–1.8 km) instead of roads. Its
pipeline ran on GitHub Actions and the demo on Hugging Face Spaces.
- Results after fixing two target leaks: XGBoost R² 0.77 against 0.71 for the naive forecast;
  jam F1 0.73.
- Because of the projection error above, its map was shifted ~21 km north.
- Code is kept in `train.py`, `app.py`, `scraper/` and under the git tag `v1-tiles-z15`.
