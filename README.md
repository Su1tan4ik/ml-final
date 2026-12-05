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
forecasts congestion **30 min, 1 h, 1.5 h and 2 h** and **3 weeks** ahead, plans **A → B routes around
current and forecast jams and announced road closures**, and checks its own forecasts against
what actually happened. It runs 24/7 on a server: collector, PostgreSQL/PostGIS/pgRouting,
model retraining and the web dashboard.

## Results

All numbers are from the running system: the model trained on 2026-12-02 16:24 UTC on all data
collected so far (17.11 – 02.12, 737 half-hour snapshots, 103 401 segment × direction units, of
which 59 400 are "active", not free 99% of the time). The test set is the **last 20% of the period**
(29.11 19:00 – 02.12 21:00 Almaty, 7.76 million forecasts). The model never saw it. Scores are
congestion points: 1.5 = free … 9.5 = standstill.

### 1. Short-term forecast, test set

| Horizon | MAE model | MAE naive "as now" | MAE "typical for this time" | Gain vs naive | R² model / naive | RMSE model / naive |
|---|---|---|---|---|---|---|
| 30 min | **0.292** | 0.344 | 0.381 | −15% | 0.544 / 0.326 | 0.747 / 0.908 |
| 1 h | **0.308** | 0.403 | 0.382 | −23% | 0.524 / 0.196 | 0.763 / 0.991 |
| 1.5 h | **0.314** | 0.432 | 0.382 | −27% | 0.518 / 0.113 | 0.768 / 1.041 |
| 2 h | **0.317** | 0.453 | 0.382 | −30% | 0.511 / 0.052 | 0.773 / 1.076 |

The model beats both baselines on every horizon. It is shown on the map only where it beats the
naive forecast; it does on all four.

### 2. Jam classifier: will the segment be congested (score ≥ 5.5, 2.6% of cases)?

| Horizon | F1 | Precision | Recall | ROC-AUC | F1 naive |
|---|---|---|---|---|---|
| 30 min | **0.560** | 0.514 | 0.613 | 0.967 | 0.483 |
| 1 h | **0.531** | 0.474 | 0.604 | 0.961 | 0.419 |
| 1.5 h | **0.517** | 0.448 | 0.612 | 0.959 | 0.366 |
| 2 h | **0.513** | 0.446 | 0.603 | 0.958 | 0.333 |

The probability threshold is tuned for F1 on the validation tail (0.225–0.275), never on the test set.

### 3. Red (jam) segments on the map (score ≥ 6.5)

A median model is cautious with rare, sharp jams. Where the jam classifier is confident, the map
score is lifted to red (`jam_lift`).
- The setting is chosen separately for **rush hours** and the rest of the time. Rush hours are
  weekday hours with ≥ 1.5× the usual share of red, found from the data: 8–9 and 16–19 Almaty.
- Each setting is picked on validation and switched on only if the test confirms it.
- The validation tail is stretched back to hold two weekdays' rush hours: a weekend tail has none
  to tune on.

| Horizon | Red F1: without lift → with lift | Red F1 naive | Colour matches Yandex, model / naive | Red in rush hours: forecast → with lift (reality 3.6%) | MAE cost |
|---|---|---|---|---|---|
| 30 min | 0.300 → **0.386** | 0.375 | **87.0%** / 85.0% | 1.2% → 2.9% | +0.8% |
| 1 h | 0.261 → **0.376** | 0.333 | **86.5%** / 82.6% | 1.0% → 2.8% | +0.7% |
| 1.5 h | 0.238 → **0.368** | 0.290 | **86.3%** / 81.5% | 0.9% → 2.7% | +0.8% |
| 2 h | 0.247 → **0.382** | 0.267 | **86.2%** / 80.8% | 0.9% → 2.7% | +1.1% |

### 4. Live check: what the map showed against what Yandex showed later

Every forecast is stored and compared with the snapshot taken at its target time. On the same
segments, the naive forecast is the snapshot at the moment the forecast was made.
- Period: 42 forecast runs, 01.12 20:30 – 02.12 17:00 UTC, about 2 million checks per horizon.
- The 1.5 h horizon started at 17:00 UTC, so it has no checks yet.

| Horizon | MAE model | MAE naive | Gain | Colour matches, model / naive |
|---|---|---|---|---|
| 30 min | **0.343** | 0.398 | −14% | **85.0%** / 83.0% |
| 1 h | **0.369** | 0.479 | −23% | **84.0%** / 79.8% |
| 2 h | **0.395** | 0.564 | −30% | **83.1%** / 76.8% |

Morning rush (08:00–10:00 Almaty), MAE of the map before the change (01.12) and after it (02.12):
0.48 → **0.38** (30 min), 0.59 → **0.40** (1 h), 0.52 → **0.41** (2 h).

### 5. Previous model against the current one (same rows, test period ending 01.12)

| Horizon | Current (change vs "as now", absolute error) | Previous (score, squared error) | Naive |
|---|---|---|---|
| 30 min | **0.262** | 0.334 | 0.307 |
| 1 h | **0.276** | 0.355 | 0.358 |
| 2 h | **0.284** | 0.367 | 0.399 |

The previous model lost to the naive forecast at 30 min and drew almost no red. That is why the map
used to show "as now".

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
- For every segment we now also compute **how often** it was red at that weekday and hour. Recent
  weeks weigh more, and rare observations are shrunk towards the segment's usual level.
- The segment is shown red when that share is ≥ 50%.
- Backtest over 8 forecast days (7 M unit-hours, `long_red_backtest.py`):

| Threshold on "was red in … of similar days" | Red in weekday peaks (reality 1.30%) | Red F1 in peaks | MAE cost |
|---|---|---|---|
| none (mean only) | 0.58% | 0.37 | — |
| ≥ 40% | 2.06% | 0.44 | +1.9% |
| **≥ 50%** | **1.37%** | **0.45** | **+0.6%** |
| ≥ 60% | 0.97% | 0.42 | +0.2% |

**Correction for the next 48 hours** (`long_ml.py`). A model learns how recent deviations from the
profile carry over. Example: the street was worse than usual yesterday (works, a new signal), so it
will probably stay worse tomorrow.
- It is retrained nightly and checked on the last two forecast days.
- It is used only if it beats the profile by ≥ 2%.
- Only 1–2 days ahead could be validated so far, so only the first 48 hours are corrected.

| Ahead | Typical week | **With correction** | Same as a week ago |
|---|---|---|---|
| 1 day | 0.213 | **0.190** (−10.5%) | 0.251 |
| 2 days | 0.223 | **0.208** (−6.5%) | 0.256 |

The first live nightly check (04.12, the last two forecast days, 0.46 M unit-hours) is more modest:
MAE 0.240 → **0.230 (−4.4%)**, above the 2% bar, so the correction is on
(`models_v2/long_ml_report.json`).

### 7. 90% prediction intervals

The forecast comes with an interval: "with 90% probability between 4.1 and 6.8".
- **Method:** a quantile XGBoost predicts the 5% and 95% of the change. A split-conformal offset is
  then calibrated on the validation tail so that ~90% of targets fall inside.
- **Use:** the map popup shows the interval; a route gets a time range from the same intervals.

| Horizon | Coverage on the test set (target 90%) | Mean width | Coverage where the score changed by ≥ 0.5 |
|---|---|---|---|
| 30 min | 94.5% | 1.35 | 74% |
| 1 h | 94.0% | 1.43 | 76% |
| 1.5 h | 94.8% | 1.47 | 79% |
| 2 h | 94.4% | 1.49 | 79% |

The intervals are slightly conservative overall. They are least reliable exactly where traffic
changes sharply, as expected.

### 8. Graph neural network (experiment, `gnn_v2.py`)

A spatio-temporal GNN on the road graph, trained on a shared A100 with a 6 GB memory cap
(25 minutes).
- **Input:** the last 3 h of every segment, the typical value, the calendar and road attributes.
- **Layers:** two graph layers over all neighbours, downstream and upstream segments.
- **Output:** the change vs "as now" for all four horizons at once.
- **Comparison:** scored on **the same 7.76 M test forecasts** as the production XGBoost, which was
  trained only on data before this test period.

| Horizon | **GNN** | XGBoost | Naive |
|---|---|---|---|
| 30 min | **0.286** | 0.292 | 0.344 |
| 1 h | **0.300** | 0.308 | 0.404 |
| 1.5 h | **0.305** | 0.313 | 0.435 |
| 2 h | **0.311** | 0.317 | 0.458 |

The GNN is 2–3% more accurate on every horizon, and better on congested targets too. The map still
uses XGBoost: serving the GNN needs PyTorch in production and nightly training on the shared GPU.

### 9. Ideas that did not help (A/B on the same split)

| Change | MAE 30 min | MAE 2 h | Decision |
|---|---|---|---|
| baseline | 0.2920 | 0.3164 | — |
| + direction-aware neighbours (downstream / upstream), their change, 2-hop ring | 0.2922 | 0.3164 | dropped: no gain |
| + up to 1500 trees (was 600) | 0.2915 | 0.3163 | kept (cap only; early stopping decides) |
| without weather | 0.2913 | 0.3165 | weather kept: no effect yet (15 days, little rain or snow) |

### 10. Where the model is still weak

- **When a segment really is congested** (score ≥ 5.5), the regressor underestimates it.
  - MAE on those cases is 2.31 at 30 min against 2.08 for naive, and 2.43 against 2.37 at 1 h.
  - From 1.5 h on it is better: 2.47 against 2.62, and 2.48 against 2.81.
  - The jam lift and the classifier exist because of this.
- **Red is still below reality**: 2.7–2.9% in rush hours against 3.6%. The lift is kept
  conservative.
- **Weather** history (Open-Meteo, backfilled from 17.11) has little rain and almost no snow yet,
  and only one confident **road closure** fell into the data so far. The model cannot learn their
  effect yet; the closure features switch on automatically at ≥ 5 closures.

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
| Calendar | time of day (sin / cos), weekday, weekend, horizon |
| Road | class, direction, one-way, lanes, length, location |
| Weather | temperature, precipitation |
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
| Map | live traffic or forecast by segment and direction, with a 90% interval in the popup. Any date: past = what was, the next 2 h = the model's forecast, later = the 3-week forecast (red where usually red). Route A→B: shortest vs fastest with jams and closures, travel-time range, **"Когда выехать?"** (leave now or in 30–120 min). Layers: closures and **unusual jams** (purple: far above the forecast and not an everyday jam) |
| Forecast | a street's history, short-term and 3-week forecast, closures on it |
| Check | forecast vs reality: by horizon, by street and hour, manual 2GIS checks |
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

- **Server:** `docker compose --profile server up -d --build` adds the `api` and `collector`
  containers. `collector` runs `scrape_loop.sh`: snapshot → forecast → retraining → 3-week forecast
  → closures. See [docs/DEPLOY_V2.md](docs/DEPLOY_V2.md).
- **Tests:** `cd scripts/v2 && python test_v2.py` runs the offline checks: no leakage, live
  features = training features, serving guard, closures, the synthetic "sticky" city. Add `--db` for
  end-to-end against a separate test database.

## Repository

```
scripts/v2/            V2 (current)
  scraper_v2.py          tiles → (edge, direction) scores → PostgreSQL; weather
  pixel_map.py           precomputed pixel → road edge / direction lookup (EPSG:3395)
  build_graph.py         OSM ways → routable graph (intersections, ≤150 m pieces, lanes)
  features_v2.py         features from a dense unit × slot matrix (+ neighbours, closures)
  train_v2.py            training, baselines, serving guard, report.json
  predict_v2.py          live forecasts every 30 min
  forecast_long.py       3-week hourly forecast (red where usually red) + nightly forecast-vs-fact evaluation
  long_ml.py             nightly correction of the next 48 h of the 3-week forecast (+ backtest)
  long_red_backtest.py   backtest of the "red share" threshold for future days
  closures.py            Telegram road-closure parser (rules; Claude via closures_llm.py when a key is set)
  weather.py             Open-Meteo weather: backfill + live, OpenWeatherMap fallback
  incidents.py           unusual jams: far above the forecast, not an everyday jam
  gnn_v2.py              experiment: graph neural network vs XGBoost on the same test rows
  recommend_v2.py        SHAP-based street recommendations
  api.py, web/index.html FastAPI + MapLibre dashboard
  test_v2.py             offline / DB tests
db/                    schema, routing functions, migrations
deploy/, docker-compose.yml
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
- **Weather.** The history (from 17.11) has little rain and almost no snow, so its effect cannot be
  estimated yet.
- **Sharp jams.** Jams are still slightly under-represented: in rush hours about 2.7–2.9% red
  against 3.6% in reality. The lift is kept deliberately conservative, so that a busier day does
  not turn the map red by mistake.

## V1 (archived)

The first version averaged traffic over whole map tiles (~0.9–1.8 km) instead of roads. Its
pipeline ran on GitHub Actions and the demo on Hugging Face Spaces.
- Results after fixing two target leaks: XGBoost R² 0.77 against 0.71 for the naive forecast;
  jam F1 0.73.
- Because of the projection error above, its map was shifted ~21 km north.
- Code is kept in `train.py`, `app.py`, `scraper/` and under the git tag `v1-tiles-z15`.
