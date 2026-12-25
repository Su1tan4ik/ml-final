#!/bin/bash
# One scrape slot; called by scrape_loop.sh (collector container / Mac) or a systemd timer / cron.
cd "$(dirname "$0")" || exit 1
ROOT="$(cd ../.. && pwd)"
LOG="$ROOT/data/v2/logs/scrape.log"
mkdir -p "$(dirname "$LOG")"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
PY="${PYTHON:-$ROOT/venv/bin/python}"
M="$ROOT/models_v2"
LOCK="$M/.train.lock"   # directory lock (mkdir is atomic; flock is missing on macOS)
{
  echo "=== $(date '+%F %T')"
  # make sure the DB container is up (on the Mac Docker Desktop may still be starting)
  if [ -z "$IN_DOCKER" ] && ! docker exec traffic_db pg_isready -q -U traffic 2>/dev/null; then
    [ "$(uname)" = Darwin ] && open -ga Docker
    for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 5; done
    (cd "$ROOT" && docker compose up -d db)
    for i in $(seq 1 30); do docker exec traffic_db pg_isready -q -U traffic 2>/dev/null && break; sleep 2; done
  fi
  export PYTHONWARNINGS="ignore::RuntimeWarning"   # numpy "mean of empty slice" on units without history — expected
  OUT=$("$PY" scraper_v2.py 2>&1); RC=$?
  echo "$OUT"
  echo "scrape exit $RC"
  "$PY" notify.py "$RC" "$(echo "$OUT" | tail -n 3)"   # Telegram on failure / recovery (no-op without TG_*)
  # whole-pipeline health once an hour (stale forecasts, nightly jobs not done, a query stuck for
  # hours): Telegram only when a check gets worse or all recover. Never blocks the slot.
  [ "$(date -u +%-M)" -lt 30 ] && { timeout 60 "$PY" health.py --notify | grep -v "^ok"; true; }
  # a city that is only gathering data (COLLECT_ONLY=1): no models, forecasts, unusual jams or
  # closures (that Telegram channel is Almaty's) — the scrape above is all
  [ "${COLLECT_ONLY:-0}" = 1 ] && exit 0
  H=$(date -u -d '+5 hours' +%-H 2>/dev/null || date -u -v+5H +%-H)   # Kazakhstan time (UTC+5)
  MIN=$(date -u +%-M)

  # a city forecast with another city's short-term models (TRANSFER_FROM = that city's model folder;
  # Astana with Almaty's until its own is better): transfer_v2 checks them on this city's data and
  # serves each horizon only where it beats "as now" here. Re-checked at once without a model, then
  # daily at 06:xx — after the source city's nightly retraining (03:00), on one more day of data.
  # Next to it the city's OWN model (train_v2 --out models_v2/own, forecasts in schema "own"): at once
  # without one, every 2 h while < 7 days of data, then daily at 03:xx; compare_models.py puts both
  # on the same rows after each run (models_v2/compare.json -> the map's default model).
  # No 3-week forecast, unusual jams or closures: they need weeks of this city's data, and the
  # closures channel is Almaty's.
  if [ -n "$TRANSFER_FROM" ]; then
    O="$M/own"
    OLOCK="$M/.own.lock"
    compare() { [ -f "$M/meta.json" ] && [ -f "$O/meta.json" ] && { "$PY" compare_models.py; echo "compare exit $?"; }; }
    if [ ! -f "$M/meta.json" ] || { [ "$H" -eq 6 ] && [ "$MIN" -lt 30 ]; }; then
      mkdir -p "$M"
      find "$LOCK" -maxdepth 0 -mmin +240 -exec rmdir {} \; 2>/dev/null
      if mkdir "$LOCK" 2>/dev/null; then
        echo "transfer: started in background"
        ( "$PY" transfer_v2.py --src "$TRANSFER_FROM"; echo "transfer exit $?"; compare; rmdir "$LOCK" ) >> "$LOG" 2>&1 < /dev/null &
      fi
    fi
    if [ ! -f "$O/meta.json" ] \
       || { grep -q '"small_data": true' "$O/report.json" 2>/dev/null && [ $((H % 2)) -eq 0 ] && [ "$MIN" -lt 30 ]; } \
       || { [ "$H" -eq 3 ] && [ "$MIN" -lt 30 ]; }; then
      mkdir -p "$O"
      find "$OLOCK" -maxdepth 0 -mmin +240 -exec rmdir {} \; 2>/dev/null
      if mkdir "$OLOCK" 2>/dev/null; then
        echo "train own: started in background"
        # at most TRAIN_THREADS cores: the server is shared and the source city forecasts at the same time
        ( OMP_NUM_THREADS=${TRAIN_THREADS:-16} "$PY" train_v2.py --days 28 --out "$O"; echo "train own exit $?"
          compare; rmdir "$OLOCK" ) >> "$LOG" 2>&1 < /dev/null &
      fi
    fi
    [ -f "$M/meta.json" ] && { "$PY" predict_v2.py; echo "predict exit $?"; }
    [ -f "$O/meta.json" ] && { "$PY" predict_v2.py --models "$O" --schema own; echo "predict own exit $?"; }
    exit 0
  fi

  # retrain: no model yet -> now; < 7 days of data -> every 2 h; otherwise daily ~03:00 Almaty (UTC+5).
  # Runs in the BACKGROUND so a long training never delays the next scrape slot; the lock
  # keeps one training at a time, train_v2 swaps model files atomically for predict_v2.
  if [ ! -f "$M/meta.json" ] \
     || { grep -q '"small_data": true' "$M/report.json" 2>/dev/null && [ $((H % 2)) -eq 0 ] && [ "$MIN" -lt 30 ]; } \
     || { [ "$H" -eq 3 ] && [ "$MIN" -lt 30 ]; }; then
    mkdir -p "$M"
    find "$LOCK" -maxdepth 0 -mmin +240 -exec rmdir {} \; 2>/dev/null   # stale lock of a killed run
    if mkdir "$LOCK" 2>/dev/null; then
      echo "train: started in background"
      (
        "$PY" train_v2.py --days 28; echo "train exit $?"
        [ -f "$M/meta.json" ] && { "$PY" recommend_v2.py; echo "recommend exit $?"; }
        # "today" models: 3-10 h ahead, change vs typical from the current state (served only where they
        # beat the 3-week forecast that the map shows otherwise)
        grep -q '"small_data": true' "$M/report.json" 2>/dev/null || {
          "$PY" train_v2.py --days 28 --horizons 6 8 10 12 14 16 18 20 --out "$M/day" --max-train-rows 2000000 \
            --target residual_profile
          echo "train day exit $?"; }
        rmdir "$LOCK"
      ) >> "$LOG" 2>&1 < /dev/null &
    else
      echo "train: previous training still running — skip"
    fi
  fi
  # forecast for the new slot with the current model
  [ -f "$M/meta.json" ] && { "$PY" predict_v2.py; echo "predict exit $?"; }
  # unusual jams: red far beyond the forecast made 30 min earlier, not an everyday rush hour
  "$PY" incidents.py | awk 'NR <= 5 || /confirmed/'; echo "incidents exit ${PIPESTATUS[0]}"   # awk reads to the end: head closed the pipe, print() died before the Telegram send
  # 3-10 h ahead ("today" models), after the short-term forecast and incidents, which need only +30 min
  [ -f "$M/day/meta.json" ] && { "$PY" predict_v2.py --models "$M/day"; echo "predict day exit $?"; }

  # 3-week hourly forecast + nightly evaluation of stored forecasts: once a day after 04:00 Almaty
  # (forecast_long.py --if-missing exits at once otherwise). Background + own lock, like training.
  LLOCK="$M/.long.lock"
  find "$LLOCK" -maxdepth 0 -mmin +180 -exec rmdir {} \; 2>/dev/null
  if [ "$H" -ge 4 ] && mkdir "$LLOCK" 2>/dev/null; then
    ( "$PY" forecast_long.py --if-missing; echo "forecast_long exit $?"; rmdir "$LLOCK" ) >> "$LOG" 2>&1 < /dev/null &
  fi
  # road closures from the city's Telegram channel: every 3 hours (first slot of the hour)
  if [ $((H % 3)) -eq 0 ] && [ "$MIN" -lt 30 ]; then
    "$PY" closures.py | tail -n 1; echo "closures exit ${PIPESTATUS[0]}"
  fi
  # closed sections of the republican roads and storm warnings (КазАвтоЖол's public map), once an hour:
  # data/roads/status.json for the freight calculator + the history of closures
  if [ "$MIN" -lt 30 ]; then
    timeout 120 "$PY" ../rail/road_status.py | awk 'NR <= 4'; echo "road status exit ${PIPESTATUS[0]}"
  fi
  # freight calculator (scripts/rail, country-wide, so only here): draft laws on fuel / roads /
  # freight from legalacts.egov.kz (new ones -> Telegram) and the monthly diesel price; once a day
  if [ "$H" -eq 9 ] && [ "$MIN" -lt 30 ]; then
    timeout 900 "$PY" ../rail/laws.py | awk 'NR <= 3 || /^laws/'; echo "laws exit ${PIPESTATUS[0]}"
    timeout 300 "$PY" ../rail/fuel.py fetch; echo "fuel exit $?"
  fi
} >> "$LOG" 2>&1
