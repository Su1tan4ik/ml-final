#!/bin/bash
# Daily backup of what cannot be collected again: observations, road graph, closures, incidents,
# weather, manual checks, quality history — for every city database. Forecast tables keep their
# structure but not their rows (forecast, forecast_reason, forecast_long: recomputed by the models;
# they are ~35 GB of the 48 GB). Runs on the server HOST (crontab), pg_dump inside traffic_db.
#
#   crontab:  45 13 * * *  ~/almaty-traffic/scripts/v2/backup_db.sh >> ~/almaty-traffic/data/v2/logs/backup.log 2>&1
#
# 13:45 Almaty: away from the scrapes (:02/:08, :32/:38) and the nightly jobs (03:00-08:00).
# pg_dump reads one consistent snapshot and does not block the collector's writes.
# Each dump goes to <city folder>/data/v2/backups/<db>-YYYY-MM-DD.dump (custom format, compressed),
# is checked with pg_restore --list and only then renamed into place; KEEP_DAYS newest are kept.
# health.py warns when the newest one is older than a day. Restore: docs/BACKUP.md.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
KEEP_DAYS="${KEEP_DAYS:-7}"
DB_CONTAINER="${DB_CONTAINER:-traffic_db}"
PG_USER="${PG_USER:-traffic}"
# database -> city folder (its data/ is mounted into that city's collector, where health.py looks)
TARGETS="${TARGETS:-traffic=$ROOT traffic_astana=$ROOT/../astana-traffic}"
DAY="$(date +%F)"
FAILED=""

alert() {   # Telegram through the repo's notify.py (reads TG_* from .env; silent without them)
  python3 -c "import sys; sys.path.insert(0, '$HERE'); from notify import send; send(sys.argv[1])" "$1" || true
}

echo "=== $(date '+%F %T') backup"
for t in $TARGETS; do
  db="${t%%=*}"; dir="${t#*=}/data/v2/backups"
  if ! docker exec "$DB_CONTAINER" psql -U "$PG_USER" -d "$db" -Atc "select 1" >/dev/null 2>&1; then
    echo "$db: no such database - skip"; continue
  fi
  mkdir -p "$dir" || { FAILED="$FAILED $db"; continue; }
  out="$dir/$db-$DAY.dump"; tmp="$out.part"
  start=$(date +%s)
  if docker exec "$DB_CONTAINER" pg_dump -U "$PG_USER" -d "$db" -Fc -Z 6 \
        --exclude-table-data='*.forecast' --exclude-table-data='*.forecast_reason' \
        --exclude-table-data='*.forecast_long' > "$tmp" \
     && docker exec -i "$DB_CONTAINER" pg_restore --list < "$tmp" > /dev/null \
     && mv "$tmp" "$out"; then
    echo "$db: $(du -h "$out" | cut -f1) in $(( $(date +%s) - start )) s -> $out"
    # keep the KEEP_DAYS newest dumps of this database
    ls -1t "$dir/$db"-*.dump 2>/dev/null | tail -n +$((KEEP_DAYS + 1)) | xargs -r rm -f
  else
    rm -f "$tmp"; FAILED="$FAILED $db"; echo "$db: FAILED"
  fi
done
if [ -n "$FAILED" ]; then
  alert "❌ Бэкап базы не удался:$FAILED. Лог: data/v2/logs/backup.log"
  exit 1
fi
