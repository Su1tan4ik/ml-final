#!/bin/bash
# Collector loop (container / Mac): runs run_scrape.sh at :02 and :32 every hour — or at minute
# SCRAPE_AT_MIN and +30 (0..29): a second city starts a few minutes later, so the two never fetch
# tiles from Yandex at the same time. The slot is still the half hour it falls in.
# (launchd/cron can't read ~/Desktop without Full Disk Access, so this runs as a
#  background process started from a terminal; caffeinate keeps the Mac from idle-sleeping.)
#   start: nohup caffeinate -i scripts/v2/scrape_loop.sh >/dev/null 2>&1 &
#   stop:  pkill -f scrape_loop.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
A=${SCRAPE_AT_MIN:-2}
while true; do
  m=$(date +%-M); s=$(date +%-S)
  if [ "$m" -lt "$A" ]; then wait=$(( (A - m) * 60 - s ))
  elif [ "$m" -lt $((A + 30)) ]; then wait=$(( (A + 30 - m) * 60 - s ))
  else wait=$(( (A + 60 - m) * 60 - s )); fi
  sleep "$wait"
  "$DIR/run_scrape.sh"
done
