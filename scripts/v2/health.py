"""
Health of the whole pipeline in one place: is data still coming in, are forecasts fresh, did the
nightly jobs (training, 3-week forecast, live quality) run, is anything stuck in the database.

Why: on 11-13.12 the nightly live-quality query hung for 41 h and the next night queued behind it;
nothing told us for two days. Each check is cheap (small tables, indexed max(), pg_stat_activity).

    python health.py            # print the checks (exit 1 if any fails)
    python health.py --notify   # + Telegram when the state gets worse / recovers (run_scrape.sh, hourly)

Used by /api/health and the warning in the page header. Statuses: ok / warn / fail; a check whose
table does not exist in this city's database (e.g. Astana has no nightly jobs yet) is skipped.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common import ROOT

ALMATY = timezone(timedelta(hours=5))
STATE = ROOT / "data" / "v2" / "logs" / ".health_state.json"

# thresholds: (warn, fail)
SLOT_AGE_MIN = (50, 120)            # scrape every 30 min
FORECAST_LAG_MIN = (60, 180)        # newest forecast behind the newest slot
TRAIN_AGE_H = (30, 54)              # nightly training
LONG_QUERY_MIN = (60, 360)          # one database query running that long
LOCK_AGE_H = (6, 24)                # lock dirs of background jobs (models_v2/.*.lock)
DISK_FREE = (0.10, 0.05)            # share of the disk still free
BACKUP_AGE_H = (26, 50)             # daily backup_db.sh (13:45)
BACKUPS = ROOT / "data" / "v2" / "backups"
NIGHTLY_DONE_HOUR = 8               # by 08:00 Almaty yesterday's live quality / today's 3-week run exist

ORDER = {"ok": 0, "warn": 1, "fail": 2}


def _check(name: str, status: str, detail: str) -> dict:
    return {"name": name, "status": status, "detail": detail}


def _level(value: float, warn: float, fail: float, higher_is_worse: bool = True) -> str:
    if not higher_is_worse:
        value, warn, fail = -value, -warn, -fail
    return "fail" if value >= fail else "warn" if value >= warn else "ok"


def _has(conn, table: str) -> bool:
    return conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is not None


def checks(conn, models: Path | None = None, now: datetime | None = None,
           backups: Path | None = BACKUPS) -> list[dict]:
    """All checks for the database behind conn. models, backups = the city's own folders (None: skip)."""
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ALMATY)
    after_nightly = local.hour >= NIGHTLY_DONE_HOUR
    out = []

    last = conn.execute("SELECT max(ts) FROM scrape_run WHERE finished_at IS NOT NULL").fetchone()[0]
    if last is None:
        out.append(_check("scrape", "fail", "ни одного среза в базе"))
    else:
        age = (now - last).total_seconds() / 60
        out.append(_check("scrape", _level(age, *SLOT_AGE_MIN), f"последний срез {age:.0f} мин назад"))

    if last is not None and _has(conn, "forecast"):
        made = conn.execute("SELECT max(made_at) FROM forecast WHERE made_at > %s - interval '2 days'",
                            (now,)).fetchone()[0]
        if made is None:
            out.append(_check("forecast", "fail", "прогнозов нет за 2 дня"))
        else:
            lag = (last - made).total_seconds() / 60
            out.append(_check("forecast", _level(lag, *FORECAST_LAG_MIN),
                              "прогноз по последнему срезу" if lag <= 0 else f"прогноз отстаёт от среза на {lag:.0f} мин"))

    if models is not None and (models / "report.json").exists():
        try:
            t = datetime.fromisoformat(json.loads((models / "report.json").read_text())["trained_at"])
            age = (now - t).total_seconds() / 3600
            out.append(_check("training", _level(age, *TRAIN_AGE_H), f"модель обучена {age:.0f} ч назад"))
        except (KeyError, ValueError) as e:
            out.append(_check("training", "warn", f"report.json не читается: {e}"))

    if _has(conn, "forecast_long_run"):
        made_on = conn.execute("SELECT max(made_on) FROM forecast_long_run").fetchone()[0]
        behind = (local.date() - made_on).days if made_on else None
        if behind is not None:                     # never made (Astana): not this city's job
            st = "ok" if behind == 0 or (behind == 1 and not after_nightly) else "warn" if behind <= 1 else "fail"
            out.append(_check("forecast_3w", st, f"последний прогноз на 3 недели от {made_on}"))

    if _has(conn, "live_quality"):
        day = conn.execute("SELECT max(day) FROM live_quality").fetchone()[0]
        yesterday = local.date() - timedelta(days=1)
        behind = (yesterday - day).days if day else None
        if behind is not None:
            st = "ok" if behind <= 0 or (behind == 1 and not after_nightly) else "warn" if behind <= 1 else "fail"
            out.append(_check("live_quality", st, f"сверка есть по {day}"))

    rows = conn.execute("""
        SELECT extract(epoch FROM now() - query_start) / 60, left(regexp_replace(query, '\\s+', ' ', 'g'), 80)
        FROM pg_stat_activity
        WHERE datname = current_database() AND pid <> pg_backend_pid() AND backend_type = 'client backend'
          AND state <> 'idle' AND query_start < now() - interval '1 minute'
        ORDER BY query_start LIMIT 1""").fetchall()
    if rows:
        mins, q = rows[0]
        st = _level(float(mins), *LONG_QUERY_MIN)
        out.append(_check("db_queries", st, f"самый долгий запрос идёт {float(mins):.0f} мин: {q}"))
    else:
        out.append(_check("db_queries", "ok", "долгих запросов нет"))

    if models is not None and models.exists():
        locks = [(p.name, (now.timestamp() - p.stat().st_mtime) / 3600) for p in models.glob(".*.lock")]
        if locks:
            name, age = max(locks, key=lambda x: x[1])
            out.append(_check("locks", _level(age, *LOCK_AGE_H), f"{name} держится {age:.1f} ч"))

    # only where backups are made (the server): data/v2/backups exists
    if backups is not None and backups.exists():
        dumps = sorted(backups.glob(f"{conn.info.dbname}-*.dump"), key=lambda p: p.stat().st_mtime)
        if not dumps:
            out.append(_check("backup", "fail", "бэкапов базы нет"))
        else:
            age = (now.timestamp() - dumps[-1].stat().st_mtime) / 3600
            out.append(_check("backup", _level(age, *BACKUP_AGE_H),
                              f"последний бэкап {dumps[-1].name}, {age:.0f} ч назад, "
                              f"{dumps[-1].stat().st_size / 2**30:.1f} ГБ"))

    du = shutil.disk_usage(ROOT)
    free = du.free / du.total
    out.append(_check("disk", _level(free, *DISK_FREE, higher_is_worse=False),
                      f"свободно {free:.0%} ({du.free / 2**30:.0f} ГБ)"))
    return out


def summary(items: list[dict]) -> dict:
    worst = max((i["status"] for i in items), key=ORDER.get, default="ok")
    return {"status": worst, "checks": items, "checked_at": datetime.now(timezone.utc).isoformat()}


def notify_change(items: list[dict]) -> None:
    """Telegram only when a check gets worse or everything recovers (state in data/v2/logs)."""
    from notify import send
    old = json.loads(STATE.read_text()) if STATE.exists() else {}
    new = {i["name"]: i["status"] for i in items}
    worse = [i for i in items if ORDER[i["status"]] > ORDER.get(old.get(i["name"], "ok"), 0)]
    recovered = old and all(s == "ok" for s in new.values()) and any(s != "ok" for s in old.values())
    sent = True
    if worse:
        sent = send("⚠️ Пробки V2, проверка здоровья:\n" + "\n".join(
            f"{'❌' if i['status'] == 'fail' else '⚠️'} {i['name']}: {i['detail']}" for i in worse))
    elif recovered:
        sent = send("✅ Пробки V2: все проверки снова в норме.")
    if sent:                      # without Telegram configured keep the old state, so it is sent once it is
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(new))


def main():
    from db import connect
    ap = argparse.ArgumentParser()
    ap.add_argument("--notify", action="store_true")
    a = ap.parse_args()
    with connect() as conn:
        items = checks(conn, ROOT / "models_v2")
    for i in items:
        print(f"{i['status']:4}  {i['name']:13} {i['detail']}")
    if a.notify:
        notify_change(items)
    sys.exit(1 if summary(items)["status"] == "fail" else 0)


if __name__ == "__main__":
    main()
