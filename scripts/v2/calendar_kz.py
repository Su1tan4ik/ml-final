"""
Calendar of Almaty days that are not ordinary: public holidays of Kazakhstan (fixed by law, built in),
plus moved days off, school holidays and events from a CSV you maintain:

    data/v2/calendar.csv   (on the server: ~/almaty-traffic/data/v2/calendar.csv, read at every run)
    date_from,date_to,kind,name
    2027-01-03,2027-01-03,holiday,day off moved by the government
    2026-12-29,2027-01-08,school_break,winter school holidays
    2026-12-20,2026-12-20,event,football match at the Central Stadium

kind: holiday (a day off), school_break, event. Dates are Almaty dates, both ends included.
Used as model features (holiday / school_break / event of the target day) and, for holidays, by
the 3-week profile (a holiday counts as a Sunday).
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALENDAR_CSV = ROOT / "data" / "v2" / "calendar.csv"

# Public holidays (days off) of Kazakhstan fixed by law; Kurban ait follows the lunar calendar and
# moved days off change every year: put them in the CSV.
FIXED_HOLIDAYS = {(1, 1), (1, 2), (1, 7), (3, 8), (3, 21), (3, 22), (3, 23), (5, 1), (5, 7),
                  (5, 9), (7, 6), (8, 30), (10, 25), (12, 16)}
KINDS = ("holiday", "school_break", "event")


@lru_cache(maxsize=1)
def _entries(mtime: float) -> dict[str, frozenset]:
    out: dict[str, set] = {k: set() for k in KINDS}
    if CALENDAR_CSV.exists():
        with open(CALENDAR_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(r for r in f if r.strip() and not r.lstrip().startswith("#")):
                kind = (row.get("kind") or "").strip()
                if kind not in out:
                    continue
                d1 = date.fromisoformat(row["date_from"].strip())
                d2 = date.fromisoformat((row.get("date_to") or row["date_from"]).strip())
                while d1 <= d2:
                    out[kind].add(d1)
                    d1 += timedelta(days=1)
    return {k: frozenset(v) for k, v in out.items()}


def entries() -> dict[str, frozenset]:
    return _entries(CALENDAR_CSV.stat().st_mtime if CALENDAR_CSV.exists() else 0.0)


def is_holiday(d: date) -> bool:
    return (d.month, d.day) in FIXED_HOLIDAYS or d in entries()["holiday"]


def flags(d: date) -> tuple[int, int, int]:
    """(holiday, school_break, event) for one Almaty date."""
    e = entries()
    return int(is_holiday(d)), int(d in e["school_break"]), int(d in e["event"])
