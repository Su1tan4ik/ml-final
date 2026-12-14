"""
Diesel price for the truck options of the freight calculator: average retail price in Kazakhstan by
month, and a price for a month ahead.

Data: Bureau of National Statistics (stat.gov.kz), monthly spreadsheet «Розничные цены на отдельные
товары и услуги в Республике Казахстан (<месяц> <год>)», sheet 1.2, row «Дизельное топливо (общий)»:
price index to the previous month and to the same month a year ago. The spreadsheet has indices only,
so the level is anchored once to the Bureau's own average (ANCHOR: November 2026, 357 KZT per litre of
summer diesel) and every later month is chained with its month-to-month index.
A future month: the last price grown at the last year-on-year rate (a trend, not a forecast of
decisions: a regulated price jump or a new excise is not in it — see laws.py for those).

    python fuel.py fetch          # newest month -> data/rail/fuel.csv (run monthly, after ~10th)
    python fuel.py price 2027-02
"""
from __future__ import annotations

import argparse
import csv
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUEL = ROOT / "data" / "rail" / "fuel.csv"
LIST_URL = "https://stat.gov.kz/ru/industries/economy/prices/spreadsheets/"
FILE_URL = "https://stat.gov.kz/api/iblock/element/{}/file/ru/"
TITLE = re.compile(r"Розничные цены на отдельные товары и услуги в Республике Казахстан \((\w+) (\d{4})")
ROW = "Дизельное топливо (общий)"
ANCHOR = ("2026-11", 357.0)          # Bureau of National Statistics: summer diesel, November 2026, KZT/l
MONTHS = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь",
          "ноябрь", "декабрь"]
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def load() -> list[dict]:
    if not FUEL.exists():
        return []
    return [{"month": r["month"], "mm": float(r["mm"]), "yy": float(r["yy"]), "price": float(r["price"])}
            for r in csv.DictReader(open(FUEL))]


def fetch() -> dict:
    """The newest monthly spreadsheet -> one row of fuel.csv (idempotent)."""
    import io

    import openpyxl
    page = _get(LIST_URL).decode("utf-8", "replace")
    page = re.sub(r"(?s)<svg.*?</svg>", "", page)
    found = None
    for m in re.finditer(r'element/(\d+)', page):
        t = TITLE.search(re.sub(r"<[^>]+>", " ", page[max(0, m.start() - 900):m.start()]))
        if t:
            found = (m.group(1), f"{t.group(2)}-{MONTHS.index(t.group(1).lower()) + 1:02d}")
    if not found:
        raise RuntimeError("stat.gov.kz: retail price spreadsheet not found on the list page")
    el, month = found
    wb = openpyxl.load_workbook(io.BytesIO(_get(FILE_URL.format(el))), read_only=True, data_only=True)
    row = next((r for r in wb["1.2"].iter_rows(values_only=True) if r and str(r[0]).strip() == ROW), None)
    if row is None:
        raise RuntimeError(f"stat.gov.kz: row «{ROW}» not found (spreadsheet layout changed?)")
    mm, yy = float(row[1]), float(row[3])            # to the previous month, to the same month a year ago
    rows = [r for r in load() if r["month"] != month]
    prev = max((r for r in rows if r["month"] < month), key=lambda r: r["month"], default=None)
    if month == ANCHOR[0]:
        price = ANCHOR[1]
    elif prev and _months_between(prev["month"], month) == 1:
        price = prev["price"] * mm / 100
    else:
        raise RuntimeError(f"{month}: no price for the previous month to chain from (anchor {ANCHOR[0]})")
    rows.append({"month": month, "mm": mm, "yy": yy, "price": round(price, 1)})
    rows.sort(key=lambda r: r["month"])
    FUEL.parent.mkdir(parents=True, exist_ok=True)
    with open(FUEL, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["month", "mm", "yy", "price"])
        w.writeheader()
        w.writerows(rows)
    return rows[-1]


def _months_between(a: str, b: str) -> int:
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def price(month: str) -> dict:
    """Diesel price for `month`: the known value, or the last one grown at its year-on-year rate."""
    rows = load()
    if not rows:                                  # fuel.csv not fetched yet: the anchor, no trend
        return {"month": month, "price": ANCHOR[1], "kind": f"оценка Бюро нацстатистики за {ANCHOR[0]}, без прогноза",
                "yy_pct": 0.0}
    known = {r["month"]: r for r in rows}
    if month in known:
        return {"month": month, "price": known[month]["price"], "kind": "факт", "yy_pct": round(known[month]["yy"] - 100, 1)}
    last = max(rows, key=lambda r: r["month"])
    k = _months_between(last["month"], month)
    if k < 0:                                     # older than the data: the earliest known
        first = min(rows, key=lambda r: r["month"])
        return {"month": month, "price": first["price"], "kind": f"нет данных, взят {first['month']}",
                "yy_pct": round(first["yy"] - 100, 1)}
    p = last["price"] * (last["yy"] / 100) ** (k / 12)
    return {"month": month, "price": round(p, 1), "kind": f"прогноз от {last['month']} по годовому росту",
            "yy_pct": round(last["yy"] - 100, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "price"])
    ap.add_argument("month", nargs="?")
    a = ap.parse_args()
    if a.cmd == "fetch":
        print(fetch())
    else:
        print(price(a.month))


if __name__ == "__main__":
    main()
