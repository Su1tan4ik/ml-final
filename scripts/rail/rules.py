"""
Laws, orders and decisions that change the cost or the time of a freight trip, applied by the shipping
date. The register is data/rail/rules.json (curated: every entry has its source and the date it was
checked; laws.py finds new drafts daily and a person adds them here). Re-read when the file changes, so
an edit on the server works without a restart.

Status of an entry and whether the price counts it:
  in_force  действует                     -> counted
  adopted   принят, вступит с даты        -> counted from its date
  expected  ожидается (ежегодная практика, напр. весенние ограничения) -> counted, marked as expected
  plan      план ведомства, приказа нет   -> only in the scenario «с планами и проектами»
  draft     проект на обсуждении          -> only in the scenario

Effect kinds (effect.kind): mrp (the MRP from that date; toll rates are set in MRP), toll_section (a paid
section the OSM road graph does not know yet), toll_factor (all truck tolls x factor), rail (a component
of the KTZ tariff + pct: mzhs = main network, traction = locomotives, wagon = wagons / containers; exempt
cargo), opvr (employer pension contribution rate), holiday_pay (driver pay on public holidays), drive_limits
(driver hours), axle_limit (seasonal limit on the axle load, every year in its window), city_ban (hours
when heavy trucks may not move in an area), holidays (extra days off from a draft), info (shown, no effect).

    python rules.py 2027-04-10            # what applies on that day
    python rules.py 2027-04-10 --scenario
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "data" / "rail" / "rules.json"
STATUS_RU = {"in_force": "действует", "adopted": "принят", "expected": "ожидается", "plan": "план",
             "draft": "проект"}
COUNTED = {"in_force", "adopted", "expected"}
SCENARIO = COUNTED | {"plan", "draft"}
# shares of the KTZ freight tariff by component — our estimate, KTZ does not publish them. All three rose
# by ~24% in autumn 2026, so for ordinary cargo the result hardly depends on the split; it matters for
# containers (no traction increase) and socially important food (no increase at all).
RAIL_SHARES = {"mzhs": 0.55, "traction": 0.30, "wagon": 0.15}
OPVR_BASE = 0.035                 # employer pension contribution in 2026 — the truck rates are of 2026
NORTH_LAT = 46.3                  # spring limits: north / centre vs south / west groups of regions (approx.)

_cache: dict = {"mtime": None, "rules": []}


def load() -> list[dict]:
    """All entries of the register (re-read when the file changes)."""
    try:
        m = RULES.stat().st_mtime
    except FileNotFoundError:
        return []
    if _cache["mtime"] != m:
        _cache["rules"] = json.loads(RULES.read_text())["rules"]
        _cache["mtime"] = m
    return _cache["rules"]


def _d(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def counted(r: dict, scenario: bool) -> bool:
    return r["status"] in (SCENARIO if scenario else COUNTED)


def in_effect(r: dict, day: date, scenario: bool = False) -> bool:
    """Counted and in effect on `day`. Yearly entries (every_year: the spring axle limits) are in their
    month-day window of every year — the dates of the year they were last announced."""
    if not counted(r, scenario):
        return False
    e = r["effect"]
    if r.get("every_year"):
        a = date(day.year, *map(int, e["from_md"].split("-")))
        b = date(day.year, *map(int, e["to_md"].split("-")))
        return a <= day < b
    start, until = _d(r["date"]), _d(r.get("until"))
    return start <= day and (until is None or day < until)


def active(day: date, scenario: bool = False, kind: str | None = None) -> list[dict]:
    return [r for r in load() if in_effect(r, day, scenario) and (kind is None or r["effect"]["kind"] == kind)]


def mrp(day: date, scenario: bool = False) -> float:
    """The MRP in force on `day` (the latest mrp entry that has started)."""
    rs = sorted(active(day, scenario, "mrp"), key=lambda r: r["date"])
    return float(rs[-1]["effect"]["value"]) if rs else 4325.0


def rail_factor(day: date, kind: str, cargo: str, scenario: bool = False) -> float:
    """KTZ tariff on `day` relative to the 2025 level the base rate is from: sum over components of
    share x product of the increases since then (exempt cargo / containers skip the component)."""
    tags = {cargo} | ({"container"} if kind == "container" else set())
    out = 0.0
    for comp, share in RAIL_SHARES.items():
        k = 1.0
        for r in active(day, scenario, "rail"):
            e = r["effect"]
            if e["component"] == comp and not tags & set(e.get("exempt", [])):
                k *= 1 + e["pct"] / 100
        out += share * k
    return out


def toll_factor(day: date, scenario: bool = False) -> float:
    k = 1.0
    for r in active(day, scenario, "toll_factor"):
        k *= r["effect"].get("trucks", 1.0)
    return k


def payroll_factor(day: date, scenario: bool = False) -> float:
    """Driver labour cost relative to 2026: the employer pension contribution (OPVR) on top of the wage."""
    rs = sorted(active(day, scenario, "opvr"), key=lambda r: r["date"])
    rate = rs[-1]["effect"]["rate"] if rs else OPVR_BASE
    return (1 + rate) / (1 + OPVR_BASE)


def holiday_pay(day: date, scenario: bool = False) -> float:
    rs = active(day, scenario, "holiday_pay")
    return float(rs[0]["effect"]["factor"]) if rs else 1.0


def drive_limits(day: date, scenario: bool = False) -> dict:
    rs = active(day, scenario, "drive_limits")
    return rs[0]["effect"] if rs else {"day_h": 9, "block_h": 4.5, "break_min": 45, "rest_h": 11}


def toll_sections(day: date, scenario: bool = False) -> list[dict]:
    return [{"id": r["id"], "title": r["title"], **r["effect"]} for r in active(day, scenario, "toll_section")]


def band(lat: float, lon: float) -> str:
    """Group of regions for the spring limits (Minister of Transport, 19.03.2026): north / centre vs south /
    west. Approximation by coordinates: in the west (lon < 55: Atyrau, Mangystau vs WKO) the line is ~48.5 N,
    elsewhere ~46.3 N (Balkhash is in Karaganda region, the north group)."""
    return "north" if lat >= (48.5 if lon < 55 else NORTH_LAT) else "south"


def axle_limits(day: date, scenario: bool = False) -> list[dict]:
    """Seasonal axle-load limits in force on `day`, each with its band of regions."""
    return [{"id": r["id"], "title": r["title"], "status": r["status"], **r["effect"]}
            for r in active(day, scenario, "axle_limit")]


def city_bans(day: date, scenario: bool = False) -> list[dict]:
    return [{"id": r["id"], "title": r["title"], **r["effect"]} for r in active(day, scenario, "city_ban")]


def extra_holidays(scenario: bool = False) -> set[date]:
    """Days off from drafts (only in the scenario)."""
    out = set()
    for r in load():
        if r["effect"]["kind"] == "holidays" and counted(r, scenario):
            out |= {date.fromisoformat(x) for x in r["effect"]["dates"]}
    return out


def inside(lat: float, lon: float, poly: list[list[float]]) -> bool:
    """Point in polygon (ray casting; polygon as [[lat, lon], ...])."""
    hit = False
    for (a_lat, a_lon), (b_lat, b_lon) in zip(poly, poly[1:] + poly[:1]):
        if (a_lat > lat) != (b_lat > lat):
            x = a_lon + (lat - a_lat) / (b_lat - a_lat) * (b_lon - a_lon)
            if lon < x:
                hit = not hit
    return hit


def changes(start: date, end: date, scenario: bool = True) -> list[dict]:
    """Entries that start (or, yearly, start a window) between start and end — for the timeline of a trip."""
    out = []
    for r in load():
        if not counted(r, scenario) or r["effect"]["kind"] == "info":
            continue
        if r.get("every_year"):
            for y in range(start.year, end.year + 1):
                d = date(y, *map(int, r["effect"]["from_md"].split("-")))
                if start <= d <= end:
                    out.append({**public(r), "date": d.isoformat()})
        elif start <= _d(r["date"]) <= end:
            out.append(public(r))
    return sorted(out, key=lambda r: r["date"])


def public(r: dict) -> dict:
    """What the page shows for an entry."""
    out = {"id": r["id"], "title": r["title"], "status": r["status"], "status_ru": STATUS_RU[r["status"]],
           "date": r["date"], "until": r.get("until"), "every_year": bool(r.get("every_year")),
           "kind": r["effect"]["kind"], "affects": r.get("affects", ""), "source": r.get("source", ""),
           "url": r.get("url", ""), "checked": r.get("checked", ""), "note": r.get("note", "")}
    if r["effect"]["kind"] == "city_ban":                 # the area, for the map
        out.update({"city": r["effect"]["city"], "polygon": r["effect"]["polygon"], "hours": r["effect"]["hours"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day", nargs="?", default=date.today().isoformat())
    ap.add_argument("--scenario", action="store_true")
    a = ap.parse_args()
    d = date.fromisoformat(a.day)
    print(f"{d}: МРП {mrp(d, a.scenario):.0f}, ЖД x{rail_factor(d, 'wagon', 'general', a.scenario):.3f} "
          f"(контейнер x{rail_factor(d, 'container', 'general', a.scenario):.3f}), платные дороги x{toll_factor(d, a.scenario)}, "
          f"зарплата водителя x{payroll_factor(d, a.scenario):.4f}")
    for r in active(d, a.scenario):
        print(f"  [{STATUS_RU[r['status']]}] {r['title']}")


if __name__ == "__main__":
    main()
