"""
Freight calculator for a company: how to ship N tonnes from A to B on a given DATE — by rail (wagons /
containers / a whole train) or by truck — with the cost and the delivery time worked out for that date:

  * days off and public holidays (calendar_kz + data/v2/calendar.csv): warehouses closed -> loading moves to
    the next working day, a truck or wagons wait for unloading (paid idle time); a driver at the wheel on a
    public holiday is paid at least 1.5x (Labour Code, art. 109);
  * traffic in the cities at the hour of departure and arrival (the API passes the city legs: Almaty from our
    3-week ML forecast where holidays count as Sundays, Astana from its observed weekday / Saturday /
    Sunday-or-holiday profile) -> the best hour to leave;
  * laws, orders and decisions in force on that date (rules.py, data/rail/rules.json): the MRP the toll rates
    are set in, toll sections OSM does not know yet, the KTZ tariff increases, the employer pension contribution,
    the spring axle-load limits, the Almaty daytime ban for heavy trucks, driver hours; plans and drafts only in
    the scenario;
  * the month's risks (rail load forecast, grain season, winter, border crossings).

What is exact and what is not (shown with every answer):
  * distances: OSM rail graph (network.py) and road graph (roads.py) — physical length; the KTZ tariff
    distance may differ by a few percent;
  * rail cost: KTZ average revenue per tonne-km in 2025 (2.46 trn KZT / 291 bn t-km = 8.5 KZT, as a range)
    x the tariff increases since (rules.rail_factor) — the exact tariff depends on the cargo class, wagon type
    and the regulated rate tables, which are not public;
  * truck cost: market KZT/km of three classes at the November 2026 diesel price, split into diesel (l/100 km
    x the month's price, fuel.py), the driver (pay, contributions, per diem) and the rest (truck, wear,
    insurance, margin); + tolls; the split is our estimate;
  * delivery time: normative daily distances of the KZ rail freight rules, NOT the real average; truck:
    70 km/h on the road under the driver-hours rules, city parts from the traffic forecast.

    python calculator.py "Алматы-1" "Астана-1" --tonnes 120 --date 2026-12-30
    python calculator.py "Алматы-1" "Астана-1" --tonnes 60 --date 2027-04-06 --scenario
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

import rules
from fuel import ANCHOR as FUEL_ANCHOR
from fuel import price as diesel_price
from network import _hav, network
from roads import roads

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts" / "v2"))
from calendar_kz import is_holiday  # noqa: E402 — public holidays + moved days off (data/v2/calendar.csv)

FORECAST = ROOT / "data" / "rail" / "forecast.json"
MONTHLY = ROOT / "data" / "rail" / "rail_monthly.csv"

# --- rail (each assumption is stated in the answer) ---
RAIL_KZT_TKM = (6.0, 8.5, 10.0)       # 2025 level, KZT per tonne-km (low / typical / high); x rules.rail_factor
WAGON_T = 65                          # load of one gondola / box car
CONTAINER_T = 24                      # 40-ft container, net
TRAIN_T = 3000                        # from this much a whole train (route shipment) makes sense
RAIL_KM_DAY = {"train": 550, "wagon": 330, "container": 180}
CONTAINER_GATHER_DAYS = lambda km: 1 if km <= 1000 else 2   # noqa: E731
RAIL_IDLE_DAY = {"wagon": 12_000, "container": 4_000}   # KZT a day per wagon / container waiting for unloading


@dataclass(frozen=True)
class Truck:
    name: str
    cap: float              # tonnes
    l100: float             # diesel, litres per 100 km
    market: tuple           # market KZT/km at the anchor diesel price (lo, mid, hi), tolls not included
    toll_k: float           # share of the heaviest class's toll (order of 23.06.2026: <=5.5 t 0.40, <=10 t 0.60, >15 t 1)
    heavy_axle: bool        # loaded axle over 8 t: spring limits and the Almaty daytime ban apply
    driver_km: float        # driver pay + employer contributions + per diem, KZT/km (part of `market`)
    idle_day: float         # KZT per day a truck waits for unloading beyond the free 12 h
    drivers: int = 1


TRUCKS = [Truck("Малотоннажный (до 5 т)", 5, 18, (300, 360, 450), 0.40, False, 45, 10_000),
          Truck("Средний грузовик (до 10 т)", 10, 25, (420, 500, 620), 0.60, True, 50, 15_000),
          Truck("Фура (20 т)", 20, 33, (600, 700, 850), 1.00, True, 60, 25_000),
          Truck("Фура (20 т), 2 водителя", 20, 33, (600, 700, 850), 1.00, True, 60, 25_000, drivers=2)]
TOLL_HEAVY_MRP_KM = 44 / 3932         # category I road, truck > 15 t, post-paid: 44 KZT/km in 2025 at MRP 3 932
TRUCK_SHOW_T = 3                      # a smaller class is offered while the load fits in 3 of them
TRUCK_KMH = 70                        # average on the road, trucks
TWO_DRIVERS = {"drive_h": 18, "stop_h": 6}   # two drivers take turns: the truck stands ~6 h a day
LOAD_H = UNLOAD_H = 2
WORK = {"weekdays": "склады работают по будням 9–18", "daily": "склады работают ежедневно 9–18",
        "24/7": "склады работают круглосуточно"}
OPEN_H, CLOSE_H = 9, 18
FREE_WAIT_H = 12                      # waiting for unloading free of charge, then idle days are paid
SPRING_LOAD = 0.5                     # share of the load a truck with axle > 8 t takes under the spring limit (estimate)
SECTION_SNAP_KM = 15                  # a toll section is on the route if the route passes this close to both ends
EVE_NOTE = ("накануне праздника вечером пробок больше обычного: 15.12.2026 в Алматы доля пробок на основных "
            "дорогах 14,8% против ~10% в обычный вторник (наши данные); выезжайте до 16:00 или после 20:00")
MANY_TRUCKS = 20
BORDER = {"Достык", "Алтынколь", "Сарыагаш", "Бейнеу", "Болашак", "Петропавловск", "Илецк", "Тобол"}
GRAIN_MONTHS = {9, 10, 11, 12}
WINTER_MONTHS = {12, 1, 2}


def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def _dm(d: date) -> str:
    return d.strftime("%d.%m")


# ---------------------------------------------------------------- calendar
def holiday(d: date, scenario: bool = False) -> bool:
    """A public holiday (law, moved days off; in the scenario also days off of drafts)."""
    return is_holiday(d) or d in rules.extra_holidays(scenario)


def day_off(d: date, scenario: bool = False) -> bool:
    return d.weekday() >= 5 or holiday(d, scenario)


def open_day(d: date, work: str, scenario: bool = False) -> bool:
    return work != "weekdays" or not day_off(d, scenario)


def next_open(d: date, work: str, scenario: bool = False) -> date:
    while not open_day(d, work, scenario):
        d += timedelta(days=1)
    return d


def daytype(d: date, scenario: bool = False) -> str:
    return "sunday" if d.weekday() == 6 or holiday(d, scenario) else "saturday" if d.weekday() == 5 else "weekday"


# ---------------------------------------------------------------- geometry
@lru_cache(maxsize=64)
def geometry(a: str, b: str) -> dict:
    """Rail and road routes between two stations (cached; do not modify the result)."""
    net = network()
    r = net.route(a, b)
    sa, sb = net.find(a), net.find(b)
    p = roads().path(sa.lat, sa.lon, sb.lat, sb.lon)
    step = max(1, len(p["lat"]) // 400)
    return {"rail": r, "sa": (sa.name, sa.lat, sa.lon), "sb": (sb.name, sb.lat, sb.lon), "road": p,
            "bands": sorted({rules.band(la, lo) for la, lo in zip(p["lat"][::step], p["lon"][::step])}),
            "road_path": [(round(float(la), 5), round(float(lo), 5)) for la, lo in
                          zip(np.r_[p["lat"][::step], p["lat"][-1:]], np.r_[p["lon"][::step], p["lon"][-1:]])]}


def tolls(g: dict, day: date, scenario: bool = False) -> dict:
    """Toll of the heaviest class on the road route on `day`, in MRP, and the paid km: OSM toll=yes
    segments at the category I rate, plus the register's sections (OSM does not know the 2026 ones) at
    their own rate — laid on the route where it passes both ends of a section."""
    p = g["road"]
    rate = np.where(p["seg_toll"], TOLL_HEAVY_MRP_KM, 0.0)       # MRP per km, heaviest class
    paid = p["seg_toll"].astype(float)                            # paid share of each segment
    lat, lon, cum = p["lat"], p["lon"], p["cum_km"]
    sections = []
    for s in rules.toll_sections(day, scenario):
        d1, d2 = _hav(lat, lon, *s["from"]), _hav(lat, lon, *s["to"])
        i, j = int(np.argmin(d1)), int(np.argmin(d2))
        if d1[i] > SECTION_SNAP_KM or d2[j] > SECTION_SNAP_KM or i == j:
            continue
        lo, hi = sorted((i, j))
        span = float(cum[hi] - cum[lo])
        km = min(span, float(s["km"]))
        share = km / span if span > 0 else 0.0
        per_km = s["heavy_kzt"] / s["mrp_at"] / s["km"] if s.get("heavy_kzt") else TOLL_HEAVY_MRP_KM
        rate[lo:hi] = per_km * share
        paid[lo:hi] = share
        sections.append({"id": s["id"], "title": s["title"], "km": round(km, 1)})
    return {"km": round(float((p["seg_km"] * paid).sum()), 1), "heavy_mrp": float((p["seg_km"] * rate).sum()),
            "osm_km": round(float(p["seg_km"][p["seg_toll"]].sum()), 1), "sections": sections}


# ---------------------------------------------------------------- city legs (traffic)
class Leg:
    """The city part of a truck trip: warehouse -> where the route leaves the city (origin) or where it
    enters -> warehouse (destination), and its time by the hour it starts. Filled by the API from the
    city's 3-week ML forecast (hourly; holidays = Sundays) and, outside it, from a weekday / Saturday /
    Sunday-or-holiday profile."""

    def __init__(self, d: dict):
        self.d = d
        self.city, self.km, self.free = d["city"], float(d["km"]), float(d["free_min"])
        self.point = tuple(d["point"])
        self.idx = int(d["path_idx"])
        self.start = datetime.fromisoformat(d["start"]) if d.get("start") else None
        self.hourly = d.get("hourly") or []
        self.profile = d.get("profile") or {}

    def minutes(self, t: datetime, scenario: bool = False) -> float:
        if self.start is not None:
            k = int((t - self.start) // timedelta(hours=1))
            if 0 <= k < len(self.hourly) and self.hourly[k] is not None:
                return float(self.hourly[k])
        prof = self.profile.get(daytype(t.date(), scenario))
        if prof and prof[t.hour] is not None:
            return float(prof[t.hour])
        return self.free

    def source(self, t: datetime) -> str:
        if self.start is not None and 0 <= (t - self.start) // timedelta(hours=1) < len(self.hourly):
            return self.d.get("source", "прогноз")
        return self.d.get("profile_source", "типичная неделя")


def _legs(g: dict, legs: dict | None) -> tuple[Leg | None, Leg | None, float]:
    """City legs and the total road km with them (the road graph's own city part replaced by the leg)."""
    lo = Leg(legs["origin"]) if legs and legs.get("origin") else None
    ld = Leg(legs["dest"]) if legs and legs.get("dest") else None
    cum, km = g["road"]["cum_km"], g["road"]["km"]
    if lo:
        km += lo.km - float(cum[lo.idx])
    if ld:
        km += ld.km - float(cum[-1] - cum[ld.idx])
    return lo, ld, km


# ---------------------------------------------------------------- truck trip
def _drive(t: datetime, hours: float, lim: dict, drivers: int, used: tuple) -> tuple:
    """Drive `hours` from t under the driver rules; used = (hours at the wheel today, since the last break).
    Returns the end, the driving intervals and the new `used`."""
    if drivers > 1:
        day_h, block_h, rest = TWO_DRIVERS["drive_h"], 1e9, timedelta(hours=TWO_DRIVERS["stop_h"])
    else:
        day_h, block_h, rest = lim["day_h"], lim["block_h"], timedelta(hours=lim["rest_h"])
    brk = timedelta(minutes=lim["break_min"])
    today, block = used
    out, left = [], hours
    while left > 1e-9:
        if today >= day_h - 1e-9:
            t, today, block = t + rest, 0.0, 0.0
            continue
        if block >= block_h - 1e-9:
            t, block = t + brk, 0.0
            continue
        step = min(left, day_h - today, block_h - block)
        out.append((t, t + timedelta(hours=step)))
        t, left, today, block = t + timedelta(hours=step), left - step, today + step, block + step
    return t, out, (today, block)


def _holiday_hours(a: datetime, b: datetime, scenario: bool) -> float:
    h, t = 0.0, a
    while t < b:
        nxt = min(b, datetime.combine(t.date() + timedelta(days=1), time()))
        if holiday(t.date(), scenario):
            h += (nxt - t).total_seconds() / 3600
        t = nxt
    return h


def _unload_start(t: datetime, work: str, scenario: bool) -> datetime:
    if work == "24/7":
        return t
    d = t.date()
    if open_day(d, work, scenario) and t <= datetime.combine(d, time(CLOSE_H - UNLOAD_H)):
        return max(t, datetime.combine(d, time(OPEN_H)))
    return datetime.combine(next_open(d + timedelta(days=1), work, scenario), time(OPEN_H))


def _departures(day: date, work: str, scenario: bool, ban: bool, hour: int | None) -> list[datetime]:
    """Possible departures from the warehouse: after a 2-hour loading inside the working hours; a heavy truck
    under a daytime ban leaves only 22:00-07:00 (loaded in the day, it waits for 22:00)."""
    d = day if open_day(day, work, scenario) else next_open(day, work, scenario)
    hours = range(24) if work == "24/7" else range(OPEN_H + LOAD_H, CLOSE_H + 1)
    deps = [datetime.combine(d, time(h)) for h in hours]
    if ban:
        deps = [x for x in deps if x.hour >= 22 or x.hour < 7] or [datetime.combine(d, time(22))]
    if hour is not None:
        deps = [x for x in deps if x.hour == hour] or deps
    return deps


def _ban(bans: list[dict], leg: Leg | None, point: tuple, truck: Truck) -> dict | None:
    if not truck.heavy_axle:
        return None
    city = leg.city if leg else None
    for b in bans:
        if (city is None or b["city"] == city) and rules.inside(point[0], point[1], b["polygon"]):
            return b
    return None


def _truck_trip(tr: Truck, dep: datetime, hw_km: float, lo: Leg | None, ld: Leg | None, ban_d: dict | None,
                work: str, scenario: bool, lim: dict) -> dict:
    m_o = lo.minutes(dep, scenario) if lo else 0.0
    t, iv1, used = _drive(dep, m_o / 60, lim, tr.drivers, (0.0, 0.0))
    left_city = t
    t, iv2, used = _drive(t, hw_km / TRUCK_KMH, lim, tr.drivers, used)
    entry = t
    if ban_d and ban_d["hours"][0] <= t.hour < ban_d["hours"][1]:
        t = datetime.combine(t.date(), time(ban_d["hours"][1]))
    m_d = ld.minutes(t, scenario) if ld else 0.0
    t, iv3, _ = _drive(t, m_d / 60, lim, tr.drivers, used)
    at_wh = t
    start = _unload_start(at_wh, work, scenario)
    wait_h = (start - at_wh).total_seconds() / 3600
    drive = iv1 + iv2 + iv3
    hol_h = sum(_holiday_hours(a, b, scenario) for a, b in drive)
    return {"depart": dep, "left_city": left_city, "entry": entry, "at_warehouse": at_wh, "unload": start,
            "done": start + timedelta(hours=UNLOAD_H), "city_min": (round(m_o), round(m_d)), "wait_h": wait_h,
            "idle_days": math.ceil(max(0.0, wait_h - FREE_WAIT_H) / 24), "holiday_h": hol_h,
            "drive_h": sum((b - a).total_seconds() for a, b in drive) / 3600}


def _truck_cost(tr: Truck, n: int, km: float, heavy_mrp: float, day: date, trip: dict | None, scenario: bool,
                fuel_month: str | None = None) -> dict:
    fuel_p = diesel_price(fuel_month or day.strftime("%Y-%m"))["price"]
    pay = rules.payroll_factor(day, scenario)
    fuel = n * km * tr.l100 / 100 * fuel_p
    driver = n * km * tr.driver_km * tr.drivers * pay
    hol = 0.0 if trip is None else (n * (rules.holiday_pay(day, scenario) - 1) * tr.driver_km * tr.drivers * pay
                                    * trip["holiday_h"] * TRUCK_KMH)
    toll = n * heavy_mrp * tr.toll_k * rules.mrp(day, scenario) * rules.toll_factor(day, scenario)
    wait = 0.0 if trip is None else n * trip["idle_days"] * tr.idle_day
    other = [n * km * (m - tr.l100 / 100 * FUEL_ANCHOR[1] - tr.driver_km) for m in tr.market]
    fixed = fuel + driver + hol + toll + wait
    return {"cost": [round(fixed + o) for o in other],
            "parts": {"fuel": round(fuel), "driver": round(driver), "holiday": round(hol), "toll": round(toll),
                      "wait": round(wait), "other": round(other[1])}}


# ---------------------------------------------------------------- options for one date
def _rail_options(g: dict, tonnes: float, day: date, cargo: str, work: str, scenario: bool, neutral: bool) -> list:
    km = g["rail"]["km"]
    out = []
    kinds = [("wagon", math.ceil(tonnes / WAGON_T), "повагонно ({} ваг.)", WAGON_T),
             ("container", math.ceil(tonnes / CONTAINER_T), "в контейнерах ({} × 40 фт)", CONTAINER_T)]
    if tonnes >= TRAIN_T:
        kinds.append(("train", math.ceil(tonnes / TRAIN_T), "маршрутом ({} поезд.)", 0))
    for kind, units, label, unit_t in kinds:
        a = day if neutral or open_day(day, work, scenario) else next_open(day, work, scenario)
        transit = math.ceil(km / RAIL_KM_DAY[kind]) + (CONTAINER_GATHER_DAYS(km) if kind == "container" else 0)
        arrive = a + timedelta(days=transit)
        unload = arrive + timedelta(days=1)
        if not neutral:
            unload = next_open(unload, work, scenario)
        wait_days = (unload - arrive - timedelta(days=1)).days
        billed = max(tonnes, units * unit_t)
        k = rules.rail_factor(a, kind, cargo, scenario)
        tariff = [billed * km * x * k for x in RAIL_KZT_TKM]
        idle_units = units if kind != "train" else math.ceil(tonnes / WAGON_T)
        idle = wait_days * idle_units * RAIL_IDLE_DAY["container" if kind == "container" else "wagon"]
        out.append({"mode": "ЖД, " + label.format(units), "kind": "rail", "rail_kind": kind, "units": units,
                    "km": km, "days": (unload - day).days + 1, "depart": a.isoformat(), "arrive": arrive.isoformat(),
                    "done": datetime.combine(unload, time(CLOSE_H)).isoformat(timespec="minutes"),
                    "cost": [round(t + idle) for t in tariff],
                    "parts": {"tariff": round(tariff[1]), "wait": round(idle), "tariff_x": round(k, 3)},
                    "wait_days": wait_days,
                    "events": [(a.isoformat(), "погрузка и приём груза на станции"),
                               ((a + timedelta(days=1)).isoformat(), f"в пути {transit} сут. (норматив)"),
                               (arrive.isoformat(), "прибытие на станцию назначения"),
                               (unload.isoformat(), "выгрузка" + (f" (ждали {wait_days} дн.: выходные / праздники)"
                                                                  if wait_days else ""))]})
    return out


def _truck_options(g: dict, tonnes: float, day: date, cargo: str, work: str, scenario: bool, legs: dict | None,
                   neutral: bool, fuel_month: str | None, hour: int | None) -> tuple[list, list]:
    lo, ld, km = _legs(g, legs)
    hw_km = km - (lo.km if lo else 0) - (ld.km if ld else 0)
    lim = rules.drive_limits(day, scenario)
    bans = rules.city_bans(day, scenario)
    sa, sb = g["sa"], g["sb"]
    pa = lo.point if lo else (sa[1], sa[2])
    pb = ld.point if ld else (sb[1], sb[2])
    out, notes = [], []
    # spring axle limit on the route while the truck is on it (the trip is 2-3 days; the month level: that day)
    check = [day] if neutral else [day + timedelta(days=i) for i in range(4)]
    limits = [x for d in check for x in rules.axle_limits(d, scenario)
              if x["band"] in g["bands"] and cargo not in x.get("exempt", [])]
    toll_mrp: dict[date, float] = {}

    def heavy_mrp(d: date) -> float:
        if d not in toll_mrp:
            toll_mrp[d] = tolls(g, d, scenario)["heavy_mrp"]
        return toll_mrp[d]

    for tr in TRUCKS:
        if tonnes > TRUCK_SHOW_T * tr.cap and tr.cap != TRUCKS[-1].cap:
            continue
        spring = bool(limits) and tr.heavy_axle
        cap = tr.cap * (SPRING_LOAD if spring else 1)
        n = math.ceil(tonnes / cap)
        ban_o, ban_d = _ban(bans, lo, pa, tr), _ban(bans, ld, pb, tr)
        if neutral:
            trip = None
            c = _truck_cost(tr, n, km, heavy_mrp(day), day, None, scenario, fuel_month)
            done = None
        else:
            best = None
            for dep in _departures(day, work, scenario, ban_o is not None, hour):
                tp = _truck_trip(tr, dep, hw_km, lo, ld, ban_d, work, scenario, lim)
                key = (tp["done"], tp["idle_days"], sum(tp["city_min"]))
                if best is None or key < best[0]:
                    best = (key, tp)
            trip = best[1]
            c = _truck_cost(tr, n, km, heavy_mrp(trip["depart"].date()), trip["depart"].date(), trip, scenario,
                            fuel_month)
            done = trip["done"]
        o = {"mode": f"{tr.name} × {n}" + (" (полгруза — весна)" if spring else ""), "kind": "truck",
             "truck": tr.name, "units": n, "km": round(km, 1), "cost": c["cost"], "parts": c["parts"],
             "spring": spring, "drivers": tr.drivers}
        if trip:
            o.update({"depart": trip["depart"].isoformat(timespec="minutes"),
                      "done": done.isoformat(timespec="minutes"),
                      "days": (done.date() - day).days + 1, "hours": round((done - trip["depart"]).total_seconds() / 3600, 1),
                      "city_min": trip["city_min"], "wait_h": round(trip["wait_h"], 1), "idle_days": trip["idle_days"],
                      "holiday_h": round(trip["holiday_h"], 1), "ban": [x["id"] for x in (ban_o, ban_d) if x],
                      "events": _truck_events(trip, lo, ld, ban_o, ban_d)})
        out.append(o)
        if spring and not any(nt.startswith("Весеннее") for nt in notes):
            notes.append(f"Весеннее ограничение нагрузки на ось (> 8 т) на маршруте: {limits[0]['title'].split(':')[-1].strip()} — "
                         "грузовики с осью больше 8 т везут примерно полгруза (наша оценка), поэтому машин больше. "
                         "Можно отправить после окончания ограничения, по ЖД или как продукты питания (исключение).")
    return out, notes


def _truck_events(tp: dict, lo: Leg | None, ld: Leg | None, ban_o: dict | None, ban_d: dict | None) -> list:
    ev = [(tp["depart"].isoformat(timespec="minutes"),
           "выезд со склада" + (f", по городу {tp['city_min'][0]} мин" if lo else "")
           + (" (запрет днём: выезд с 22:00)" if ban_o else ""))]
    if lo:
        ev.append((tp["left_city"].isoformat(timespec="minutes"), "выехали из города"))
    ev.append((tp["entry"].isoformat(timespec="minutes"),
               "подъезд к городу назначения" + (" — ждём 22:00 (запрет днём)" if ban_d and 7 <= tp["entry"].hour < 22 else "")))
    ev.append((tp["at_warehouse"].isoformat(timespec="minutes"),
               "у склада получателя" + (f", по городу {tp['city_min'][1]} мин" if ld else "")))
    ev.append((tp["unload"].isoformat(timespec="minutes"),
               "выгрузка" + (f" (ждали {tp['wait_h']:.0f} ч: склад закрыт)" if tp["wait_h"] >= 1 else "")))
    return ev


RAIL_KEY = {"wagon": "ЖД, повагонно", "container": "ЖД, в контейнерах", "train": "ЖД, маршрутом"}


def key(o: dict) -> str:
    """Stable name of an option across dates (the number of wagons / trucks changes)."""
    return o["truck"] if o["kind"] == "truck" else RAIL_KEY[o["rail_kind"]]


def _options(g, tonnes, day, cargo, work, scenario, legs, neutral=False, fuel_month=None, hour=None):
    rail = _rail_options(g, tonnes, day, cargo, work, scenario, neutral)
    trucks, notes = _truck_options(g, tonnes, day, cargo, work, scenario, legs, neutral, fuel_month, hour)
    return rail + trucks, notes


# ---------------------------------------------------------------- answers
def load_index(month: str) -> dict | None:
    """Forecast (or actual) rail tonnage of that month vs the mean of the last 12 known months."""
    rows = list(csv.DictReader(open(MONTHLY))) if MONTHLY.exists() else []
    known = {r["month"]: float(r["tonnes_kt"]) for r in rows if r["tonnes_kt"]}
    if FORECAST.exists():
        for t in json.loads(FORECAST.read_text()):
            if t["target"] == "tonnes_kt":
                for m in t["months"]:
                    known.setdefault(m["month"], m["forecast"])
    if month not in known:
        return None
    last = sorted(k for k in known if k <= month)[-13:-1]
    base = sum(known[k] for k in last) / len(last)
    return {"month_kt": round(known[month]), "vs_last_12m": round(known[month] / base, 3),
            "forecast": month not in {r["month"] for r in rows}}


def plan(a: str, b: str, tonnes: float, day: date | str, cargo: str = "general", work: str = "weekdays",
         scenario: bool = False, legs: dict | None = None, hour: int | None = None) -> dict:
    """Every option for shipping on `day` (date or 'YYYY-MM' = the 15th), with the timeline, the cost and
    what of the calendar, the traffic and the rules went into it."""
    if isinstance(day, str):
        day = date.fromisoformat(day + "-15") if len(day) == 7 else date.fromisoformat(day)
    if work not in WORK:
        raise ValueError(f"work: {', '.join(WORK)}")
    g = geometry(a, b)
    opts, notes = _options(g, tonnes, day, cargo, work, scenario, legs, hour=hour)
    lo, ld, road_km = _legs(g, legs)
    toll = tolls(g, day, scenario)
    fuel = diesel_price(day.strftime("%Y-%m"))
    cheapest = min(opts, key=lambda o: o["cost"][1])
    fastest = min(opts, key=lambda o: (o["done"], o["cost"][1]))
    # calendar on the way
    if work == "weekdays" and day_off(day, scenario):
        notes.insert(0, f"{_dm(day)} — {'праздник' if holiday(day, scenario) else 'выходной'}: склад отправителя не работает, "
                        f"погрузка {_dm(next_open(day, work, scenario))}.")
    hol: dict[date, set] = {}                         # public holidays between departure and unloading, per option
    for o in opts:
        a0, b0 = date.fromisoformat(o["depart"][:10]), date.fromisoformat(o["done"][:10])
        for d in (a0 + timedelta(days=i) for i in range((b0 - a0).days + 1)):
            if holiday(d, scenario):
                hol.setdefault(d, set()).add(key(o))
    if hol:
        who = sorted({k for ks in hol.values() for k in ks})
        notes.append("Праздники в пути: " + ", ".join(_dm(d) for d in sorted(hol))
                     + (f" ({', '.join(who)})" if len(who) < len(opts) else " (у всех вариантов)")
                     + " — склады закрыты (ожидание выгрузки платное), водителю за рулём в праздник доплата ×1,5 (ТК, ст. 109).")
    eve = [d for d in (day + timedelta(days=i) for i in range(3)) if not holiday(d, scenario) and holiday(d + timedelta(days=1), scenario)]
    if eve and (lo or ld):
        notes.append(f"{_dm(eve[0])} — канун праздника: {EVE_NOTE}.")
    for o in opts:
        if o.get("ban"):
            notes.append("Алматы: склад внутри квадрата Саина – аль-Фараби – ВОАД – Рыскулова, грузовикам с осью > 8 т "
                         "ездить там можно только 22:00–07:00 (акимат, с 25.07.2026) — выезд / подъезд ночью.")
            break
    waits = [o for o in opts if (o.get("wait_days") or o.get("idle_days"))]
    if waits:
        notes.append("Простой из-за закрытого склада: " + "; ".join(
            f"{o['mode']} — {o.get('wait_days') or o.get('idle_days')} дн., {_fmt(o['parts']['wait'])} ₸" for o in waits[:3])
            + ". Получатель, который принимает в выходные, или другая дата отправки уберут его.")
    if scenario:
        extra = [r for r in rules.load() if r["status"] in ("plan", "draft") and r["effect"]["kind"] != "info"]
        notes.append("Сценарий: учтены планы и проекты — " + "; ".join(r["title"] for r in extra) + ".")
    return {"from": g["sa"][0], "to": g["sb"][0], "tonnes": tonnes, "date": day.isoformat(),
            "month": day.strftime("%Y-%m"), "cargo": cargo, "work": work, "work_ru": WORK[work], "scenario": scenario,
            "rail_km": g["rail"]["km"], "road_km": round(road_km, 1), "toll_km": toll["km"], "toll_osm_km": toll["osm_km"],
            "toll_sections": toll["sections"], "electrified_share": g["rail"]["electrified_share"],
            "diesel": fuel, "mrp": rules.mrp(day, scenario),
            "options": opts, "cheapest": cheapest["mode"], "fastest": fastest["mode"],
            "notes": notes, "risks": _risks(g, day, cargo, fuel, opts), "load": load_index(day.strftime("%Y-%m")),
            "rules": _applied(day, cargo, scenario, opts, toll),
            "legs": {k: {x: y for x, y in v.d.items() if x not in ("hourly", "profile")} | {"day": _day_profile(v, day, scenario)}
                     for k, v in (("origin", lo), ("dest", ld)) if v},
            "path": g["rail"]["path"], "road_path": g["road_path"], "assumptions": _assumptions(fuel, toll, g)}


def _day_profile(leg: Leg, day: date, scenario: bool) -> dict:
    """Minutes of the city leg for each hour of `day` and where they come from — for the hour chart."""
    hours = [datetime.combine(day, time(h)) for h in range(24)]
    return {"minutes": [round(leg.minutes(t, scenario), 1) for t in hours], "source": leg.source(hours[12]),
            "free_min": leg.free}


def _risks(g: dict, day: date, cargo: str, fuel: dict, opts: list) -> list:
    m = day.month
    risks = []
    li = load_index(day.strftime("%Y-%m"))
    if li and li["vs_last_12m"] >= 1.05:
        risks.append(f"Сеть загружена выше обычного: {'прогноз' if li['forecast'] else 'факт'} "
                     f"{_fmt(li['month_kt'])} тыс. т за месяц, на {li['vs_last_12m'] - 1:.0%} выше среднего за год "
                     f"— заявку на вагоны подавать заранее.")
    if m in GRAIN_MONTHS:
        risks.append("Сезон вывоза зерна (сентябрь–декабрь): 1,3–1,6 млн т зерна в месяц по ЖД, дефицит крытых вагонов "
                     "и зерновозов" + (" — для зерна подавать заявку за 2–3 недели." if cargo == "grain" else "."))
    if m in WINTER_MONTHS:
        risks.append("Зима: на трассах бывают закрытия из-за метелей и гололёда — срок фуры может вырасти на 1–3 дня.")
    if fuel["yy_pct"] >= 5:
        risks.append(f"Дизель дорожает: {fuel['price']:.0f} ₸/л ({fuel['kind']}), +{fuel['yy_pct']:.1f}% за год "
                     "— цена фуры может вырасти к моменту перевозки.")
    trucks = max((o["units"] for o in opts if o["kind"] == "truck"), default=0)
    if trucks > MANY_TRUCKS:
        risks.append(f"{trucks} грузовиков одновременно найти трудно: реально перевозка растянется на недели, "
                     "срок и цена занижены.")
    names = g["sa"][0] + g["sb"][0]
    if any(x in names for x in BORDER):
        risks.append("Погранпереход: очередь на передачу вагонов и таможенное оформление, +1–5 дней.")
    return risks


def _applied(day: date, cargo: str, scenario: bool, opts: list, toll: dict) -> list:
    """Register entries that touch this trip, with how they were counted."""
    sec = {s["id"] for s in toll["sections"]}
    spring = any(o.get("spring") for o in opts)
    banned = {b for o in opts for b in o.get("ban", [])}
    trip_days = [day + timedelta(days=i) for i in range(10)]
    out = []
    for r in rules.load():
        e, k = r["effect"], r["effect"]["kind"]
        on = rules.in_effect(r, day, scenario)
        how = None
        if k == "mrp" and on and rules.mrp(day, scenario) == e["value"]:
            how = f"платные дороги по МРП {e['value']:,} ₸".replace(",", " ")
        elif k == "toll_section":
            how = f"+{next(s['km'] for s in toll['sections'] if s['id'] == r['id']):.0f} км платной дороги" if r["id"] in sec else None
        elif k == "rail" and on and cargo not in e.get("exempt", []):
            how = f"тариф ЖД: {'МЖС' if e['component'] == 'mzhs' else 'тяга' if e['component'] == 'traction' else 'вагоны'} +{e['pct']:g}%"
        elif k == "toll_factor" and on:
            how = f"платные дороги × {e['trucks']:g}"
        elif k == "opvr" and on:
            how = f"зарплата водителя × {rules.payroll_factor(day, scenario):.3f}"
        elif k == "holiday_pay" and any(o.get("holiday_h") for o in opts):
            how = "доплата водителю за часы в праздник"
        elif k == "drive_limits":
            how = "срок грузовика: 9 ч за рулём в сутки, перерывы, отдых"
        elif k == "axle_limit" and r["id"] in {x["id"] for d in (day, day + timedelta(days=3))
                                               for x in rules.axle_limits(d, scenario)} and spring:
            how = "грузовики с осью > 8 т — полгруза"
        elif k == "city_ban" and r["id"] in banned:
            how = "выезд / подъезд только 22:00–07:00"
        elif k == "holidays" and scenario and any(date.fromisoformat(x) in trip_days for x in e["dates"]):
            how = "дополнительные выходные"
        if how or (k == "info" and on and rules.counted(r, scenario)):
            out.append({**rules.public(r), "how": how or "к сведению"})
    return out


def _assumptions(fuel: dict, toll: dict, g: dict) -> list:
    return [
        f"Цена ЖД — средняя выручка КТЖ за тонно-км 2025 года ({RAIL_KZT_TKM[1]} ₸, диапазон {RAIL_KZT_TKM[0]}–{RAIL_KZT_TKM[2]}) "
        "× повышения тарифа с тех пор (МЖС +24% с 21.09.2026, тяга и вагоны +23,5% с 01.12.2026 — по реестру законов); "
        "точный тариф зависит от класса груза и типа вагона.",
        f"Грузовик: рыночная ставка за км при дизеле {FUEL_ANCHOR[1]:.0f} ₸, разложенная на дизель (сейчас {fuel['price']:.0f} ₸/л, "
        f"{fuel['kind']}), водителя (зарплата, взносы, суточные: {'/'.join(f'{t.driver_km:g}' for t in TRUCKS[:3])} ₸/км) и "
        "остальное (машина, износ, страховка, маржа) — разбивка наша оценка.",
        f"Платные дороги: {toll['km']:.0f} км на маршруте ({toll['osm_km']:.0f} км по OSM"
        + (" + участки из реестра: " + ", ".join(f"{s['km']:.0f} км" for s in toll["sections"]) if toll["sections"] else "")
        + "); ставки в МРП (I категория: фура 44 ₸/км в 2025 г. при МРП 3 932), классы 0,4 / 0,6 / 1 от фуры; абонемент дешевле.",
        f"Срок грузовика: {TRUCK_KMH} км/ч на трассе, не больше 9 ч за рулём в сутки, перерыв 45 мин после 4,5 ч, отдых 11 ч; "
        "2 водителя — машина стоит ~6 ч в сутки. Город — по прогнозу пробок на час выезда и подъезда.",
        f"Склады: погрузка и выгрузка по 2 ч в часы работы; ожидание выгрузки бесплатно {FREE_WAIT_H} ч, дальше простой — "
        f"фура {_fmt(TRUCKS[2].idle_day)} ₸ в сутки, вагон {_fmt(RAIL_IDLE_DAY['wagon'])} ₸, контейнер {_fmt(RAIL_IDLE_DAY['container'])} ₸ (оценка).",
        "Сроки ЖД — нормативные (км в сутки по правилам перевозок) + день на выгрузку; реальные бывают дольше.",
        "Вагон и контейнер оплачиваются целиком; подвоз до станции и вывоз со станции не учтены.",
    ]


def days(a: str, b: str, tonnes: float, start: date, n: int = 35, cargo: str = "general", work: str = "weekdays",
         scenario: bool = False, legs: dict | None = None) -> list[dict]:
    """The same shipment for each of the next n days: cost and delivery of every option — when to ship."""
    g = geometry(a, b)
    out = []
    for i in range(n):
        d = start + timedelta(days=i)
        opts, _ = _options(g, tonnes, d, cargo, work, scenario, legs)
        out.append({"date": d.isoformat(), "dow": d.weekday(), "holiday": holiday(d, scenario), "off": day_off(d, scenario),
                    "options": {key(o): {"mode": o["mode"], "cost": o["cost"][1], "done": o["done"][:16],
                                         "days": o["days"], "spring": o.get("spring", False)} for o in opts}})
    return out


def timeline(a: str, b: str, tonnes: float, start: date, months: int = 18, cargo: str = "general") -> dict:
    """Cost of the same shipment month by month (the 15th, no waiting) with and without plans and drafts,
    and the jump on each date a rule starts or a yearly window ends (fuel held at the month before, so the
    jump is the rules alone) — what the laws do to the price."""
    g = geometry(a, b)

    def cost(d: date, scenario: bool, fuel_month: str | None = None) -> dict:
        opts, _ = _options(g, tonnes, d, cargo, "24/7", scenario, None, neutral=True, fuel_month=fuel_month)
        return {key(o): o["cost"][1] for o in opts}

    pts = []
    y, m = start.year, start.month
    for _ in range(months):
        d = date(y, m, 15)
        pts.append({"date": d.isoformat(), "base": cost(d, False), "scenario": cost(d, True)})
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    end = date.fromisoformat(pts[-1]["date"])
    by_date: dict[str, list] = {}
    for c in rules.changes(start, end, scenario=True):
        by_date.setdefault(c["date"], []).append(c)
    for r in rules.load():                       # the end of a yearly window (spring limits) is a change too
        if r.get("every_year") and rules.counted(r, True):
            for yy in range(start.year, end.year + 1):
                d = date(yy, *map(int, r["effect"]["to_md"].split("-")))
                if start <= d <= end:
                    by_date.setdefault(d.isoformat(), []).append({**rules.public(r), "date": d.isoformat(),
                                                                  "title": "Конец: " + r["title"], "end": True})
    steps = []
    for ds, cs in sorted(by_date.items()):
        d = date.fromisoformat(ds)
        fm = (d - timedelta(days=1)).strftime("%Y-%m")
        b0, b1 = cost(d - timedelta(days=1), False, fm), cost(d, False, fm)
        s0, s1 = cost(d - timedelta(days=1), True, fm), cost(d, True, fm)
        delta = {k: b1[k] - b0[k] for k in b1 if k in b0}
        delta_s = {k: s1[k] - s0[k] for k in s1 if k in s0}
        if all(r.get("every_year") for r in cs) and not any(delta.values()) and not any(delta_s.values()):
            continue                             # a yearly window inside another one already on: no jump
        steps.append({"date": ds, "rules": cs, "delta": delta, "delta_scenario": delta_s})
    return {"months": pts, "changes": steps}


def options(a: str, b: str, tonnes: float, month: str, cargo: str = "general") -> dict:
    """The month version (/api/rail/calc): the plan for the 15th of that month."""
    return plan(a, b, tonnes, month, cargo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tonnes", type=float, default=65)
    ap.add_argument("--date", default=(date.today() + timedelta(days=1)).isoformat())
    ap.add_argument("--cargo", default="general", choices=["general", "grain", "coal", "metal", "oil", "food"])
    ap.add_argument("--work", default="weekdays", choices=list(WORK))
    ap.add_argument("--scenario", action="store_true")
    a = ap.parse_args()
    r = plan(a.src, a.dst, a.tonnes, a.date, a.cargo, a.work, a.scenario)
    print(f"{r['from']} → {r['to']}, {_fmt(r['tonnes'])} т, отправка {r['date']} ({r['work_ru']}): ЖД {r['rail_km']:.0f} км, "
          f"дорога {r['road_km']:.0f} км (платных {r['toll_km']:.0f}), МРП {r['mrp']:.0f}")
    for o in r["options"]:
        print(f"  {o['mode']:44} {o['days']:3d} дн. до {o['done']:16}  {_fmt(o['cost'][1]):>13} ₸  "
              f"({_fmt(o['cost'][0])} … {_fmt(o['cost'][2])})  {o['parts']}")
    print(f"  дешевле всего: {r['cheapest']}; быстрее всего: {r['fastest']}")
    for x in r["notes"]:
        print("  •", x)
    for x in r["risks"]:
        print("  ⚠", x)
    for x in r["rules"]:
        print(f"  § [{x['status_ru']}] {x['title']} — {x['how']}")


if __name__ == "__main__":
    main()
