"""
Freight calculator for a company: how to ship N tonnes from A to B — by rail (wagons / containers /
a whole train) or by truck — with an ESTIMATE of cost and delivery time and the risks of that month.

What is exact and what is not (shown with every answer):
  * distances: OSM rail graph (network.py) and road graph (roads.py) — physical length; the KTZ tariff
    distance (Тарифное руководство №4) may differ by a few percent;
  * rail cost: KTZ average revenue per tonne-km (2025: freight segment 2.46 trn KZT / 291 bn t-km =
    8.5 KZT), as a range — the exact tariff depends on the cargo's tariff class, wagon type and the
    regulated rate tables, which are not public (KTZ's own calculator is in the client cabinet);
  * truck cost: three truck classes; per km = diesel (litres/100 km x the month's diesel price, fuel.py)
    + everything else (driver, wear, insurance, margin), calibrated so that a 20 t truck costs the market
    600-850 KZT/km at the November 2026 diesel price; + toll sections on the route (OSM toll=yes,
    roads.py) at the KazAvtoZhol per-km rate of the class (8.3-48 KZT/km on category I roads);
  * delivery time: normative daily distances of the KZ rail freight rules (edition 2004: train 550 km,
    wagon 330 km, container / small 180 km per day + 1-2 days to gather containers), NOT the real
    average — real trips are often longer; truck: ~600 km a day (one driver, rest rules);
  * risks: the month's rail load from the monthly forecast (rail_monthly.py), the grain season, winter
    road closures, border crossings.

    python calculator.py "Алматы-1" "Астана-1" --tonnes 120 --month 2026-12
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

from fuel import ANCHOR as FUEL_ANCHOR
from fuel import price as diesel_price
from network import network
from roads import roads

ROOT = Path(__file__).resolve().parents[2]
FORECAST = ROOT / "data" / "rail" / "forecast.json"
MONTHLY = ROOT / "data" / "rail" / "rail_monthly.csv"

# --- assumptions (each one is stated in the answer) ---
RAIL_KZT_TKM = (6.0, 8.5, 10.0)       # low / typical / high, KZT per tonne-km
WAGON_T = 65                          # load of one gondola / box car
CONTAINER_T = 24                      # 40-ft container, net
TRAIN_T = 3000                        # from this much a whole train (route shipment) makes sense
RAIL_KM_DAY = {"train": 550, "wagon": 330, "container": 180}
RAIL_OPS_DAYS = 2                     # loading / acceptance at origin + unloading at destination
CONTAINER_GATHER_DAYS = lambda km: 1 if km <= 1000 else 2   # noqa: E731
# trucks: name, capacity t, diesel l/100 km, market KZT/km at the anchor diesel price (lo, mid, hi),
# toll KZT/km (KazAvtoZhol 2026: 8.3-48 KZT/km on category I by carrying capacity; passenger car 2.4)
TRUCKS = [("Малотоннажный (до 5 т)", 5, 18, (300, 360, 450), 12.0),
          ("Средний грузовик (до 10 т)", 10, 25, (420, 500, 620), 25.0),
          ("Фура (20 т)", 20, 33, (600, 700, 850), 48.0)]
TRUCK_SHOW_T = 3                      # a smaller class is offered while the load fits in 3 of them
TRUCK_KM_DAY = 600
MANY_TRUCKS = 20                      # more trucks at once than a shipper can usually book
BORDER = {"Достык", "Алтынколь", "Сарыагаш", "Бейнеу", "Болашак", "Петропавловск", "Илецк", "Тобол"}
GRAIN_MONTHS = {9, 10, 11, 12}        # new harvest: 1.3-1.6 mn t of grain a month by rail vs 0.1-0.3 in summer
WINTER_MONTHS = {12, 1, 2}


def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def load_index(month: str) -> dict | None:
    """Forecast (or actual) rail tonnage of that month vs the mean of the last 12 known months."""
    import csv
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


def options(a: str, b: str, tonnes: float, month: str, cargo: str = "general") -> dict:
    net = network()
    r = net.route(a, b)
    sa, sb = net.find(a), net.find(b)
    road = roads().km(sa.lat, sa.lon, sb.lat, sb.lon)
    km, rkm = r["km"], road["km"]
    out = []

    def rail(kind: str, units: int, unit_name: str, unit_t: float):
        days = RAIL_OPS_DAYS + math.ceil(km / RAIL_KM_DAY[kind]) + (CONTAINER_GATHER_DAYS(km) if kind == "container" else 0)
        billed = max(tonnes, units * unit_t)          # a wagon / container is paid in full, even half empty
        lo, mid, hi = (billed * km * k for k in RAIL_KZT_TKM)
        out.append({"mode": f"ЖД, {unit_name}", "units": units, "km": km, "days": days,
                    "cost": [round(lo), round(mid), round(hi)]})

    rail("wagon", math.ceil(tonnes / WAGON_T), f"повагонно ({math.ceil(tonnes / WAGON_T)} ваг.)", WAGON_T)
    rail("container", math.ceil(tonnes / CONTAINER_T), f"в контейнерах ({math.ceil(tonnes / CONTAINER_T)} × 40 фт)",
         CONTAINER_T)
    if tonnes >= TRAIN_T:
        rail("train", math.ceil(tonnes / TRAIN_T), f"маршрутом ({math.ceil(tonnes / TRAIN_T)} поезд.)", 0)
    fuel = diesel_price(month)
    toll_km = road.get("toll_km", 0.0)
    t_days = math.ceil(rkm / TRUCK_KM_DAY) + 1
    trucks = 0
    for name, cap, l100, market, toll_rate in TRUCKS:
        n = math.ceil(tonnes / cap)
        if tonnes > TRUCK_SHOW_T * cap and cap != TRUCKS[-1][1]:
            continue
        per_km = [m - l100 / 100 * FUEL_ANCHOR[1] + l100 / 100 * fuel["price"] for m in market]
        cost = [n * (rkm * k + toll_km * toll_rate) for k in per_km]
        out.append({"mode": f"{name} × {n}", "units": n, "km": rkm, "days": t_days,
                    "cost": [round(c) for c in cost],
                    "parts": {"fuel": round(n * rkm * l100 / 100 * fuel["price"]),
                              "toll": round(n * toll_km * toll_rate)}})
        trucks = n

    cheapest = min(out, key=lambda o: o["cost"][1])
    fastest = min(out, key=lambda o: (o["days"], o["cost"][1]))
    m = int(month[5:7])
    risks = []
    li = load_index(month)
    if li and li["vs_last_12m"] >= 1.05:
        risks.append(f"Сеть загружена выше обычного: {'прогноз' if li['forecast'] else 'факт'} "
                     f"{_fmt(li['month_kt'])} тыс. т за месяц, на {li['vs_last_12m'] - 1:.0%} выше среднего за год "
                     f"— заявку на вагоны подавать заранее.")
    if m in GRAIN_MONTHS:
        risks.append("Сезон вывоза зерна (сентябрь–декабрь): 1,3–1,6 млн т зерна в месяц по ЖД, "
                     "дефицит крытых вагонов и зерновозов" + (" — для зерна подавать заявку за 2–3 недели." if cargo == "grain" else "."))
    if m in WINTER_MONTHS:
        risks.append("Зима: на трассах бывают закрытия из-за метелей и гололёда — срок фуры может вырасти на 1–3 дня.")
    if fuel["yy_pct"] >= 5:
        risks.append(f"Дизель дорожает: {fuel['price']:.0f} ₸/л ({fuel['kind']}), +{fuel['yy_pct']:.1f}% за год "
                     "— цена фуры может вырасти к моменту перевозки.")
    if trucks > MANY_TRUCKS:
        risks.append(f"{trucks} фур одновременно найти трудно: реально перевозка растянется на недели, "
                     "срок и цена фуры занижены.")
    if {sa.name, sb.name} & BORDER or any(x in (sa.name + sb.name) for x in BORDER):
        risks.append("Погранпереход: очередь на передачу вагонов и таможенное оформление, +1–5 дней.")
    return {"from": sa.name, "to": sb.name, "tonnes": tonnes, "month": month, "cargo": cargo,
            "rail_km": km, "road_km": rkm, "toll_km": toll_km, "electrified_share": r["electrified_share"],
            "diesel": fuel,
            "options": out, "cheapest": cheapest["mode"], "fastest": fastest["mode"],
            "risks": risks, "load": li, "path": r["path"],
            "assumptions": [
                f"Цена ЖД — оценка по средней выручке КТЖ за тонно-км ({RAIL_KZT_TKM[1]} ₸, диапазон {RAIL_KZT_TKM[0]}–{RAIL_KZT_TKM[2]}); "
                "точный тариф зависит от класса груза и типа вагона — калькулятор КТЖ в кабинете клиента.",
                f"Грузовик: дизель {fuel['price']:.0f} ₸/л ({fuel['kind']}; Бюро нацстатистики) × расход "
                f"{'/'.join(str(t[2]) for t in TRUCKS)} л/100 км + остальное (водитель, износ, страховка, маржа) "
                f"по рыночным ставкам; фура 20 т — {TRUCKS[-1][3][0]}–{TRUCKS[-1][3][2]} ₸/км при цене дизеля {FUEL_ANCHOR[1]:.0f} ₸.",
                f"Платные участки на маршруте: {toll_km:.0f} км (по OSM), ставка КазАвтоЖол "
                f"{'/'.join(f'{t[4]:g}' for t in TRUCKS)} ₸/км по классу машины (диапазон 8,3–48 ₸/км); "
                "годовой абонемент для частых рейсов дешевле.",
                "Сроки ЖД — нормативные (км в сутки по правилам перевозок), реальные бывают дольше.",
                "Расстояния — по карте OSM; тарифное расстояние КТЖ может отличаться на несколько процентов.",
                "Вагон и контейнер оплачиваются целиком; подвоз до станции и вывоз со станции не учтены."]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tonnes", type=float, default=65)
    ap.add_argument("--month", default=date.today().strftime("%Y-%m"))
    ap.add_argument("--cargo", default="general", choices=["general", "grain", "coal", "metal", "oil"])
    a = ap.parse_args()
    r = options(a.src, a.dst, a.tonnes, a.month, a.cargo)
    print(f"{r['from']} → {r['to']}, {_fmt(r['tonnes'])} т, {r['month']}: ЖД {r['rail_km']:.0f} км "
          f"(электрифицировано {r['electrified_share']:.0%}), дорога {r['road_km']:.0f} км")
    for o in r["options"]:
        print(f"  {o['mode']:38} {o['days']:3d} дн.   {_fmt(o['cost'][1]):>13} ₸  "
              f"({_fmt(o['cost'][0])} … {_fmt(o['cost'][2])})")
    print(f"  дешевле всего: {r['cheapest']}; быстрее всего: {r['fastest']}")
    for x in r["risks"]:
        print("  ⚠", x)
    for x in r["assumptions"]:
        print("  •", x)


if __name__ == "__main__":
    main()
