"""
Toll sections of Kazakhstan's republican roads and what a truck pays on a route: all 28 sections of the
operator (КазАвтоЖол, 6 376 km here vs 6 379.59 km stated by the Ministry in November 2026) with the
operator's own geometry (public road map, the same layer road_status.py reads).

A truck pays per km by the road's category and the truck class (Ministry of Transport, December 2025,
RATE_KZT_KM); the rates are set in MRP, so they grow with the MRP of the shipping date. Two sections have
published truck tariffs for the whole trip and use them. The paid km of a section on a route = the km the
route runs along its geometry, at most its official length (some drawn lines are longer than the paid part).

    data/roads/toll_sections.json — the sections: name, official km, category, start date, geometry, source

    python toll.py build LAYER.json   # geometry from a saved layer response -> toll_sections.json
    python toll.py check              # list the sections, total km
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from road_status import on_route, simplify, wkt_lines

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ROOT / "data" / "roads" / "toll_sections.json"
MAP_URL = "https://ru.qaj.kz/maps/"
RATES_URL = "https://tengrinews.kz/autonews/kakie-dorogi-stanut-platnyimi-v-kazahstane-v-2026-godu-587923/"
RATE_MRP = 3932                       # MRP of 2025, when these rates were stated
# KZT per km, (prepaid, postpaid), by road category and truck class (max carrying capacity, t)
RATE_KZT_KM = {"I": {5.5: (15, 17), 10: (22, 26), 15: (30, 35), 99: (37, 44)},
               "II": {5.5: (13, 15), 10: (19, 22), 15: (25, 30), 99: (31, 37)}}
MIN_RUN_KM = 3.0                      # a shorter stretch near a section = a crossing road, not the section

PRESS = "https://liter.kz/kakie-avtodorogi-stanut-platnymi-v-kazakhstane-1783580311/"
INBIZ = "https://inbusiness.kz/ru/news/v-kazahstane-platnymi-stanut-vse-osnovnye-dorogi"
ARASHA = "https://ru.arasha.kz/7689-eshhe-odna-trass-stanet-platnym-v-kazaxstane"
CARS = "https://kzosago.ru/platnye-dorogi/"          # 13 sections where cars pay = category I
# gid of the layer -> official km (None = the drawn length), category, start date, heavy-truck tariff, source
META = {
    1: (134, "I", None, None, CARS), 2: (211, "I", None, None, CARS), 3: (60.75, "I", None, None, CARS),
    4: (186, "I", None, None, CARS), 5: (42, "I", None, None, CARS), 6: (237.525, "I", None, None, CARS),
    7: (446.5, "I", None, None, CARS), 8: (375, "I", None, None, CARS), 9: (84, "I", None, None, CARS),
    10: (295, "I", None, None, CARS), 11: (89.3, "I", None, None, CARS), 2000: (151, "I", None, None, CARS),
    2756: (645.64, "I", "2026-07-10", {"kzt": 29343, "mrp": 4325}, INBIZ),
    2757: (80, "I", "2026-07-10", None, PRESS),
    2755: (772.955, "II", "2026-07-11", {"mrp_units": 6.8812}, ARASHA),
    2006: (381, "II", None, None, INBIZ), 548: (83, "II", "2025-02-22", None, MAP_URL),
    1911: (163, "II", "2025-02-22", None, MAP_URL), 1038: (454, "II", None, None, MAP_URL),
    2005: (175, "II", None, None, MAP_URL), 1998: (57, "II", None, None, MAP_URL),
    758: (None, "II", None, None, MAP_URL), 761: (None, "II", None, None, MAP_URL),
    762: (None, "II", None, None, MAP_URL), 763: (None, "II", None, None, MAP_URL),
    764: (None, "II", None, None, MAP_URL), 731: (None, "II", None, None, MAP_URL),
    95: (None, "II", None, None, MAP_URL),
}
SKIP = {2004}                         # «Балхаш – Бурылбайтал» (91 km) is inside 2756 since July 2026


def build(features: list) -> list[dict]:
    """Sections from the layer's toll features + META; prints toll features META does not know."""
    out = []
    for f in features:
        a = f["attributes"]
        if str(a.get("is_toll_road")) != "1":
            continue
        gid = int(a["gid"])
        if gid in SKIP:
            continue
        if gid not in META:
            print(f"  new toll section, add it to META: {gid} {a.get('name_ru')} ({a.get('length')} km)")
            continue
        km, cat, since, tariff, src = META[gid]
        lines = [simplify(x, 0.15) for x in wkt_lines(a.get("geom_wkt"))]
        drawn = sum(_len(x) for x in lines)
        out.append({"id": gid, "name": " ".join((a.get("name_ru") or "").split()), "km": km or round(drawn, 1),
                    "official_km": km is not None, "category": cat, "since": since, "tariff": tariff,
                    "source": src, "geometry": MAP_URL, "lines": lines})
    out.sort(key=lambda s: s["name"])
    SECTIONS.parent.mkdir(parents=True, exist_ok=True)
    SECTIONS.write_text(json.dumps({"about": "Платные участки дорог республиканского значения (КазАвтоЖол). Строит scripts/rail/toll.py "
                                    "build; длина официальная, где она есть, иначе по карте оператора; ставки — в toll.py.",
                                    "rates_source": RATES_URL, "sections": out}, ensure_ascii=False, separators=(",", ":")))
    return out


def _len(line) -> float:
    from network import _hav
    p = np.asarray(line, float)
    return float(_hav(p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]).sum())


@lru_cache(maxsize=1)
def _load(mtime: float) -> list[dict]:
    return json.loads(SECTIONS.read_text())["sections"]


def sections() -> list[dict]:
    return _load(SECTIONS.stat().st_mtime) if SECTIONS.exists() else []


def rate_mrp_km(s: dict, capacity_t: float, prepaid: bool = False) -> float:
    """MRP per km of a section for a truck of this carrying capacity (postpaid by default)."""
    k = 0 if prepaid else 1
    rates = RATE_KZT_KM[s["category"]]
    cls = min(c for c in rates if capacity_t <= c)
    r = rates[cls][k] / RATE_MRP
    t = s.get("tariff")
    if t and not prepaid:                      # published tariff of the heaviest class for the whole section
        heavy = t.get("mrp_units") or t["kzt"] / t["mrp"]
        return heavy / s["km"] * rates[cls][1] / rates[99][1]
    return r


def route_sections(path: dict, day_iso: str | None = None) -> list[dict]:
    """Toll sections the route runs along (in force on `day_iso`), with the paid km and where they begin."""
    out = []
    for s in sections():
        if day_iso and s["since"] and s["since"] > day_iso:
            continue
        hit = on_route(path, s["lines"], buf_km=0.8, min_km=min(MIN_RUN_KM, 0.6 * s["km"]))
        if hit:
            paid = min(hit["km"], s["km"])
            if paid >= 1:
                out.append({"id": s["id"], "name": s["name"], "km": round(paid, 1), "from_km": round(hit["from_km"]),
                            "category": s["category"], "since": s["since"], "source": s["source"], "_s": s})
    return sorted(out, key=lambda x: x["from_km"])


def cost_mrp(hits: list[dict], capacity_t: float, prepaid: bool = False) -> float:
    return float(sum(h["km"] * rate_mrp_km(h["_s"], capacity_t, prepaid) for h in hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("layer", nargs="?")
    a = ap.parse_args()
    if a.cmd == "build":
        if a.layer:
            f = json.loads(Path(a.layer).read_text())["features"]
        else:
            from road_status import API, CLOSED_BODY, _get
            f = _get(f"{API}/attrtable", CLOSED_BODY)["features"]
        build(f)
    ss = sections()
    for s in ss:
        print(f"  {s['id']:>5} {s['name'][:50]:50} {s['km']:7.1f} км{'' if s['official_km'] else '*'} кат. {s['category']:2} "
              f"{'с ' + s['since'] if s['since'] else ''}")
    print(f"{len(ss)} участков, {sum(s['km'] for s in ss):.0f} км (* — по карте; официально 28 участков, 6 379,59 км)")


if __name__ == "__main__":
    main()
