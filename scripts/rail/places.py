"""
Places of Kazakhstan for the freight calculator:

  data/roads/cities.csv        cities and towns (OpenStreetMap place=city|town): name, region, population,
                               coordinates. The region = the OSM admin_level=4 area the city lies in.
  data/roads/facilities.json   roadside service of the republican roads (КазАвтоЖол's public map «Карта
                               объектов придорожного сервиса», Google My Maps): where a driver can stop for the
                               11-hour rest — motel / parking / food / fuel / repair, category A–D, road and km.

    python places.py cities                 # from data/rail/raw/kazakhstan-latest.osm.pbf (~1 min)
    python places.py facilities [FILE.kml]  # download the map (or read a saved KML)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CITIES = ROOT / "data" / "roads" / "cities.csv"
FACILITIES = ROOT / "data" / "roads" / "facilities.json"
PBF = ROOT / "data" / "rail" / "raw" / "kazakhstan-latest.osm.pbf"
MAP_ID = "11aFToj60yxBdgy4RbyqacfZCdTostrQk"
MAP_URL = f"https://www.google.com/maps/d/viewer?mid={MAP_ID}"
KML_URL = f"https://www.google.com/maps/d/kml?mid={MAP_ID}&forcekml=1"
UA = {"User-Agent": "Mozilla/5.0 (compatible; freight-planner/1.0)"}
LATIN = str.maketrans("АВСД", "ABCD")
SERVICES = {"sleep": r"мотел|гостини|кемпинг|хостел|ночлег", "parking": r"стоянк|паркинг|парковк",
            "food": r"питани|кафе|шайхана|столов|ресторан|чайхана", "fuel": r"азс|агзс|газс|заправ",
            "shower": r"душ", "repair": r"\bсто\b|шиномонтаж|автосервис|техобслуж"}
REGION_FIX = {"город Алматы": "Алматы", "город Астана": "Астана", "город Шымкент": "Шымкент"}


def build_cities() -> list[dict]:
    import osmium
    cities = []
    for o in osmium.FileProcessor(str(PBF), osmium.osm.NODE).with_filter(osmium.filter.KeyFilter("place")):
        if o.tags.get("place") in ("city", "town"):
            pop = "".join(c for c in o.tags.get("population", "") if c.isdigit())
            cities.append({"name": o.tags.get("name:ru") or o.tags.get("name"), "place": o.tags.get("place"),
                           "population": int(pop or 0), "lat": round(o.location.lat, 5), "lon": round(o.location.lon, 5),
                           "region": o.tags.get("addr:region") or ""})
    # region by the admin_level=4 area that contains the city (even-odd over the boundary ways of each region);
    # only Kazakhstan's own regions (ISO3166-2 KZ-…): the extract cuts neighbours' boundaries open
    rings: dict[int, list] = {}
    names: dict[int, str] = {}
    ways: dict[int, list] = {}
    for o in osmium.FileProcessor(str(PBF), osmium.osm.RELATION).with_filter(osmium.filter.TagFilter(("admin_level", "4"))):
        if o.tags.get("boundary") == "administrative" and (o.tags.get("ISO3166-2") or "").startswith("KZ"):
            names[o.id] = o.tags.get("name:ru") or o.tags.get("name") or ""
            ways[o.id] = [m.ref for m in o.members if m.type == "w" and m.role in ("outer", "")]
    need = {w for ws in ways.values() for w in ws}
    wn = {o.id: [n.ref for n in o.nodes] for o in osmium.FileProcessor(str(PBF), osmium.osm.WAY) if o.id in need}
    nodes = {n for ns in wn.values() for n in ns}
    loc = {o.id: (o.location.lat, o.location.lon) for o in osmium.FileProcessor(str(PBF), osmium.osm.NODE) if o.id in nodes}
    for rid, ws in ways.items():
        rings[rid] = [(loc[a], loc[b]) for w in ws if w in wn for a, b in zip(wn[w], wn[w][1:]) if a in loc and b in loc]
    for c in cities:
        hits = []
        for rid, segs in rings.items():
            inside = False
            for (la1, lo1), (la2, lo2) in segs:
                if (la1 > c["lat"]) != (la2 > c["lat"]):
                    if c["lon"] < lo1 + (c["lat"] - la1) / (la2 - la1) * (lo2 - lo1):
                        inside = not inside
            if inside:
                hits.append(names[rid])
        hits = [REGION_FIX.get(h, h) for h in hits]
        c["region"] = next((h for h in hits if h in ("Алматы", "Астана", "Шымкент")), None) or (hits[0] if hits else "")
    cities = sorted((c for c in cities if c["region"]), key=lambda c: -c["population"])       # outside = another country
    CITIES.parent.mkdir(parents=True, exist_ok=True)
    with open(CITIES, "w", newline="", encoding="utf-8") as f:
        f.write("# Города Казахстана (place=city|town) из OpenStreetMap (Geofabrik), © участники OpenStreetMap, ODbL. "
                "Собирает scripts/rail/places.py cities.\n")
        w = csv.DictWriter(f, fieldnames=["name", "region", "population", "place", "lat", "lon"], delimiter=";")
        w.writeheader()
        w.writerows({k: c[k] for k in w.fieldnames} for c in cities)
    return cities


def parse_kml(s: str) -> list[dict]:
    out = []
    for folder, body in re.findall(r"<Folder>\s*<name>(.*?)</name>(.*?)</Folder>", s, re.S):
        folder = html.unescape(folder).strip()
        if "не функционируют" in folder.lower():
            continue
        for p in re.findall(r"<Placemark>(.*?)</Placemark>", body, re.S):
            if "<Point>" not in p:
                continue
            m = re.search(r"<coordinates>\s*([-\d.]+),([-\d.]+)", p)
            name = re.search(r"<name>(.*?)</name>", p, re.S)
            desc = re.search(r"<description>(.*?)</description>", p, re.S)
            text = lambda x: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>|<!\[CDATA\[|\]\]>", " ", x))).strip()   # noqa: E731
            name, desc = text(name.group(1)) if name else "", text(desc.group(1)) if desc else ""
            low = f"{name} {desc} {folder}".lower()
            cat = re.search(r"категори\w*\s*[\"«“]?\s*([ABCDАВСД])(?![а-яa-z])", f"{folder} {desc}", re.I)
            km = re.search(r"а/д\s*(.{3,80}?)\s*км\s*([\d+]+)", desc)
            out.append({"name": re.sub(r"\s*(АЗС|АГЗС)?$", "", name).strip() or name or "объект сервиса",
                        "lat": round(float(m.group(2)), 5), "lon": round(float(m.group(1)), 5),
                        "cat": cat.group(1).upper().translate(LATIN) if cat else "",
                        "standard": "не соответствующие" not in folder.lower(),
                        "services": [k for k, pat in SERVICES.items() if re.search(pat, low)],
                        "road": re.sub(r"\s+", " ", km.group(1)).strip(' "«»') if km else "", "km": km.group(2) if km else ""})
    return out


def build_facilities(kml: str | None = None) -> list[dict]:
    s = Path(kml).read_text(encoding="utf-8") if kml else urllib.request.urlopen(
        urllib.request.Request(KML_URL, headers=UA), timeout=120).read().decode("utf-8", "replace")
    items = [x for x in parse_kml(s) if x["services"]]
    FACILITIES.parent.mkdir(parents=True, exist_ok=True)
    FACILITIES.write_text(json.dumps({"about": "Объекты придорожного сервиса на дорогах республиканского значения — публичная карта "
                                      "КазАвтоЖола (Google My Maps). Строит scripts/rail/places.py facilities.",
                                      "source": MAP_URL, "items": items}, ensure_ascii=False, separators=(",", ":")))
    return items


@lru_cache(maxsize=1)
def _cities(mtime: float) -> list[dict]:
    rows = csv.DictReader((x for x in open(CITIES, encoding="utf-8") if not x.startswith("#")), delimiter=";")
    out, seen = [], set()
    for r in rows:                                # the file is sorted by population
        label = r["name"] if r["name"] not in seen else f"{r['name']} ({r['region']})"
        seen.add(r["name"])
        out.append({**r, "population": int(r["population"]), "lat": float(r["lat"]), "lon": float(r["lon"]), "label": label})
    return out


def cities() -> list[dict]:
    """Cities by population; `label` is unique («Актау», «Актау (Карагандинская область)»): the largest of
    several cities with one name keeps the bare name."""
    return _cities(CITIES.stat().st_mtime) if CITIES.exists() else []


def find_city(name: str) -> dict | None:
    """A city by its label, or by its name (the largest one)."""
    q = name.strip().lower()
    return next((c for c in cities() if c["label"].lower() == q), None) or \
        next((c for c in cities() if c["name"].lower() == q), None)


@lru_cache(maxsize=1)
def _facilities(mtime: float) -> list[dict]:
    return json.loads(FACILITIES.read_text())["items"]


def facilities() -> list[dict]:
    return _facilities(FACILITIES.stat().st_mtime) if FACILITIES.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cities", "facilities"])
    ap.add_argument("file", nargs="?")
    a = ap.parse_args()
    if a.cmd == "cities":
        c = build_cities()
        from collections import Counter
        print(f"{len(c)} городов; по областям: {Counter(x['region'] for x in c).most_common()}")
    else:
        f = build_facilities(a.file)
        from collections import Counter
        print(f"{len(f)} объектов; услуги {Counter(s for x in f for s in x['services'])}; категории {Counter(x['cat'] for x in f)}")


if __name__ == "__main__":
    main()
