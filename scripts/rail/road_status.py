"""
Closed and restricted sections of the republican roads right now, and storm warnings by region: what the
road operator's public map shows (КазАвтоЖол, https://ru.qaj.kz/maps/ — «Оперативная информация об
ограничениях и закрытых автомобильных дорогах», «Штормовые предупреждения (Казгидромет)»). The map has
no published API: this makes the same two requests its page makes, once per run (the collector: hourly),
and keeps a history of closures, from which closure risk by road and month can be counted later.

    data/roads/status.json             closures now (type, reason, geometry), storm warnings, when checked
    data/roads/closures_history.json   every closure seen: first / last seen, type, reasons, place

Closure type (the map's legend): 1 all vehicles, 2 trucks with a trailer or semi-trailer, 3 diesel vehicles
and buses, 4 passenger cars, 5 speed limited.

    python road_status.py          # fetch, write, print
    python road_status.py --show   # print the last status, no request
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "data" / "roads" / "status.json"
HISTORY = ROOT / "data" / "roads" / "closures_history.json"
API = "https://geoportal.kaztoll.kz/adm-layers/features"
SOURCE = "https://ru.qaj.kz/maps/"
# the request the map page itself sends (first 1000 features; closed sections come first)
CLOSED_BODY = {"attributes": [], "criteria": "", "criteriaParam": [], "layerId": 447,
               "layerName": "worklyrs.closed_roads_weather", "limit": 1000, "offset": 0, "orderByColumn": "end_date"}
UA = {"User-Agent": "Mozilla/5.0 (compatible; freight-planner/1.0)", "Content-Type": "application/json"}
ALMATY = timezone(timedelta(hours=5))
TYPES = {1: "закрыто для всех", 2: "закрыто для фур с прицепом", 3: "закрыто для дизельных машин и автобусов",
         4: "закрыто для легковых", 5: "снижена скорость"}
TRUCK_TYPES = {1, 2, 3}                 # a loaded truck may not pass
STALE_H = 6                             # older than this the status is shown with its time, not as "now"
R = 6378137.0


def _get(url: str, body: dict | None = None):
    req = urllib.request.Request(url, headers=UA, data=json.dumps(body).encode() if body else None)
    return json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace"))


def wkt_lines(wkt: str) -> list[list[tuple[float, float]]]:
    """Lines / rings of a WKT geometry in web-mercator metres -> lists of (lat, lon)."""
    out = []
    for part in re.findall(r"\(([^()]+)\)", wkt or ""):
        line = []
        for p in part.split(","):
            q = p.split()
            if len(q) >= 2:
                x, y = float(q[0]), float(q[1])
                line.append((math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2), math.degrees(x / R)))
        if len(line) >= 2:
            out.append(line)
    return out


def simplify(line: list, tol_km: float) -> list:
    """Douglas-Peucker in km (equirectangular), iterative."""
    if len(line) < 3:
        return [(round(a, 5), round(b, 5)) for a, b in line]
    k = math.cos(math.radians(line[0][0])) * 111.32
    P = [(b * k, a * 110.57) for a, b in line]
    keep, stack = {0, len(line) - 1}, [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        (x1, y1), (x2, y2) = P[i], P[j]
        L = math.hypot(x2 - x1, y2 - y1) or 1e-9
        best, bi = 0.0, None
        for m in range(i + 1, j):
            x, y = P[m]
            d = abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / L if L > 1e-9 else math.hypot(x - x1, y - y1)
            if d > best:
                best, bi = d, m
        if best > tol_km and bi is not None:
            keep.add(bi)
            stack += [(i, bi), (bi, j)]
    return [(round(line[i][0], 5), round(line[i][1], 5)) for i in sorted(keep)]


def _reasons(x) -> list[str]:
    """Reason names from the layer's jsonb field ({'value': '[{"nameRu": …}]'})."""
    try:
        v = x.get("value") if isinstance(x, dict) else x
        v = json.loads(v) if isinstance(v, str) else (v or [])
        return [r.get("nameRu") or r.get("nameKz") or r.get("nameEn") or r.get("code", "") for r in v if isinstance(r, dict)]
    except (ValueError, AttributeError):
        return []


def _local(ts: str | None) -> str | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(ALMATY).isoformat(timespec="minutes")
    except ValueError:
        return ts


def parse_closures(features: list) -> list[dict]:
    out = []
    for f in features:
        a = f.get("attributes", {})
        try:
            code = int(a.get("closed") or 0)
        except (TypeError, ValueError):
            continue
        if code not in TYPES:
            continue
        name = re.sub(r"\s+", " ", (a.get("name_ru") or a.get("name_kz") or "")).strip(" .")
        out.append({"id": str(a.get("gid")), "code": code, "type": TYPES[code], "name": name,
                    "reasons": _reasons(a.get("reasons")), "message": re.sub(r"\s+", " ", a.get("message_ru") or "").strip(),
                    "since": _local(a.get("start_date")), "until": _local(a.get("end_date")),
                    "lines": [simplify(x, 0.2) for x in wkt_lines(a.get("geom_wkt"))]})
    return out


def parse_storm(features: list) -> list[dict]:
    out = []
    for f in features:
        ms = f.get("messages") or []
        ms = json.loads(ms) if isinstance(ms, str) else ms
        poly = [simplify(x, 2.0) for x in wkt_lines(f.get("geom"))]
        for m in ms:
            text = re.sub(r"\s+", " ", m.get("message_ru") or "").strip()
            if text:
                out.append({"region_id": str(f.get("rid")), "text": text, "start": (m.get("start_date") or "")[:10],
                            "end": (m.get("end_date") or "")[:10], "poly": poly})
    return out


def _write(path: Path, text: str) -> None:
    """Whole or not at all: the site reads these files while the collector (or the site itself) writes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def run() -> dict:
    """One fetch -> status.json, and the history of closures updated."""
    now = datetime.now(ALMATY).isoformat(timespec="minutes")
    layer = _get(f"{API}/attrtable", CLOSED_BODY).get("features", [])
    storm = _get(f"{API}/gismeteo").get("features", [])
    st = {"checked": now, "source": SOURCE, "closures": parse_closures(layer), "storm": parse_storm(storm)}
    _write(STATUS, json.dumps(st, ensure_ascii=False))
    hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else {}
    seen = set()
    for c in st["closures"]:
        k = f"{c['id']}@{c['since'] or 'open'}"
        seen.add(k)
        h = hist.setdefault(k, {x: c[x] for x in ("id", "code", "type", "name", "reasons", "message", "since")} | {"first_seen": now})
        h.update(last_seen=now, open=True, code=c["code"], type=c["type"])
    for k, h in hist.items():
        if k not in seen and h.get("open"):
            h["open"] = False
    _write(HISTORY, json.dumps(hist, ensure_ascii=False, indent=0))
    return st


def load() -> dict | None:
    """The last status, or None if there is none yet."""
    try:
        return json.loads(STATUS.read_text())
    except (FileNotFoundError, ValueError):
        return None


def age_h(st: dict) -> float:
    return (datetime.now(ALMATY) - datetime.fromisoformat(st["checked"])).total_seconds() / 3600


def _xy(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.c_[np.radians(lon) * 6371.0 * math.cos(math.radians(48)), np.radians(lat) * 6371.0]


def dense(line: list, step_km: float = 0.5) -> np.ndarray:
    """Points every <= step_km along a polyline of (lat, lon), as an (n, 2) array."""
    out = [line[0]]
    for (a, b), (c, d) in zip(line, line[1:]):
        L = math.hypot((c - a) * 110.57, (d - b) * 111.32 * math.cos(math.radians(a)))
        for s in range(1, int(L // step_km) + 1):
            t = s * step_km / L
            out.append((a + (c - a) * t, b + (d - b) * t))
        out.append((c, d))
    return np.array(out)


def on_route(path: dict, lines: list, buf_km: float = 1.0, min_km: float = 1.0) -> dict | None:
    """Where a set of lines (closure, toll section) runs along the route: km of the route within buf_km of
    them, in runs of at least min_km, and the km from the start where the first run begins."""
    from scipy.spatial import cKDTree
    pts = [dense(x) for x in lines if len(x) >= 2]
    if not pts or len(path["lat"]) < 2:
        return None
    pts = np.concatenate(pts)
    tree = cKDTree(_xy(pts[:, 0], pts[:, 1]))
    d, _ = tree.query(_xy(path["lat"], path["lon"]), distance_upper_bound=buf_km)
    near = np.isfinite(d)
    cum = path["cum_km"]
    runs, start = [], None
    for i, v in enumerate(near):
        if v and start is None:
            start = i
        if start is not None and (not v or i == len(near) - 1):
            j = i if v else i - 1
            if cum[j] - cum[start] >= min_km:
                runs.append((start, j))
            start = None
    if not runs:
        return None
    return {"km": float(sum(cum[j] - cum[i] for i, j in runs)), "from_km": float(cum[runs[0][0]]), "runs": runs}


def route_closures(path: dict, st: dict | None) -> list[dict]:
    """Closures lying on the route: what they are, how many km of the route, km from the start."""
    out = []
    for c in (st or {}).get("closures", []):
        hit = on_route(path, c["lines"], min_km=0.3) if c["lines"] else None
        if hit:
            out.append({**{k: c[k] for k in ("id", "code", "type", "name", "reasons", "message", "since", "lines")},
                        "km": round(hit["km"], 1), "from_km": round(hit["from_km"]), "stops_truck": c["code"] in TRUCK_TYPES})
    return sorted(out, key=lambda c: c["from_km"])


def _inside(lat: np.ndarray, lon: np.ndarray, ring: list) -> np.ndarray:
    """Ray casting for many points against one ring."""
    r = np.asarray(ring, float)
    a_lat, a_lon = r[:, 0], r[:, 1]
    b_lat, b_lon = np.roll(a_lat, -1), np.roll(a_lon, -1)
    hit = np.zeros(len(lat), bool)
    for al, ao, bl, bo in zip(a_lat, a_lon, b_lat, b_lon):
        cross = (al > lat) != (bl > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = ao + (lat - al) / (bl - al) * (bo - ao)
        hit ^= cross & (lon < x)
    return hit


def route_storm(path: dict, st: dict | None, first: date, last: date) -> list[dict]:
    """Storm warnings valid on some day of the trip (first..last) for regions the route crosses."""
    if not st:
        return []
    step = max(1, len(path["lat"]) // 300)
    lat, lon = np.asarray(path["lat"])[::step], np.asarray(path["lon"])[::step]
    out = []
    for w in st.get("storm", []):
        try:
            s, e = date.fromisoformat(w["start"]), date.fromisoformat(w["end"])
        except ValueError:
            continue
        # a warning dated D is about day D+1 in its text («26 декабря …» is published on the 25th)
        if e < first or s > last:
            continue
        if any(_inside(lat, lon, ring).any() for ring in w["poly"] if len(ring) >= 3):
            out.append({k: w[k] for k in ("region_id", "text", "start", "end")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    st = load() if a.show else run()
    if not st:
        print("нет данных: python road_status.py")
        return
    print(f"{st['checked']}: закрыто/ограничено {len(st['closures'])}, штормовых предупреждений {len(st['storm'])}")
    for c in st["closures"]:
        print(f"  [{c['type']}] {c['name'][:80]} — {', '.join(c['reasons']) or '—'}; с {c['since']}")


if __name__ == "__main__":
    main()
