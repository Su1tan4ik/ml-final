"""
Kazakhstan railway network from OpenStreetMap, for the freight calculator: stations, shortest route,
its length and how much of it is electrified (the KTZ tariff differs for electric / diesel traction).

Data (downloaded once into data/rail/raw/, not in git):
  osm_rail.json      all railway=rail ways (main lines join through crossovers / yards) + node coordinates
  osm_stations.json  railway=station|halt nodes (name, uic_ref, esr:user)
The OSM length is the physical track length; the KTZ tariff distance (Тарифное руководство №4) can
differ by a few percent — the calculator says so.

    python network.py fetch                       # Geofabrik extract -> data/rail/raw/ (needs `osmium`)
    python network.py route "Алматы-1" "Астана-1"
    python network.py check                       # distances between big stations
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "rail" / "raw"
RAIL, STATIONS = RAW / "osm_rail.json", RAW / "osm_stations.json"
PBF = RAW / "kazakhstan-latest.osm.pbf"
PBF_URL = "https://download.geofabrik.de/asia/kazakhstan/kazakhstan-latest.osm.pbf"   # ~230 MB, updated daily
SNAP_KM = 3.0                     # a station farther than this from the main network is not served
STITCH_KM = 0.05                  # join a dead end to a track node this close (OSM ways that do not share a node)
R_EARTH = 6371.0088


def fetch() -> None:
    """Geofabrik extract of Kazakhstan -> rail ways + stations in Overpass-like JSON (the public
    Overpass servers time out on a country-wide query too often)."""
    import osmium
    RAW.mkdir(parents=True, exist_ok=True)
    if not PBF.exists():
        print(f"downloading {PBF_URL} ...")
        urllib.request.urlretrieve(PBF_URL, PBF)
    ways, stations = [], []
    for o in osmium.FileProcessor(str(PBF)).with_filter(osmium.filter.KeyFilter("railway")):
        if o.is_way() and o.tags.get("railway") == "rail":
            ways.append({"type": "way", "id": o.id, "nodes": [n.ref for n in o.nodes], "tags": dict(o.tags)})
        elif o.is_node() and o.tags.get("railway") in ("station", "halt"):
            stations.append({"type": "node", "id": o.id, "lat": o.location.lat, "lon": o.location.lon,
                             "tags": dict(o.tags)})
    need = {n for w in ways for n in w["nodes"]}
    nodes = [{"type": "node", "id": o.id, "lat": o.location.lat, "lon": o.location.lon}
             for o in osmium.FileProcessor(str(PBF), osmium.osm.NODE) if o.id in need]
    RAIL.write_text(json.dumps({"elements": ways + nodes}))
    STATIONS.write_text(json.dumps({"elements": stations}, ensure_ascii=False))
    print(f"{len(ways)} rail ways, {len(nodes)} nodes, {len(stations)} stations -> {RAW}")


def _xy(lat, lon):
    """Equirectangular km around Kazakhstan's middle latitude: fine for nearest-node search."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    return np.c_[np.radians(lon) * R_EARTH * math.cos(math.radians(48)), np.radians(lat) * R_EARTH]


def _hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


@dataclass
class Station:
    name: str
    lat: float
    lon: float
    node: int            # graph node index
    snap_km: float
    uic: str | None
    esr: str | None


class Network:
    def __init__(self):
        el = json.loads(RAIL.read_text())["elements"]
        coords = {e["id"]: (e["lat"], e["lon"]) for e in el if e["type"] == "node"}
        ids = {}
        src, dst, km, elec = [], [], [], []
        for w in (e for e in el if e["type"] == "way"):
            t = w.get("tags", {})
            e_flag = 1.0 if t.get("electrified", "no") not in ("no", "") else 0.0
            nodes = [n for n in w["nodes"] if n in coords]
            for a, b in zip(nodes, nodes[1:]):
                ia, ib = ids.setdefault(a, len(ids)), ids.setdefault(b, len(ids))
                src.append(ia), dst.append(ib), elec.append(e_flag)
                km.append(_hav(*coords[a], *coords[b]))
        n = len(ids)
        self.lat = np.empty(n)
        self.lon = np.empty(n)
        for osm, i in ids.items():
            self.lat[i], self.lon[i] = coords[osm]
        # stitch: OSM ways that meet without a shared node (a dead end a few metres from another
        # track) would split the network — e.g. Taraz-Shymkent, routes went round by 2 000 km
        deg = np.bincount(np.r_[src, dst], minlength=n)
        ends = np.where(deg == 1)[0]
        xy = _xy(self.lat, self.lon)
        tree = cKDTree(xy)
        stitched = 0
        linked = set(zip(src, dst)) | set(zip(dst, src))
        for i in ends:
            for j in tree.query_ball_point(xy[i], STITCH_KM):
                if j != i and (i, j) not in linked:
                    d = float(_hav(self.lat[i], self.lon[i], self.lat[j], self.lon[j]))
                    src.append(i), dst.append(j), km.append(max(d, 0.001)), elec.append(0.0)
                    stitched += 1
        self.stitched = stitched
        km = np.asarray(km, dtype=float)
        src, dst, elec = np.asarray(src), np.asarray(dst), np.asarray(elec)
        g = coo_matrix((np.r_[km, km], (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
        # largest connected part = the main network (drops isolated industrial bits)
        _, lab = connected_components(g, directed=False)
        main = np.bincount(lab).argmax()
        self.in_main = lab == main
        self.g = g
        self.edge_elec = {(int(a), int(b)): e for a, b, e in zip(src, dst, elec)}
        self.edge_elec.update({(int(b), int(a)): e for a, b, e in zip(src, dst, elec)})
        keep = np.where(self.in_main)[0]
        self.tree = cKDTree(_xy(self.lat[keep], self.lon[keep]))
        self.keep = keep
        self.stations = self._stations()

    def _stations(self) -> dict[str, Station]:
        out = {}
        for e in json.loads(STATIONS.read_text())["elements"]:
            t = e.get("tags", {})
            name = t.get("name:ru") or t.get("name")
            if not name:
                continue
            d, k = self.tree.query(_xy([e["lat"]], [e["lon"]])[0])
            if d > SNAP_KM:
                continue
            s = Station(name, e["lat"], e["lon"], int(self.keep[k]), float(d), t.get("uic_ref"), t.get("esr:user"))
            # a name can repeat (station + halt): keep the one closer to the track
            if name not in out or s.snap_km < out[name].snap_km:
                out[name] = s
        return out

    def find(self, name: str) -> Station:
        if name in self.stations:
            return self.stations[name]
        low = name.lower()
        hits = sorted((s for k, s in self.stations.items() if low in k.lower()), key=lambda s: len(s.name))
        if not hits:
            raise KeyError(f"станция не найдена: {name}")
        return hits[0]

    def route(self, a: str, b: str) -> dict:
        sa, sb = self.find(a), self.find(b)
        dist, pred = dijkstra(self.g, indices=sa.node, return_predecessors=True)
        km = float(dist[sb.node])
        if not np.isfinite(km):
            raise ValueError(f"нет пути {sa.name} -> {sb.name}")
        path, cur = [], sb.node
        while cur != sa.node and cur >= 0:
            path.append(cur)
            cur = pred[cur]
        path.append(sa.node)
        path.reverse()
        seg = np.array([self.g[i, j] for i, j in zip(path, path[1:])])
        el = np.array([self.edge_elec.get((int(i), int(j)), 0.0) for i, j in zip(path, path[1:])])
        return {"from": sa.name, "to": sb.name, "km": round(km, 1),
                "electrified_share": round(float((seg * el).sum() / seg.sum()), 3) if len(seg) else None,
                "straight_km": round(float(_hav(sa.lat, sa.lon, sb.lat, sb.lon)), 1),
                "path": [(round(float(self.lat[i]), 5), round(float(self.lon[i]), 5)) for i in path[::10]] +
                        [(round(float(self.lat[path[-1]]), 5), round(float(self.lon[path[-1]]), 5))]}


@lru_cache(maxsize=1)
def network() -> Network:
    return Network()


@lru_cache(maxsize=1)
def network_features(tol_km: float = 0.5, min_km: float = 5.0) -> list[dict]:
    """The rail network as GeoJSON for the country map: main lines (chains of at least min_km; yards and
    sidings are shorter), electrified or not."""
    from road_status import simplify
    from roads import chain
    n = network()
    el = n.edge_elec
    src, dst = [], []
    for (a, b), _ in el.items():
        if a < b and n.in_main[a]:
            src.append(a), dst.append(b)
    out = []
    for elec in (1.0, 0.0):
        k = [i for i, (a, b) in enumerate(zip(src, dst)) if el[(a, b)] == elec]
        lines, km = [], 0.0
        for ch in chain(np.asarray(src)[k], np.asarray(dst)[k]):
            L = float(sum(_hav(n.lat[a], n.lon[a], n.lat[b], n.lon[b]) for a, b in zip(ch, ch[1:])))
            if L >= min_km:
                lines.append([[round(lo, 4), round(la, 4)] for la, lo in simplify([(n.lat[i], n.lon[i]) for i in ch], tol_km)])
                km += L
        out.append({"type": "Feature", "properties": {"electrified": bool(elec), "km": round(km)},
                    "geometry": {"type": "MultiLineString", "coordinates": lines}})
    return out


CHECK = [("Алматы-1", "Астана-1"), ("Алматы-1", "Шымкент"), ("Алматы-1", "Достык"),
         ("Алматы-1", "Алтынколь"), ("Астана-1", "Караганды-Сорт"), ("Экибастуз-1", "Павлодар"),
         ("Актобе", "Атырау"), ("Шымкент", "Сарыагаш")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "route", "check", "find"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch()
        return
    t = time.time()
    net = network()
    print(f"graph: {net.g.shape[0]} nodes, main network {int(net.in_main.sum())}, stitched {net.stitched}; "
          f"{len(net.stations)} stations on it; built in {time.time() - t:.1f} s")
    if a.cmd == "find":
        q = a.args[0].lower()
        for s in sorted((s for k, s in net.stations.items() if q in k.lower()), key=lambda s: s.name)[:20]:
            print(f"  {s.name}  ({s.lat:.4f}, {s.lon:.4f}) snap {s.snap_km:.2f} km uic {s.uic} esr {s.esr}")
        return
    pairs = [tuple(a.args[:2])] if a.cmd == "route" else CHECK
    for x, y in pairs:
        try:
            r = net.route(x, y)
            print(f"  {r['from']} -> {r['to']}: {r['km']:.0f} km by rail (straight {r['straight_km']:.0f}, "
                  f"x{r['km'] / r['straight_km']:.2f}), electrified {r['electrified_share']:.0%}")
        except (KeyError, ValueError) as e:
            print(f"  {x} -> {y}: {e}")


if __name__ == "__main__":
    main()
