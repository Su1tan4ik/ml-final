"""
Intercity road network of Kazakhstan (motorway / trunk / primary / secondary from the same Geofabrik
extract as network.py) for the truck option of the freight calculator: road distance between two points
and how much of it is a toll road (OSM toll=yes: the KazAvtoZhol paid sections).

    python roads.py build                 # pbf -> data/rail/raw/roads.npz (once, ~1 min)
    python roads.py km 43.24 76.95 51.15 71.43
"""
from __future__ import annotations

import argparse
import time
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from network import PBF, RAW, _hav, _xy

ROADS = RAW / "roads.npz"
CLASSES = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link",
           "secondary_link"}


def build() -> None:
    import osmium
    t = time.time()
    ways = [([n.ref for n in o.nodes], o.tags.get("toll") == "yes")
            for o in osmium.FileProcessor(str(PBF), osmium.osm.WAY).with_filter(osmium.filter.KeyFilter("highway"))
            if o.tags.get("highway") in CLASSES]
    need = {n for w, _ in ways for n in w}
    coords = {o.id: (o.location.lat, o.location.lon)
              for o in osmium.FileProcessor(str(PBF), osmium.osm.NODE) if o.id in need}
    ids, src, dst, toll = {}, [], [], []
    for w, paid in ways:
        w = [n for n in w if n in coords]
        for a, b in zip(w, w[1:]):
            src.append(ids.setdefault(a, len(ids)))
            dst.append(ids.setdefault(b, len(ids)))
            toll.append(paid)
    lat = np.empty(len(ids))
    lon = np.empty(len(ids))
    for osm, i in ids.items():
        lat[i], lon[i] = coords[osm]
    src, dst = np.asarray(src), np.asarray(dst)
    np.savez_compressed(ROADS, lat=lat, lon=lon, src=src, dst=dst, toll=np.asarray(toll, bool))
    print(f"{len(ways)} road ways, {len(ids)} nodes, {len(src)} segments ({int(np.sum(toll))} toll) -> {ROADS} "
          f"in {time.time() - t:.0f} s")


class Roads:
    def __init__(self):
        d = np.load(ROADS)
        self.lat, self.lon, src, dst = d["lat"], d["lon"], d["src"], d["dst"]
        toll = d["toll"] if "toll" in d.files else np.zeros(len(src), bool)   # older roads.npz: no toll flag
        km = _hav(self.lat[src], self.lon[src], self.lat[dst], self.lon[dst])
        n = len(self.lat)
        self.g = coo_matrix((np.r_[km, km], (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
        self.toll = {(int(a), int(b)) for a, b, t in zip(src, dst, toll) if t}
        self.toll |= {(b, a) for a, b in self.toll}
        _, lab = connected_components(self.g, directed=False)
        keep = np.where(lab == np.bincount(lab).argmax())[0]
        self.keep = keep
        self.tree = cKDTree(_xy(self.lat[keep], self.lon[keep]))

    def snap(self, lat: float, lon: float) -> tuple[int, float]:
        d, k = self.tree.query(_xy([lat], [lon])[0])
        return int(self.keep[k]), float(d)

    def path(self, lat1, lon1, lat2, lon2) -> dict:
        """Shortest road route: node coordinates along it, km and OSM toll flag of each segment, km from
        the start at each node. The calculator lays the toll sections OSM does not know yet, the regions
        of the spring limits and the city exits on it."""
        a, da = self.snap(lat1, lon1)
        b, db = self.snap(lat2, lon2)
        dist, pred = dijkstra(self.g, indices=a, return_predecessors=True)
        if not np.isfinite(dist[b]):
            raise ValueError("нет пути по дорогам между этими точками")
        nodes, cur = [b], b
        while cur != a and pred[cur] >= 0:
            cur = int(pred[cur])
            nodes.append(cur)
        nodes.reverse()
        seg_km = np.array([float(self.g[i, j]) for i, j in zip(nodes, nodes[1:])])
        seg_toll = np.array([(int(i), int(j)) in self.toll for i, j in zip(nodes, nodes[1:])], bool)
        return {"lat": self.lat[nodes], "lon": self.lon[nodes], "seg_km": seg_km, "seg_toll": seg_toll,
                "cum_km": np.r_[0.0, np.cumsum(seg_km)],
                # the access to the main roads (city streets are not in the graph) counted as straight line x1.3
                "km": round(float(dist[b] + 1.3 * (da + db)), 1), "snap_km": round(da + db, 1),
                "straight_km": round(float(_hav(lat1, lon1, lat2, lon2)), 1)}

    def km(self, lat1, lon1, lat2, lon2) -> dict:
        p = self.path(lat1, lon1, lat2, lon2)
        return {"km": p["km"], "snap_km": p["snap_km"], "toll_km": round(float(p["seg_km"][p["seg_toll"]].sum()), 1),
                "straight_km": p["straight_km"]}


@lru_cache(maxsize=1)
def roads() -> Roads:
    if not ROADS.exists():
        build()
    return Roads()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "km"])
    ap.add_argument("coords", nargs="*", type=float)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
        return
    t = time.time()
    print(roads().km(*a.coords), f"({time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
