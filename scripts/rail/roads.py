"""
Road network of Kazakhstan for trucks (motorway / trunk / primary / secondary from the same Geofabrik
extract as network.py): the fastest truck route between two points, the numbered roads of republican
significance it runs on (OSM ref = the official index: KAZ01 … KAZ23 main roads, KZ05-03 … branches;
register data/roads/republican_roads.csv), its length and driving time.

Truck speed of a segment = the class average (BASE_KMH, under the legal limit for trucks over 3.5 t),
slower on links, unpaved surface and in towns, never above the posted limit. Toll sections come from the
operator's own geometry (toll.py), not from OSM's incomplete toll=yes.

    python roads.py build                 # pbf -> data/rail/raw/roads.npz (once, ~2 min)
    python roads.py route 43.24 76.95 51.13 71.43
    python roads.py network               # km of every republican road in OSM vs the official length
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from network import PBF, RAW, _hav, _xy

ROOT = Path(__file__).resolve().parents[2]
ROADS = RAW / "roads.npz"
REGISTER = ROOT / "data" / "roads" / "republican_roads.csv"
CLASSES = {"motorway", "trunk", "primary", "secondary"}
# traffic rules of Kazakhstan, 10.3: trucks over 3.5 t outside towns 90 km/h on motorways, 70 on other roads;
# in towns 50 since 23.11.2025. The averages below stay under them.
BASE_KMH = {"motorway": 82, "trunk": 65, "primary": 60, "secondary": 50}
WIDE_TRUNK_KMH = 68                  # trunk with 4+ lanes (category I): steadier, limit 70
LINK_KMH, UNPAVED_KMH, TOWN_KMH = 40, 40, 42
CLOSED_H = 1e5                       # "hours" of a closed segment: used only when there is no other way
UNPAVED = {"unpaved", "gravel", "fine_gravel", "dirt", "earth", "ground", "sand", "compacted", "mud", "pebblestone",
           "grass", "clay"}
LATIN = str.maketrans("АВСЕКМНОРТХУ", "ABCEKMHOPTXY")      # OSM refs mix Cyrillic look-alikes: КАZ01, KАZ01
REPUBLICAN = re.compile(r"^(KAZ\d{2}|KZ\d{2}-\d{2})$")


def norm_ref(ref: str) -> str:
    """The republican index in an OSM ref ('КАZ01; М-36' -> 'KAZ01'), '' if the road is not republican."""
    for x in re.split(r"[;,]", ref or ""):
        x = x.strip().upper().translate(LATIN).replace(" ", "")
        x = re.sub(r"^KAZ-?(\d)$", r"KAZ0\1", x)
        if REPUBLICAN.match(x):
            return x
    return ""


def truck_kmh(tags) -> int:
    """Average speed of a loaded truck on a way, from its OSM tags."""
    h = tags.get("highway", "")
    link, h = h.endswith("_link"), h.replace("_link", "")
    v = BASE_KMH.get(h, 45)
    lanes = int(m.group()) if (m := re.match(r"\d+", tags.get("lanes") or "")) else 0
    if h == "trunk" and (lanes >= 4 or (lanes >= 2 and tags.get("oneway") == "yes")):
        v = WIDE_TRUNK_KMH
    posted = int(m.group()) if (m := re.match(r"\d+", tags.get("maxspeed") or "")) else 0
    if posted:
        v = min(v, min(posted, TOWN_KMH) if posted <= 60 else posted)      # a posted 60 or less = a town
    if link:
        v = min(v, LINK_KMH)
    if (tags.get("surface") or "") in UNPAVED:
        v = min(v, UNPAVED_KMH)
    return int(max(10, round(v)))


def build() -> None:
    import osmium
    t = time.time()
    names, ways = {"": 0}, []
    for o in osmium.FileProcessor(str(PBF), osmium.osm.WAY).with_filter(osmium.filter.KeyFilter("highway")):
        h = o.tags.get("highway", "")
        if h.replace("_link", "") not in CLASSES:
            continue
        tags = {k: o.tags.get(k) for k in ("highway", "lanes", "oneway", "maxspeed", "surface", "junction")}
        one = tags["oneway"] in ("yes", "1", "-1") or h.startswith("motorway") or tags["junction"] == "roundabout"
        ref = norm_ref(o.tags.get("ref", "")) or norm_ref(o.tags.get("nat_ref", ""))
        ways.append(([n.ref for n in o.nodes], names.setdefault(ref, len(names)), truck_kmh(tags), one))
    need = {n for w, *_ in ways for n in w}
    print(f"{len(ways)} ways, {len(need)} nodes to locate ({time.time() - t:.0f} s)", flush=True)
    coords = {}
    for o in osmium.FileProcessor(str(PBF), osmium.osm.NODE):
        if o.id in need:
            coords[o.id] = (o.location.lat, o.location.lon)
    ids, src, dst, ref, kmh, oneway = {}, [], [], [], [], []
    for w, r, v, one in ways:
        w = [n for n in w if n in coords]
        for a, b in zip(w, w[1:]):
            src.append(ids.setdefault(a, len(ids)))
            dst.append(ids.setdefault(b, len(ids)))
            ref.append(r), kmh.append(v), oneway.append(bool(one))
    lat, lon = np.empty(len(ids), np.float32), np.empty(len(ids), np.float32)
    for osm, i in ids.items():
        lat[i], lon[i] = coords[osm]
    np.savez_compressed(ROADS, lat=lat, lon=lon, src=np.asarray(src, np.int32), dst=np.asarray(dst, np.int32),
                        ref=np.asarray(ref, np.int16), kmh=np.asarray(kmh, np.uint8), oneway=np.asarray(oneway, bool),
                        refs=np.asarray(list(names), dtype="U8"))
    print(f"{len(ids)} nodes, {len(src)} segments, {len(names) - 1} republican refs -> {ROADS} in {time.time() - t:.0f} s")


@lru_cache(maxsize=1)
def register() -> dict[str, dict]:
    """Official list of roads of republican significance: index -> name, length (km), kind, region."""
    if not REGISTER.exists():
        return {}
    return {r["index"]: {"name": r["name"], "length_km": float(r["length_km"].replace(",", ".")), "kind": r["kind"],
                         "region": r["region"]}
            for r in csv.DictReader((x for x in open(REGISTER, encoding="utf-8") if not x.startswith("#")), delimiter=";")}


class Roads:
    def __init__(self):
        d = np.load(ROADS)
        self.lat, self.lon = d["lat"].astype(float), d["lon"].astype(float)
        src, dst = d["src"], d["dst"]
        self.refs = d["refs"]
        self.seg_ref, self.seg_kmh, self.seg_oneway = d["ref"], d["kmh"].astype(float), d["oneway"]
        self.seg_km = _hav(self.lat[src], self.lon[src], self.lat[dst], self.lon[dst])
        self.seg_src, self.seg_dst = src, dst
        n = len(self.lat)
        hours = self.seg_km / self.seg_kmh
        # both directions; of parallel segments between the same two nodes the fastest one
        a, b = np.r_[src, dst].astype(np.int64), np.r_[dst, src].astype(np.int64)
        h, idx = np.r_[hours, hours], np.r_[np.arange(len(src)), np.arange(len(src))]
        o = np.lexsort((h, b, a))
        a, b, h, idx = a[o], b[o], h[o], idx[o]
        keep = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])] & (a != b)
        a, b, h, idx = a[keep], b[keep], h[keep], idx[keep]
        self.g = csr_matrix((np.maximum(h, 1e-7), (a, b)), shape=(n, n))
        self.gi = csr_matrix((idx + 1, (a, b)), shape=(n, n))                 # segment number + 1
        _, lab = connected_components(self.g, directed=False)
        self.keep = np.where(lab == np.bincount(lab).argmax())[0]
        self.tree = cKDTree(_xy(self.lat[self.keep], self.lon[self.keep]))

    def snap(self, lat: float, lon: float) -> tuple[int, float]:
        d, k = self.tree.query(_xy([lat], [lon])[0])
        return int(self.keep[k]), float(d)

    def closed_segments(self, lines: list) -> np.ndarray:
        """Segments a closure shuts (its lines of (lat, lon) on the operator's map run ~0.1 km off the OSM ones):
        both carriageways of the road it follows — the numbered road with the most km within 1 km of it — and
        unnumbered pieces right beside it. A road that only crosses the closed one stays open."""
        from road_status import dense
        pts = [dense(x, 0.3) for x in lines if len(x) >= 2]
        if not pts:
            return np.zeros(0, int)
        pts = np.concatenate(pts)
        d, _ = cKDTree(_xy(pts[:, 0], pts[:, 1])).query(_xy(self.lat, self.lon), distance_upper_bound=1.0)
        far = np.maximum(d[self.seg_src], d[self.seg_dst])
        plain = self.refs[self.seg_ref] == ""
        near = np.isfinite(far) & ~plain
        km = np.bincount(self.seg_ref[near], weights=self.seg_km[near], minlength=len(self.refs))
        return np.where((near & (self.seg_ref == km.argmax())) | (plain & (far <= 0.15)))[0]

    def path(self, lat1, lon1, lat2, lon2, closed: np.ndarray | None = None) -> dict:
        """Fastest truck route: node coordinates, km / speed / republican road of each segment, km and hours
        from the start at each node, and the roads it runs on in order of travel. `closed` = segments it may
        not use (closed_segments)."""
        a, da = self.snap(lat1, lon1)
        b, db = self.snap(lat2, lon2)
        g = self.g
        if closed is not None and len(closed):
            g = self.g.copy()                    # g and gi are built from the same pairs: their data align
            g.data[np.isin(self.gi.data - 1, closed)] = CLOSED_H
        dist, pred = dijkstra(g, indices=a, return_predecessors=True)
        if not dist[b] < CLOSED_H:
            raise ValueError("нет пути по дорогам между этими точками")
        nodes, cur = [b], b
        while cur != a and pred[cur] >= 0:
            cur = int(pred[cur])
            nodes.append(cur)
        nodes.reverse()
        seg = np.array([int(self.gi[i, j]) - 1 for i, j in zip(nodes, nodes[1:])], dtype=int)
        km, kmh = self.seg_km[seg], self.seg_kmh[seg]
        ref = self.refs[self.seg_ref[seg]] if len(seg) else np.array([], dtype="U8")
        access = 1.3 * (da + db)                 # to the first main road: straight line x1.3 at 40 km/h
        return {"lat": self.lat[nodes], "lon": self.lon[nodes], "seg_km": km, "seg_kmh": kmh, "seg_ref": ref,
                "cum_km": np.r_[0.0, np.cumsum(km)],
                "cum_h": np.r_[0.0, np.cumsum(km / kmh)] if len(seg) else np.zeros(1),
                "km": round(float(km.sum() + access), 1), "hours": round(float((km / kmh).sum() + access / 40), 2),
                "snap_km": round(da + db, 1), "straight_km": round(float(_hav(lat1, lon1, lat2, lon2)), 1),
                "roads": roads_used(ref, km)}

    def km(self, lat1, lon1, lat2, lon2) -> dict:
        p = self.path(lat1, lon1, lat2, lon2)
        return {k: p[k] for k in ("km", "hours", "snap_km", "straight_km", "roads")}


def roads_used(ref: np.ndarray, km: np.ndarray) -> list[dict]:
    """Republican roads of a route in order of travel with km on each; other roads as one last row."""
    reg = register()
    order, tot = [], {}
    for r, k in zip(ref, km):
        if r not in tot:
            order.append(r)
        tot[r] = tot.get(r, 0.0) + float(k)
    out = [{"ref": r, "name": reg.get(r, {}).get("name", ""), "km": round(tot[r], 1), "republican": True}
           for r in order if r and tot[r] >= 1]
    other = tot.get("", 0.0) + sum(tot[r] for r in order if r and tot[r] < 1)
    if other >= 1:
        out.append({"ref": "", "name": "дороги областного и местного значения, улицы", "km": round(other, 1), "republican": False})
    return out


@lru_cache(maxsize=1)
def roads() -> Roads:
    if not ROADS.exists():
        build()
    return Roads()


def network_table() -> list[dict]:
    """Every road of the register with its OSM length (a divided road is two one-way lines in OSM: its
    one-way segments count half)."""
    r = roads()
    ref = r.refs[r.seg_ref]
    rows = []
    for idx, info in register().items():
        m = ref == idx
        km = float(r.seg_km[m].sum() - r.seg_km[m & r.seg_oneway].sum() / 2)
        rows.append({"index": idx, **info, "osm_km": round(km)})
    return rows


def chain(src, dst) -> list[list[int]]:
    """Segments of a sub-network joined into polylines: walks from junctions / dead ends, then the loops left."""
    adj: dict[int, list] = {}
    for k, (a, b) in enumerate(zip(src.tolist(), dst.tolist())):
        adj.setdefault(a, []).append((b, k))
        adj.setdefault(b, []).append((a, k))
    used, out = set(), []
    for a in [n for n, e in adj.items() if len(e) != 2] + list(adj):
        for b, k in adj[a]:
            if k in used:
                continue
            line, prev, cur = [a, b], k, b
            used.add(k)
            while len(adj[cur]) == 2:
                nxt = next(((n, e) for n, e in adj[cur] if e not in used), None)
                if nxt is None:
                    break
                cur, prev = nxt
                used.add(prev)
                line.append(cur)
            out.append(line)
    return out


@lru_cache(maxsize=1)
def network_features(tol_km: float = 0.4) -> list[dict]:
    """Every republican road as GeoJSON (simplified), for the country map."""
    from road_status import simplify
    r = roads()
    ref = r.refs[r.seg_ref]
    out = []
    for idx, info in register().items():
        m = np.where(ref == idx)[0]
        if not len(m):
            continue
        lines = [simplify([(r.lat[i], r.lon[i]) for i in ch], tol_km) for ch in chain(r.seg_src[m], r.seg_dst[m])]
        out.append({"type": "Feature", "properties": {"index": idx, **info},
                    "geometry": {"type": "MultiLineString", "coordinates": [[[round(lo, 4), round(la, 4)] for la, lo in x] for x in lines]}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "route", "network"])
    ap.add_argument("coords", nargs="*", type=float)
    a = ap.parse_args()
    t = time.time()
    if a.cmd == "build":
        build()
    elif a.cmd == "network":
        rows = network_table()
        for x in rows:
            print(f"{x['index']:8} офиц. {x['length_km']:7.0f} км  OSM {x['osm_km']:6} км  {x['name'][:80]}")
        have = [x for x in rows if x["osm_km"] >= 0.6 * x["length_km"]]
        print(f"{len(have)} of {len(rows)} roads are in OSM with at least 60% of their length ({time.time() - t:.1f} s)")
    else:
        r = roads()
        p = r.km(*a.coords)
        print(f"{p['km']} км, {p['hours']} ч за рулём (подъезд {p['snap_km']} км), {time.time() - t:.1f} с")
        for x in p["roads"]:
            print(f"  {x['ref'] or '—':8} {x['km']:7.1f} км  {x['name'][:90]}")


if __name__ == "__main__":
    main()
