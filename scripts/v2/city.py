"""
The city the V2 pipeline runs for: env CITY (default "almaty").

Only what cannot come from data lives here: the bounding box of the road download and the point
the weather is read for. Everything else that differs per city sits in that city's own data folder
(OSM roads, graph, tile list, pixel map — the container mounts the city's data/ at /app/data) and
its own database (PG_DB), so the code is the same for every city. Kazakhstan has had one time zone
(UTC+5) since 01.03.2024 and has one holiday calendar, so those stay shared.

    CITY=astana python download_osm_roads.py   # -> data/osm/astana_roads.geojson
"""
from __future__ import annotations

import os

CITIES = {
    # bbox = (lat_min, lon_min, lat_max, lon_max); centre = weather point / map reference latitude
    "almaty": {"name": "Алматы", "bbox": (43.17, 76.82, 43.38, 77.07), "centre": (43.25, 76.92)},
    # Astana: both banks of the Ishim, from the airport (south) to the northern districts
    "astana": {"name": "Астана", "bbox": (51.02, 71.22, 51.26, 71.64), "centre": (51.13, 71.43)},
}

CITY = os.environ.get("CITY", "almaty").strip().lower()
if CITY not in CITIES:
    raise SystemExit(f"unknown CITY={CITY!r}; known: {', '.join(CITIES)}")
NAME = CITIES[CITY]["name"]
BBOX = CITIES[CITY]["bbox"]
CENTRE = CITIES[CITY]["centre"]
ROADS_FILE = f"{CITY}_roads.geojson"     # in data/osm (Almaty's has always been almaty_roads.geojson)
