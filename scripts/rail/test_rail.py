"""
Offline checks of the freight calculator (no DB, no network, no OSM extract: a synthetic road route along the
operator's own geometry of the 2026 toll sections stands in for the road graph):
  1. the register (data/rail/rules.json) is complete and applied by date: MRP, KTZ tariff steps with their
     exemptions (food, containers), the employer pension contribution, plans only in the scenario, spring
     windows by group of regions, the Almaty ban area, days off of drafts only in the scenario
  2. driver hours, unloading after days off (New Year 2027 with the moved 4 January), departures under the
     daytime ban, the rail delivery period of order 612
  3. the official road register (111 roads, 24 910.91 km), OSM road numbers and truck speeds; all 28 toll
     sections, their dates and rates; the spring axle limit halves the truck load (not for food); a warehouse
     inside the Almaty ban area makes a heavy truck leave at 22:00; where the driver sleeps
  4. closures and storm warnings laid on a route, the way round a shut road, weather risk thresholds
  5. a whole plan, the day-by-day scan and the timeline of rule changes on the synthetic route
  6. draft laws: topics by title, the ministries' lists read to the end (a draft published late sits deep in them),
     a portal that hangs or is down, drafts older than a year dropped
  7. with the OSM graphs present (data/rail/raw): a city wins over a station of the same name

    cd scripts/rail && python test_rail.py
"""
from __future__ import annotations

import contextlib
import gzip
import io
from datetime import date, datetime, time, timedelta

import numpy as np

import calculator as C
import laws as L
import road_status as RS
import roads as RD
import route_weather as W
import rules as R
import toll as T
from network import RAW, _hav

ALMATY_1, ASTANA_1 = (43.3414, 76.9492), (51.1959, 71.41)
KURTY, BURYL, KARAGANDA = (43.888, 76.331), (44.940, 74.017), (49.806, 73.085)


def toll_line(gid: int) -> list:
    """The operator's geometry of a section, drawn from its southern end."""
    ln = next(x for x in T.sections() if x["id"] == gid)["lines"][0]
    return ln if ln[0][0] < ln[-1][0] else ln[::-1]


def synthetic_geometry() -> dict:
    """Almaty-1 -> Kurty -> Burylbaytal -> Karaganda -> Astana-1 along the drawn toll sections 2757 and 2756."""
    pts = [ALMATY_1] + toll_line(2757) + toll_line(2756) + [ASTANA_1]
    lat, lon = [], []
    for (a1, o1), (a2, o2) in zip(pts, pts[1:]):
        n = max(2, int(_hav(a1, o1, a2, o2) / 5))
        lat += list(np.linspace(a1, a2, n, endpoint=False))
        lon += list(np.linspace(o1, o2, n, endpoint=False))
    lat, lon = np.array(lat + [pts[-1][0]]), np.array(lon + [pts[-1][1]])
    seg = _hav(lat[:-1], lon[:-1], lat[1:], lon[1:])
    hours = np.r_[0.0, np.cumsum(seg / 68)]
    road = {"lat": lat, "lon": lon, "seg_km": seg, "cum_km": np.r_[0.0, np.cumsum(seg)], "cum_h": hours,
            "km": round(float(seg.sum()), 1), "hours": round(float(hours[-1]), 2), "snap_km": 0.0, "straight_km": 0.0,
            "roads": [{"ref": "KAZ01", "name": "Астана – Караганда (с обходом) – Алматы", "km": 1000.0, "republican": True}]}
    bed = {"name": "Мотель", "lat": 47.0, "lon": 73.9, "cat": "B", "standard": True, "services": ["sleep", "parking"],
           "road": "", "km": "", "route_km": 540, "drive_h": 8.0}
    st = type("S", (), {"name": "Алматы-1"})()
    return {"rail": {"km": 1305.0, "electrified_share": 0.9, "path": [ALMATY_1, ASTANA_1]},
            "sa": ("Алматы", *ALMATY_1), "sb": ("Астана", *ASTANA_1), "road": road, "beds": [bed],
            "from": {"label": "Алматы", "station": st, "station_km": 0.0}, "to": {"label": "Астана", "station": st, "station_km": 0.0},
            "bands": sorted({R.band(a, o) for a, o in zip(lat, lon)}),
            "road_path": [(float(a), float(o)) for a, o in zip(lat[::50], lon[::50])]}


def test_register():
    rs = R.load()
    assert len(rs) >= 15 and len({r["id"] for r in rs}) == len(rs), "ids must be unique"
    kinds = {"mrp", "toll_factor", "rail", "opvr", "holiday_pay", "drive_limits", "axle_limit",
             "city_ban", "holidays", "info"}
    for r in rs:
        assert r["status"] in R.STATUS_RU, r["id"]
        assert r["effect"]["kind"] in kinds, r["id"]
        assert r.get("source") and r.get("url") and r.get("checked"), f"{r['id']}: every entry needs its source"
        date.fromisoformat(r["date"])
    print(f"ok: register — {len(rs)} entries, each with a status, an effect and a source")


def test_rules_by_date():
    assert R.mrp(date(2026, 12, 31)) == 4325 and R.mrp(date(2027, 1, 1)) == 4693
    assert abs(R.rail_factor(date(2026, 9, 20), "wagon", "general") - 1.0) < 1e-9
    mzhs = 0.55 * 1.24 + 0.45
    assert abs(R.rail_factor(date(2026, 10, 1), "wagon", "general") - mzhs) < 1e-9
    now = 0.55 * 1.24 + 0.30 * 1.235 + 0.15 * 1.235
    assert abs(R.rail_factor(date(2026, 12, 17), "wagon", "general") - now) < 1e-9
    # containers: no locomotive-traction increase; socially important food: no increase at all
    assert abs(R.rail_factor(date(2026, 12, 17), "container", "general") - (0.55 * 1.24 + 0.30 + 0.15 * 1.235)) < 1e-9
    assert abs(R.rail_factor(date(2026, 12, 17), "wagon", "food") - 1.0) < 1e-9
    assert R.rail_factor(date(2027, 6, 1), "wagon", "general") == R.rail_factor(date(2026, 12, 17), "wagon", "general")
    assert R.rail_factor(date(2028, 1, 1), "wagon", "general") > R.rail_factor(date(2027, 12, 31), "wagon", "general")
    assert abs(R.payroll_factor(date(2027, 1, 1)) - 1.045 / 1.035) < 1e-12 and R.payroll_factor(date(2026, 6, 1)) == 1.0
    # the toll plan (+50% for trucks) is a plan: only in the scenario
    assert R.toll_factor(date(2027, 2, 1)) == 1.0 and R.toll_factor(date(2027, 2, 1), scenario=True) == 1.5
    # spring limits: every year, by group of regions
    assert {x["band"] for x in R.axle_limits(date(2027, 4, 10))} == {"north"}
    assert {x["band"] for x in R.axle_limits(date(2027, 3, 25))} == {"north", "south"}
    assert R.axle_limits(date(2027, 5, 2)) == [] and R.axle_limits(date(2026, 12, 17)) == []
    assert R.band(*KARAGANDA) == "north" and R.band(*KURTY) == "south" and R.band(47.1, 51.9) == "south"   # Atyrau
    ban = R.city_bans(date(2026, 12, 17))[0]
    assert R.inside(43.25, 76.93, ban["polygon"]) and not R.inside(*ALMATY_1, ban["polygon"])
    assert R.city_bans(date(2026, 7, 1)) == []                        # from 25.07.2026
    assert R.extra_holidays() == set() and date(2027, 7, 5) in R.extra_holidays(scenario=True)
    print("ok: rules by date — MRP 2027, KTZ steps and exemptions, OPVR, plans only in the scenario, spring windows, ban area")


def test_trip_mechanics():
    lim = R.drive_limits(date(2027, 1, 12))
    t0 = datetime(2027, 1, 12, 11, 0)
    end, iv, _ = C._drive(t0, 17.1, lim, 1, (0.0, 0.0))
    # 4.5 h + 45 min + 4.5 h, 11 h rest, 4.5 h + 45 min + 3.6 h
    assert abs((end - datetime(2027, 1, 13, 16, 36)).total_seconds()) < 60, end
    assert abs(sum((b - a).total_seconds() for a, b in iv) / 3600 - 17.1) < 1e-6
    end2, _, _ = C._drive(t0, 17.1, lim, 2, (0.0, 0.0))
    assert abs((end2 - (t0 + timedelta(hours=17.1))).total_seconds()) < 60         # two drivers: no rest stop
    # unloading: Friday evening -> Monday; New Year 2027: 1 Jan Fri, weekend, 4 Jan moved day off -> 5 Jan
    assert C._unload_start(datetime(2026, 12, 18, 17, 0), "weekdays", False) == datetime(2026, 12, 21, 9)
    assert C._unload_start(datetime(2026, 12, 31, 15, 0), "weekdays", False) == datetime(2026, 12, 31, 15)
    assert C._unload_start(datetime(2026, 12, 31, 16, 30), "weekdays", False) == datetime(2027, 1, 5, 9)
    assert C._unload_start(datetime(2026, 12, 31, 16, 30), "daily", False) == datetime(2027, 1, 1, 9)
    assert C._unload_start(datetime(2027, 1, 2, 3, 0), "24/7", False) == datetime(2027, 1, 2, 3)
    # departures: after a 2-hour loading in working hours; under the daytime ban only at night
    deps = C._departures(date(2026, 12, 22), "weekdays", False, False, None)
    assert deps[0].time() == time(11) and deps[-1].time() == time(18)
    assert [d.hour for d in C._departures(date(2026, 12, 22), "weekdays", False, True, None)] == [22]
    assert {d.hour for d in C._departures(date(2026, 12, 22), "24/7", False, True, None)} == {0, 1, 2, 3, 4, 5, 6, 22, 23}
    assert C._departures(date(2026, 12, 19), "weekdays", False, False, None)[0].date() == date(2026, 12, 21)
    # rail, order 612: ceil(1305 / 330) = 4 days + 2 for the stations, from the end of the acceptance day
    g = synthetic_geometry()
    wagon = lambda d: next(o for o in C._rail_options(g, 120, d, "general", "weekdays", False, False) if o["rail_kind"] == "wagon")   # noqa: E731
    w = wagon(date(2026, 12, 30))                                            # 30.12 + 6 = 05.01, the first working day
    assert w["done"].startswith("2027-01-05") and w["wait_days"] == 0 and w["days"] == 7
    w = wagon(date(2026, 12, 21))                                            # + 6 = Sunday 27.12 -> Monday
    assert w["done"].startswith("2026-12-28") and w["wait_days"] == 1 and w["parts"]["wait"] == 2 * C.RAIL_IDLE_DAY["wagon"]
    c = next(o for o in C._rail_options(g, 24, date(2026, 12, 21), "general", "24/7", False, False) if o["rail_kind"] == "container")
    assert c["days"] == 1 + 8 + 2 + 2                                         # 8 days at 180 km, 2 to gather over 1 000 km, 2 stations
    print("ok: driver hours, unloading after days off (New Year 2027), night departures under the ban, rail period of order 612")


def test_road_register_and_speeds():
    reg = RD.register()
    main = [r for r in reg.values() if r["kind"] == "main"]
    assert len(reg) == 111 and len(main) == 23
    assert abs(sum(r["length_km"] for r in reg.values()) - 24910.91) < 0.01, "the register must add up to the official total"
    assert RD.norm_ref("КАZ01;М-36") == "KAZ01" and RD.norm_ref("KZ05-03") == "KZ05-03" and RD.norm_ref("КХ-12") == ""
    way = lambda **t: RD.truck_kmh(t)   # noqa: E731
    assert way(highway="motorway") <= 90 and way(highway="trunk") <= 70 and way(highway="primary") <= 70
    assert way(highway="trunk", maxspeed="60") <= 50 and way(highway="secondary", surface="gravel") <= 40
    assert way(highway="trunk", maxspeed="40") == 40
    print("ok: official register of 111 republican roads (24 910.91 km), OSM numbers, truck speeds under the legal limits")


def test_tolls_spring_ban():
    ss = T.sections()
    assert len(ss) == 28 and abs(sum(x["km"] for x in ss) - 6376) < 1       # the Ministry states 6 379.59 km
    g = synthetic_geometry()
    before = T.route_sections(g["road"], "2026-07-01")
    assert not {2756, 2757} & {h["id"] for h in before}                     # both paid from 10.07.2026
    hits = {h["id"]: h for h in T.route_sections(g["road"], "2026-12-17")}
    assert abs(hits[2757]["km"] - 80) < 0.1                                  # 80 paid km of the ~220 between the towns
    assert 600 < hits[2756]["km"] <= 645.7
    # a truck > 15 t on the whole Karaganda - Burylbaytal pays its published tariff
    full = {**hits[2756], "km": 645.64}
    assert abs(T.cost_mrp([full], 20) * 4325 - 29343) < 1
    assert T.rate_mrp_km(hits[2757]["_s"], 5) < T.rate_mrp_km(hits[2757]["_s"], 10) < T.rate_mrp_km(hits[2757]["_s"], 20)
    # spring: a heavy truck takes half the load (more trucks); food is exempt; the 5 t truck is not heavy
    fura = lambda opts: [o for o in opts if o["truck"] == "Фура (20 т)"][0]   # noqa: E731
    spring, _ = C._truck_options(g, 40, date(2027, 4, 6), "general", "weekdays", False, None, False, None, None)
    food, _ = C._truck_options(g, 40, date(2027, 4, 6), "food", "weekdays", False, None, False, None, None)
    assert fura(spring)["units"] == 4 and fura(spring)["spring"] and fura(food)["units"] == 2
    # one driver sleeps after 9 driving hours at the motel 1 hour before; two drivers do not stop
    st = fura(food)["stops"]
    assert st and st[0]["bed"]["name"] == "Мотель" and st[0]["bed"]["route_km"] == 540
    assert not next(o for o in food if o["truck"].startswith("Фура") and o["drivers"] == 2)["stops"]
    # the Almaty daytime ban: warehouse in the centre -> the heavy truck leaves at 22:00, the small one in the day
    legs = {"origin": {"city": "almaty", "km": 15.0, "free_min": 20.0, "point": [43.25, 76.93], "path_idx": 5,
                       "profile": {"weekday": [30.0] * 24, "saturday": [25.0] * 24, "sunday": [22.0] * 24}}}
    opts, _ = C._truck_options(g, 12, date(2026, 12, 22), "general", "weekdays", False, legs, False, None, None)
    by = {o["truck"]: o for o in opts}
    assert by["Фура (20 т)"]["depart"].endswith("T22:00") and by["Фура (20 т)"]["ban"] == ["almaty-truck-ban"]
    assert not by["Малотоннажный (до 5 т)"]["ban"] and int(by["Малотоннажный (до 5 т)"]["depart"][11:13]) < 22
    print("ok: 28 toll sections with dates and rates, spring halves heavy loads (not food), night stop, night start under the ban")


def test_road_status_and_weather():
    g = synthetic_geometry()
    line = toll_line(2756)[20:40]
    wkt = "MULTILINESTRING((" + ",".join(f"{np.radians(o) * RS.R} {np.log(np.tan(np.pi / 4 + np.radians(a) / 2)) * RS.R}" for a, o in line) + "))"
    feat = {"attributes": {"gid": 7, "closed": "1", "name_ru": "км. 700-760", "message_ru": "закрыто", "start_date": "2026-12-25T07:00:00.000+00:00",
                           "reasons": {"type": "jsonb", "value": '[{"code": "BLIZZARD", "nameRu": "Метель"}]'}, "geom_wkt": wkt}}
    cl = RS.parse_closures([feat, {"attributes": {"closed": "0"}}])
    assert len(cl) == 1 and cl[0]["reasons"] == ["Метель"] and cl[0]["since"] == "2026-12-25T12:00+05:00"
    on = RS.route_closures(g["road"], {"closures": cl})
    assert len(on) == 1 and on[0]["stops_truck"] and on[0]["km"] > 10
    away = {"closures": [{**cl[0], "lines": [[(52.0, 60.0), (52.5, 61.0)]]}]}
    assert RS.route_closures(g["road"], away) == []
    box = [(46.0, 73.0), (46.0, 75.0), (48.0, 75.0), (48.0, 73.0)]            # around Balkhash
    st = {"storm": [{"region_id": "1", "text": "метель", "start": "2026-12-24", "end": "2026-12-25", "poly": [box]}]}
    assert RS.route_storm(g["road"], st, date(2026, 12, 25), date(2026, 12, 26)) and not RS.route_storm(g["road"], st, date(2026, 12, 27), date(2026, 12, 28))
    # weather: blizzard is high; night fog is not a risk, a whole foggy day is (first days only); frost
    day = lambda **k: {**{"weather_code": [0] * 24, "snowfall": [0.0] * 24, "rain": [0.0] * 24, "wind_gusts_10m": [5.0] * 24,   # noqa: E731
                          "temperature_2m": [-10.0] * 24, "snow_depth": [0.1] * 24, "visibility": [20000.0] * 24}, **k}
    assert W.risk(day())[0] == 0 and W.risk(day(wind_gusts_10m=[19.0] * 24))[0] == 2
    assert W.risk(day(visibility=[200.0] * 6 + [20000.0] * 18))[0] == 0 and W.risk(day(visibility=[200.0] * 24))[0] == 1
    assert W.risk(day(visibility=[200.0] * 24), ahead=9)[0] == 0 and W.risk(day(temperature_2m=[-33.0] * 24))[0] == 1
    print("ok: closures and storm warnings on a route, weather risk thresholds")


def test_way_round():
    # a graph of two roads between A and B: KAZ01 (100 km, two carriageways) and KAZ02 (~140 km), which crosses KAZ01's start
    import tempfile
    from pathlib import Path
    k = np.linspace(0, 1, 51)
    north = np.where(k < 0.5, 48 + k, 49 - k)                                       # KAZ02 bends to the north
    lat = np.r_[np.full(51, 48.0), np.full(49, 48.0003), north[1:-1]]
    lon = np.r_[70 + k * 1.35, (70 + k * 1.35)[1:-1], (70 + k * 1.35)[1:-1]]
    one, two, three = np.arange(51), np.r_[0, 51:100, 50], np.r_[0, 100:149, 50]
    src, dst = np.r_[one[:-1], two[:-1], three[:-1]], np.r_[one[1:], two[1:], three[1:]]
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "roads.npz"
        np.savez(f, lat=lat, lon=lon, src=src, dst=dst, ref=np.repeat([1, 1, 2], 50), kmh=np.full(150, 60), oneway=np.repeat([True, True, False], 50),
                 refs=np.array(["", "KAZ01", "KAZ02"]))
        real, RD.ROADS = RD.ROADS, f
        try:
            r = RD.Roads()
        finally:
            RD.ROADS = real
    A, B = (48.0, 70.0), (48.0, 71.35)
    assert np.array_equal(r.g.indices, r.gi.indices) and np.array_equal(r.g.indptr, r.gi.indptr)
    shut = r.closed_segments([[(48.001, 70.4), (48.001, 70.9)]])
    assert set(r.refs[r.seg_ref[shut]]) == {"KAZ01"} and (shut < 50).any() and (shut >= 50).any()     # both carriageways
    p, q = r.path(*A, *B), r.path(*A, *B, closed=shut)
    assert [x["ref"] for x in p["roads"]] == ["KAZ01"] and [x["ref"] for x in q["roads"]] == ["KAZ02"] and q["km"] > p["km"] + 20
    both = np.unique(np.r_[shut, r.closed_segments([[(48.3, 70.4), (48.5, 70.675)]])])
    try:
        r.path(*A, *B, closed=both)
        raise AssertionError("a route through a closed road")
    except ValueError:
        pass
    # the plan: round the closure when there is a way, "closed" and not the fastest when there is none, and for an order on a
    # Saturday the closure is judged by Monday, when the truck leaves
    g = synthetic_geometry()
    line = toll_line(2756)[20:40]
    c = {"id": "7", "code": 1, "type": "закрыто для всех", "name": "км. 700-760", "reasons": ["Метель"], "message": "", "since": "2026-12-28T07:00+05:00",
         "lines": [line], "km": 60.0, "from_km": 480, "stops_truck": True}
    round_ = {**g, "road": {**g["road"], "km": g["road"]["km"] + 90, "hours": g["road"]["hours"] + 1.5,
                            "roads": [{"ref": "KAZ03", "name": "", "km": 1300.0, "republican": True}]}}
    road = {"today": "2026-12-28", "checked": "2026-12-28T09:00+05:00", "closures": [c], "storm": [], "weather": {"days": []}}
    real = C.geometry
    C.geometry = lambda a, b: g
    try:
        p0 = C.plan("Алматы", "Астана", 40, "2026-12-29", road={**road, "closures": []})
        p1 = C.plan("Алматы", "Астана", 40, "2026-12-29", road={**road, "detour": round_})
        p2 = C.plan("Алматы", "Астана", 40, "2026-12-29", road=road)
        p3 = C.plan("Алматы", "Астана", 40, "2026-12-26", road={**road, "today": "2026-12-25"})
        usual = C.days("Алматы", "Астана", 40, date(2026, 12, 29), 7)
        ds = C.days("Алматы", "Астана", 40, date(2026, 12, 29), 7, now=(round_, None, date(2026, 12, 30)))
    finally:
        C.geometry = real
    truck = lambda p: next(o for o in p["options"] if o.get("truck") == "Фура (20 т)")                    # noqa: E731
    assert p0["detour"] is None and truck(p0).get("road_risk") is None
    assert p1["detour"]["km"] == 90 and truck(p1)["km"] == truck(p0)["km"] + 90 and truck(p1)["cost"][1] > truck(p0)["cost"][1]
    assert truck(p1).get("road_risk") is None and any("в объезд по KAZ03: +90 км, +1,5 ч" in n for n in p1["notes"])
    assert all(o.get("road_risk") == "closed" for o in p2["options"] if o["kind"] == "truck") and p2["fastest"].startswith("ЖД")
    assert p2["notes"][0].startswith("Сейчас на маршруте закрыто для всех") and "Объезда по основным дорогам нет" in p2["notes"][1]
    assert truck(p3)["depart"].startswith("2026-12-28") and truck(p3).get("road_risk") is None and "К выезду 28.12" in p3["notes"][0]
    assert ds[0]["options"]["Фура (20 т)"]["cost"] == truck(p1)["cost"][1] > usual[0]["options"]["Фура (20 т)"]["cost"]
    assert ds[1] != usual[1] and ds[2:] == usual[2:]                           # loading from 31.12 on: the usual road again
    print("ok: the way round a shut road, no way round -> the truck is not offered as the fastest, a weekend order is judged by its departure")


def test_leg_minutes():
    leg = C.Leg({"city": "almaty", "km": 10, "free_min": 12, "point": [43.25, 76.93], "path_idx": 0,
                 "start": "2026-12-17T05:00:00", "hourly": [20.0 + k % 24 for k in range(48)],
                 "profile": {"weekday": [30.0] * 24, "saturday": [25.0] * 24, "sunday": [15.0] * 24}})
    assert leg.minutes(datetime(2026, 12, 17, 6, 30)) == 21.0                 # inside the forecast window
    assert leg.minutes(datetime(2026, 12, 22, 9)) == 30.0                     # weekday profile
    assert leg.minutes(datetime(2027, 1, 7, 9)) == 15.0                       # 7 January is a holiday = Sunday
    assert C.Leg({"city": "x", "km": 1, "free_min": 9, "point": [0, 0], "path_idx": 0}).minutes(datetime(2027, 1, 7, 9)) == 9
    print("ok: city leg time — forecast window, weekday / holiday profile, free flow without data")


def test_plan_days_timeline():
    g = synthetic_geometry()
    real = C.geometry
    C.geometry = lambda a, b: g
    try:
        p = C.plan("Алматы-1", "Астана-1", 120, "2026-12-30")
        assert p["date"] == "2026-12-30" and p["options"] and p["cheapest"] and p["fastest"]
        assert any("Праздники в пути" in n for n in p["notes"]) and any("Простой" in n for n in p["notes"])
        assert {r["id"] for r in p["rules"]} >= {"ktz-mzhs-2026", "driver-hours", "rail-norms-612"}
        assert {t["id"] for t in p["toll_sections"]} == {2756, 2757} and p["roads"][0]["ref"] == "KAZ01"
        fri = C.plan("Алматы-1", "Астана-1", 120, "2026-12-25")             # a Friday: the truck arrives on Saturday
        fura = next(o for o in fri["options"] if o.get("truck") == "Фура (20 т)")
        assert fura["idle_days"] >= 1 and fura["parts"]["wait"] > 0 and fura["done"].startswith("2026-12-28")
        ds = C.days("Алматы-1", "Астана-1", 120, date(2026, 12, 18), 21)
        assert len(ds) == 21 and all("ЖД, повагонно" in d["options"] for d in ds)
        assert next(d for d in ds if d["date"] == "2027-01-01")["holiday"]
        tl = C.timeline("Алматы-1", "Астана-1", 120, date(2026, 12, 17), 18)
        step = next(s for s in tl["changes"] if s["date"] == "2027-01-01")
        assert step["delta"]["Фура (20 т)"] > 0 and step["delta"]["ЖД, повагонно"] == 0
        assert step["delta_scenario"]["Фура (20 т)"] > step["delta"]["Фура (20 т)"]       # + the toll plan
        spring = next(s for s in tl["changes"] if s["date"] == "2027-03-01")
        assert spring["delta"]["Фура (20 т)"] > 0 and spring["delta"]["ЖД, повагонно"] == 0
        assert next(s for s in tl["changes"] if s["date"] == "2028-01-01")["delta"]["ЖД, повагонно"] > 0
    finally:
        C.geometry = real
    print("ok: plan on a date (holidays, waiting, rules), 3 weeks of days, timeline: 2027 MRP/OPVR, spring, KTZ 2028")


def test_draft_laws():
    yes = {"О внесении изменений в приказ «Об утверждении предельных цен на розничную реализацию нефтепродуктов»": "топливо",
           "«Об использовании автомобильной дороги Караганда – Балхаш на платной основе»": "платные дороги",
           "Проект приказа о внесении изменений в Правила перевозок грузов железнодорожным транспортом": "железная дорога",
           "Проект Закона Республики Казахстан «О республиканском бюджете на 2028–2030 годы»": "МРП",
           "О внесении изменений в постановление «Об утверждении ставок акцизов на бензин, дизельное топливо, газохол»": "топливо",
           "О приостановлении приказов «Правила перевозок пассажиров и багажа автомобильным транспортом» и «Правила "
           "перевозок грузов автомобильным транспортом»": "перевозки грузов",
           "Об утверждении перечня товаров, по которым оформляют сопроводительные накладные на товары": "перевозки грузов",
           "О переносе дней отдыха в 2027 году": "выходные дни"}
    no = ("О районном бюджете на 2027–2029 годы", "Об оказании социальной поддержки на приобретение топлива и бензина",
          "Об утверждении профессиональных стандартов в сфере железнодорожного транспорта",
          "Об утверждении цен на услуги учебных заведений Министерства внутренних дел, предоставляемые на платной основе",
          "О Протоколе к Соглашению относительно взимания платы за аэронавигационное обслуживание воздушных судов",
          "Правила перевозок пассажиров, багажа, грузобагажа и почтовых отправлений железнодорожным транспортом",
          "О внесении изменений в постановление «О реализации Закона «О республиканском бюджете на 2026–2028 годы»")
    assert all(topic in L.topics(t) for t, topic in yes.items()) and not any(L.topics(t) for t in no)

    now = datetime.now(L.ALMATY)
    day = lambda back: (now - timedelta(days=back)).strftime("%d/%m/%Y")   # noqa: E731
    card = lambda i, title, back, until=0: (                               # noqa: E731
        f'<a class="t" href="/npa/view?id={i}">{title}</a><p>Тип НПА: <b>Приказ</b></p><p>Дата создания: <b>{day(back)}</b></p>'
        f'<p>Публичное обсуждение до: <b>{day(until)}</b></p><a href="/npa/view?id={i}">Подробнее</a>')
    grain = "О внесении изменений в Правила перевозок грузов автомобильным транспортом"
    lists = {1: card(90, "Об утверждении профессиональных стандартов в сфере водного транспорта", 3),
             2: card(80, "О реализации пилотного проекта по аутентификации пассажиров", 20),
             3: card(70, grain, 0, -14) + card(60, "О порядке перевозки грузов в старых вагонах", 500),
             4: card(50, "О правилах перевозки грузов прошлых лет", 700)}
    asked = []
    real = L._opener, L._page, L.time.sleep, L.urllib.request.build_opener
    L._opener, L.time.sleep = (lambda: "session"), (lambda s: None)
    try:
        L._page = lambda op, q: asked.append(q["page"]) or lists.get(q["page"], "")
        drafts = L.fetch([{"governmentId": 814}], 10)
        assert asked == [1, 2, 3, 4], "stops at the first page with nothing of the last year"
        d = next(x for x in drafts if x["id"] == 70)
        assert (d["title"], d["type"], d["created"], d["deadline"]) == (grain, "Приказ", day(0), day(-14))
        rows, new = L.merge([], drafts, now)
        assert [x["id"] for x in rows] == [x["id"] for x in new] == [70], "published today, 3rd page; the 500-day-old one is dropped"
        known = {**rows[0], "deadline": day(5), "found_at": "2026-12-01 09:00"}
        stale = {"id": 1, "title": grain, "created": day(400), "found_at": now.strftime("%Y-%m-%d %H:%M")}
        rows, new = L.merge([known, stale], drafts, now)
        assert not new and [(x["id"], x["deadline"], x["found_at"]) for x in rows] == [(70, day(-14), "2026-12-01 09:00")]
        asked.clear()
        L._page = lambda op, q: asked.append(q)
        assert L.fetch([{"governmentId": i} for i in range(7)], 10) == [] and len(asked) == L.MAX_FAILS

        L._opener, L._page = real[:2]             # requests that hang, the very first one (language) included

        class Answer(io.BytesIO):
            headers = {"Content-Encoding": "gzip"}

        class Portal:
            def __init__(self, hangs):
                self.hangs, self.asked = hangs, 0

            def open(self, req, timeout):
                self.asked += 1
                if self.asked <= self.hangs:
                    raise TimeoutError
                return Answer(gzip.compress(lists[3].encode()))

        L.urllib.request.build_opener = lambda *a: portal
        with contextlib.redirect_stdout(io.StringIO()):
            portal = Portal(hangs=L.TRIES - 1)
            assert [x["id"] for x in L.fetch([{"governmentId": 814}], 1)] == [70, 60], "asked again, then read"
            portal = Portal(hangs=1000)
            assert L.fetch([{"governmentId": 814}], 10) == [] and portal.asked == L.TRIES, "down: no crash, no list requests"
    finally:
        L._opener, L._page, L.time.sleep, L.urllib.request.build_opener = real
    print("ok: draft laws — topics, the lists read to the end, a portal that hangs or is down, a year of history")


def test_places_with_graphs():
    if not (RAW / "roads.npz").exists() or not (RAW / "osm_rail.json").exists():
        print("skip: no OSM graphs in data/rail/raw (roads.py build, network.py fetch)")
        return
    a = C.resolve("Актау")
    assert a["city"]["region"].startswith("Мангистау") and a["lat"] < 45, "the city on the Caspian, not the station near Karaganda"
    assert C.resolve("Алматы")["station"].name == "Алматы-1" and C.resolve("Астана-1")["station"].name == "Астана-1"
    g = C.geometry("Алматы", "Астана")
    assert g["road"]["roads"][0]["republican"] and any(r["ref"] == "KAZ01" and r["km"] > 1000 for r in g["road"]["roads"])
    assert 1150 < g["road"]["km"] < 1260 and 15 < g["road"]["hours"] < 21
    print("ok: cities win over stations, Almaty - Astana runs on KAZ01")


if __name__ == "__main__":
    test_register()
    test_rules_by_date()
    test_trip_mechanics()
    test_road_register_and_speeds()
    test_tolls_spring_ban()
    test_road_status_and_weather()
    test_way_round()
    test_leg_minutes()
    test_plan_days_timeline()
    test_draft_laws()
    test_places_with_graphs()
