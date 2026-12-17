"""
Offline checks of the freight calculator (no DB, no network, no OSM extract: a synthetic road route
through the ends of the 2026 toll sections stands in for the road graph):
  1. the register (data/rail/rules.json) is complete and applied by date: MRP, KTZ tariff steps with their
     exemptions (food, containers), the employer pension contribution, plans only in the scenario, spring
     windows by group of regions, the Almaty ban area, days off of drafts only in the scenario
  2. driver hours, unloading after days off (New Year 2027 with the moved 4 January), departures under the
     daytime ban
  3. toll sections OSM does not know are laid on the route; the spring axle limit halves the truck load
     (not for food); a warehouse inside the Almaty ban area makes a heavy truck leave at 22:00
  4. a whole plan, the day-by-day scan and the timeline of rule changes on the synthetic route

    cd scripts/rail && python test_rail.py
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np

import calculator as C
import rules as R
from network import _hav

ALMATY_1, ASTANA_1 = (43.3414, 76.9492), (51.1959, 71.41)
KURTY, BURYL, KARAGANDA = (43.888, 76.331), (44.940, 74.017), (49.806, 73.085)


def synthetic_geometry() -> dict:
    """Almaty-1 -> Kurty -> Burylbaytal -> Karaganda -> Astana-1 as a dense polyline (no OSM toll flags)."""
    pts = [ALMATY_1, KURTY, BURYL, KARAGANDA, ASTANA_1]
    lat, lon = [], []
    for (a1, o1), (a2, o2) in zip(pts, pts[1:]):
        n = 200
        lat += list(np.linspace(a1, a2, n, endpoint=False))
        lon += list(np.linspace(o1, o2, n, endpoint=False))
    lat, lon = np.array(lat + [pts[-1][0]]), np.array(lon + [pts[-1][1]])
    seg = _hav(lat[:-1], lon[:-1], lat[1:], lon[1:])
    road = {"lat": lat, "lon": lon, "seg_km": seg, "seg_toll": np.zeros(len(seg), bool),
            "cum_km": np.r_[0.0, np.cumsum(seg)], "km": round(float(seg.sum()), 1), "snap_km": 0.0, "straight_km": 0.0}
    return {"rail": {"km": 1305.0, "electrified_share": 0.9, "path": [ALMATY_1, ASTANA_1]},
            "sa": ("Алматы-1", *ALMATY_1), "sb": ("Астана-1", *ASTANA_1), "road": road,
            "bands": sorted({R.band(a, o) for a, o in zip(lat, lon)}),
            "road_path": [(float(a), float(o)) for a, o in zip(lat[::50], lon[::50])]}


def test_register():
    rs = R.load()
    assert len(rs) >= 15 and len({r["id"] for r in rs}) == len(rs), "ids must be unique"
    kinds = {"mrp", "toll_section", "toll_factor", "rail", "opvr", "holiday_pay", "drive_limits", "axle_limit",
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
    # rail over New Year: accepted 30.12, 4 days on the way -> 03.01 (Sun), unloaded 05.01 after the moved day off
    g = synthetic_geometry()
    w = [o for o in C._rail_options(g, 120, date(2026, 12, 30), "general", "weekdays", False, False)
         if o["rail_kind"] == "wagon"][0]
    assert w["arrive"] == "2027-01-03" and w["done"].startswith("2027-01-05") and w["wait_days"] == 1 and w["days"] == 7
    assert w["parts"]["wait"] == 2 * C.RAIL_IDLE_DAY["wagon"]
    print("ok: driver hours, unloading after days off (New Year 2027), night departures under the ban, rail timeline")


def test_tolls_spring_ban():
    g = synthetic_geometry()
    before = C.tolls(g, date(2026, 7, 1))
    assert before["heavy_mrp"] == 0 and before["sections"] == []
    t = C.tolls(g, date(2026, 12, 17))
    ids = {s["id"] for s in t["sections"]}
    assert ids == {"toll-karaganda-burylbaytal", "toll-burylbaytal-kurty"}, ids
    kb = [s for s in t["sections"] if s["id"] == "toll-burylbaytal-kurty"][0]
    assert abs(kb["km"] - 80) < 0.1                                   # 80 paid km of the ~220 between the towns
    span = [s for s in t["sections"] if s["id"] == "toll-karaganda-burylbaytal"][0]["km"]
    want = 29343 / 4325 / 645.64 * span + C.TOLL_HEAVY_MRP_KM * 80     # span is rounded to 0.1 km in the answer
    assert abs(t["heavy_mrp"] - want) < 1e-3, (t["heavy_mrp"], want)
    # spring: a heavy truck takes half the load (more trucks); food is exempt; the 5 t truck is not heavy
    spring, _ = C._truck_options(g, 40, date(2027, 4, 6), "general", "weekdays", False, None, False, None, None)
    food, _ = C._truck_options(g, 40, date(2027, 4, 6), "food", "weekdays", False, None, False, None, None)
    fura = lambda opts: [o for o in opts if o["truck"] == "Фура (20 т)"][0]   # noqa: E731
    assert fura(spring)["units"] == 4 and fura(spring)["spring"] and fura(food)["units"] == 2
    # the Almaty daytime ban: warehouse in the centre -> the heavy truck leaves at 22:00, the small one in the day
    legs = {"origin": {"city": "almaty", "km": 15.0, "free_min": 20.0, "point": [43.25, 76.93], "path_idx": 5,
                       "profile": {"weekday": [30.0] * 24, "saturday": [25.0] * 24, "sunday": [22.0] * 24}}}
    opts, _ = C._truck_options(g, 12, date(2026, 12, 22), "general", "weekdays", False, legs, False, None, None)
    by = {o["truck"]: o for o in opts}
    assert by["Фура (20 т)"]["depart"].endswith("T22:00") and by["Фура (20 т)"]["ban"] == ["almaty-truck-ban"]
    assert not by["Малотоннажный (до 5 т)"]["ban"] and int(by["Малотоннажный (до 5 т)"]["depart"][11:13]) < 22
    print("ok: 2026 toll sections laid on the route (80 of ~220 km), spring halves heavy loads (not food), night start under the ban")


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
        assert {r["id"] for r in p["rules"]} >= {"toll-karaganda-burylbaytal", "ktz-mzhs-2026", "driver-hours"}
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


if __name__ == "__main__":
    test_register()
    test_rules_by_date()
    test_trip_mechanics()
    test_tolls_spring_ban()
    test_leg_minutes()
    test_plan_days_timeline()
