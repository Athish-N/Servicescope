"""A score that counts each fault once, and says so when it cannot be trusted."""
import copy
import json

import numpy as np
import pytest

from conftest import ROOT
from core import clearance, scoring
from test_times import REV, RULES, row, score, step

OUT = "assemblies/output/"


@pytest.fixture(scope="module")
def revs(analysed):
    return {r: analysed(*REV[r]) for r in "ABC"}


def report(run):
    return json.loads((run[1] / run[0]["files"]["score"]).read_text(encoding="utf-8"))


def product(parts, plans, edges=(), rules=RULES, **k):
    return scoring.score_assembly({"BASE": row("structure"), **parts}, plans, {"nodes": [], "edges": list(edges)}, rules, ["BASE"], {}, **k)


def way(*steps):
    return {"ok": True, "error": None, "steps": list(steps)}


# ------------------------------------------------------------------ many steps are work, not a hazard
def test_many_steps_give_a_warning_and_take_no_points():
    S = {f"S{i}": row("fastener", "screw") for i in range(20)}
    info = {"BAT": row("component", material="Li-ion"), "WIRE": row("fastener", "plug"), **S}
    plan = lambda k: {"BAT": way({**step("WIRE"), "plug": ["BAT"]}, *(step(n) for n in list(S)[:k]), step("BAT"))}
    far, near = (product(info, plan(k))["parts"]["BAT"] for k in (20, 3))
    assert far["safety"] == near["safety"] == "PASS" and not far["gate_triggered"]
    assert far["criteria"]["safety"]["score"] == 100
    limit = RULES["service_depth"]["warn_steps"]
    assert "22 steps" in far["service_depth"] and str(limit) in far["service_depth"] and near["service_depth"] is None


def test_a_connected_battery_still_trips_the_gate():
    info = {"BAT": row("component", material="Li-ion"), "FAN": row("component")}
    p = product(info, {"BAT": way(step("FAN"), step("BAT"))})["parts"]["BAT"]
    assert p["safety"] == "FAIL" and p["final_score"] <= RULES["safety"]["gate"]["cap"]
    assert {r["type"] for r in RULES["safety"]["rules"]} == {"energy_source_buried"}


def test_version_a_is_deep_but_not_unsafe(revs):
    a = next(c for c in revs["A"][0]["components"] if c["name"] == "BATTERY")
    assert a["safety"] == "PASS" and a["service_depth"] and a["band"] != scoring.FAILED
    assert "service depth" in (revs["A"][1] / revs["A"][0]["files"]["report"]).read_text(encoding="utf-8").lower()


# ------------------------------------------------------------------ each measurement feeds one criterion
def moved(a, b):
    return {c for c in a["criteria"] if a["criteria"][c]["score"] != b["criteria"][c]["score"]}


S = {f"S{i}": row("fastener", "screw") for i in range(6)}
TWO = [step("S0"), step("S1")]
BASIC = lambda **k: score(TWO, **{**S, **k})
ROOM = {"settings": {}, "by_component": {}, "unchecked": [], "opening": {}}
BLOCKED = {**ROOM, "fasteners": {"S0": {"shaft_status": "blocked", "shaft_limited_by": "X", "shaft_gap_mm": -1, "hand_status": "ok"}}}
FREE = {**ROOM, "fasteners": {"S0": {"shaft_status": "ok", "hand_status": "ok"}}}
CHANGES = {
    "covers and brackets that come off first": lambda: (BASIC(), score([step("LID"), *TWO], LID=row("structure"), **S)),
    "turns of the product, plugs, lids to unclip, parts to tilt": lambda: (BASIC(), score([step("S0", "-Z"), step("S1")], **S)),
    "kind, drive and size of the hardest fastener, number of tools": lambda: (BASIC(), BASIC(S0=row("fastener", "screw", drive="security"))),
    "other components that come off first": lambda: (BASIC(), score([step("FAN"), *TWO], FAN=row("component"), **S)),
    "seconds of work on the fasteners": lambda: (BASIC(), score([step(n) for n in S], **S)),
    "room for the hand around the part, room for driver and hand at each screw": lambda: (
        score(TWO, clearance=FREE, **S), score(TWO, clearance=BLOCKED, **S)),
    "parts it touches that stay in place": lambda: (
        score(TWO, edges=[("T", "BASE")], **S), score(TWO, edges=[("T", "BASE"), ("T", "WALL")], WALL=row("structure"), **S)),
}


@pytest.mark.parametrize("what", CHANGES)
def test_a_measurement_moves_only_its_own_criterion(what):
    a, b = CHANGES[what]()
    owner = next(r["criterion"] for r in scoring.FEEDS if what in r["measures"])
    assert moved(a, b) == {owner}


def test_plugs_lids_and_tilts_are_handling_only():
    for more in ({"unplug": ["W"]}, {"snap": ["X"]}, {"tilt": {"angle": 10}}):
        assert moved(BASIC(), score([{**step("S0"), **more}, step("S1")], W=row("other", "cable"), **S)) == {"step_count"}


def test_a_neighbour_in_the_way_is_not_counted_again_as_a_contact():
    edges = [("T", "BASE"), ("T", "LID"), ("T", "FAN")]
    p = score([step("LID"), step("FAN"), *TWO], edges=edges, LID=row("structure"), FAN=row("component"), **S)
    assert p["criteria"]["modularity"]["score"] == 100


def test_the_table_covers_every_criterion_once_and_is_shown(revs):
    assert sorted(r["criterion"] for r in scoring.FEEDS) == sorted(scoring.CRITERIA)
    assert "WHICH MEASUREMENT FEEDS WHICH CRITERION" in (revs["B"][1] / revs["B"][0]["files"]["report"]).read_text(encoding="utf-8")
    assert all(r["measures"] and r["not_here"] for r in scoring.FEEDS)


def test_the_whole_removal_time_is_still_reported():
    p = score([step("LID"), *TWO], LID=row("structure"), **S)
    m = p["metrics"]
    assert m["removal_s"] > m["fastener_s"] > 0 and m["scored_s"] == m["removal_s"]


# ------------------------------------------------------------------ room for the hand, not depth in mm
def wall(at, height, n=60):
    """Points of a square well of half width `at` and the given height above z = 0."""
    a, z = np.meshgrid(np.linspace(-at, at, n), np.linspace(0, height, n))
    a, z = a.ravel(), z.ravel()
    return np.vstack([np.column_stack(c) for c in ((a, 0 * a + at, z), (a, 0 * a - at, z), (0 * a + at, a, z), (0 * a - at, a, z))])


def room(at, height):
    box = np.array([[-5, -5, -10], [5, 5, 0.0]])
    return clearance.hand_room(box, 2, 1, [("WALL", wall(at, height))], RULES["ergonomics"])


def test_an_opening_as_wide_as_it_is_deep_costs_nothing():
    assert room(40, 30)["share"] == 1 and room(40, 75)["share"] == 1        # 80 mm wide
    assert room(70, 400)["share"] == 1                                      # an arm fits: 125 mm


def test_a_narrow_deep_well_costs_points_in_proportion():
    r = room(20, 100)                                                       # 40 mm wide, 100 mm deep
    assert r["share"] == pytest.approx(0.45, abs=0.06) and r["near"] == "WALL" and r["needed_mm"] == pytest.approx(100, abs=3)
    assert room(20, 200)["share"] < r["share"] < room(30, 100)["share"]


def test_the_same_shape_at_twice_the_size_scores_the_same():
    small, large = room(10, 50), clearance.hand_room(np.array([[-10, -10, -20], [10, 10, 0.0]]), 2, 1, [("WALL", wall(20, 100))], RULES["ergonomics"])
    assert small["share"] == pytest.approx(large["share"], abs=0.03)


def test_nothing_above_the_part_is_full_room():
    assert clearance.hand_room(np.array([[-5, -5, -10], [5, 5, 0.0]]), 2, 1, [], RULES["ergonomics"])["share"] == 1


def test_the_measure_names_its_source():
    text = next(b["basis"] for b in RULES["basis"] if b["path"] == "ergonomics")
    assert "MIL-STD-1472F" in text and "penalty_per_mm_depth" not in RULES["ergonomics"]


# ------------------------------------------------------------------ the time limit belongs to a product type
def test_the_time_limit_is_a_stated_setting(tmp_path):
    R = RULES["repair_time"]
    assert R["product_type"] in R["limits_s"] and "target_max_min" not in R
    five = {f"S{i}": row("fastener", "screw") for i in range(5)}
    steps = [step(n) for n in five]
    a = product({"T": row("component"), **five}, {"T": way(*steps, step("T"))})
    b = product({"T": row("component"), **five}, {"T": way(*steps, step("T"))}, time_limit=600)
    assert a["time_limit"]["seconds"] == R["limits_s"][R["product_type"]] and "assum" in a["time_limit"]["basis"].lower()
    assert b["time_limit"] == {"seconds": 600, "product_type": None, "basis": "entered by the user"}
    assert b["parts"]["T"]["criteria"]["repair_time"]["score"] > a["parts"]["T"]["criteria"]["repair_time"]["score"]
    for bad in (0, -5, float("nan"), "x"):
        with pytest.raises(ValueError):
            product({"T": row("component")}, {"T": way(step("T"))}, time_limit=bad)


def test_versions_with_different_limits_are_not_compared_silently(revs):
    from core.dashboard import build_dashboard
    a, b = report(revs["A"]), copy.deepcopy(report(revs["B"]))
    assert "different time limits" not in build_dashboard(a, b)
    b["time_limit"] = {"seconds": 600, "product_type": None, "basis": "entered by the user"}
    assert "different time limits" in build_dashboard(a, b)


# ------------------------------------------------------------------ a warning instead of a score nobody should trust
def test_missing_screws_give_a_warning_instead_of_a_rating(tmp_path):
    from test_audit import _missing
    from core.pipeline import run_pipeline
    s = run_pipeline(*_missing(tmp_path, "SCREW"))
    p = s["product"]
    assert p["band"] == scoring.UNRELIABLE and any("crew" in w for w in p["unreliable"]) and s["confidence"]["level"] == "Low"
    assert p["final_score"] is not None                                     # still there, but behind the warning


def test_good_input_has_no_such_warning(revs):
    assert all(not s["product"]["unreliable"] for s, _ in revs.values())


def test_a_product_outside_the_time_method_gets_the_warning():
    parts, plans = {"T": row("component"), "S": row("fastener", "screw")}, {"T": way(step("S"), step("T"))}
    assert "4 kg" in " ".join(product(parts, plans, mass=(9, 70))["product"]["unreliable"])
    assert not product(parts, plans, mass=(1, 7.8))["product"]["unreliable"]          # may be light: a remark only
    parts["S"] = row("fastener", "screw", "M10", thread=(10, 20))
    assert "screws" in " ".join(product(parts, plans)["product"]["unreliable"])


def test_a_safety_failure_is_shown_before_that_warning():
    info = {"BAT": row("component", material="Li-ion"), "FAN": row("component")}
    p = product(info, {"BAT": way(step("FAN"), step("BAT")), "FAN": way(step("FAN"))}, mass=(9, 70))["product"]
    assert p["band"] == scoring.FAILED and p["unreliable"]


# ------------------------------------------------------------------ a criterion that tells nothing
def test_criteria_with_one_score_for_all_are_marked_on_every_report(revs):
    from core.dashboard import build_dashboard
    s = revs["A"][0]
    assert s["product"]["same_for_all"]
    assert "same score for all components" in build_dashboard(report(revs["A"]), report(revs["B"]))
    assert "same score for all components" in (revs["A"][1] / s["files"]["report"]).read_text(encoding="utf-8")


def test_the_limit_can_be_entered_on_the_page(tmp_path, monkeypatch):
    import app
    from test_web_and_ai import wait
    monkeypatch.setattr(app, "RUNS", tmp_path)
    monkeypatch.setattr(app, "LEARNED", tmp_path / "learned_parts.json")
    c = app.app.test_client()
    with open(ROOT / REV["B"][0], "rb") as f, open(ROOT / REV["B"][1], "rb") as b:
        url = c.post("/run", data={"step": (f, "b.step"), "bom": (b, "b.csv")}).headers["Location"]
    job = url.rsplit("/", 1)[1]
    wait(c, job)
    assert c.get(f"/parts/{job}").get_json()["time_limit"]["seconds"] == 180
    before = c.get(f"/status/{job}").get_json()["summary"]["product"]["final_score"]
    assert c.post(f"/confirm/{job}", json={"time_limit": "0"}).status_code == 400
    assert c.post(f"/confirm/{job}", json={"time_limit": "600"}).status_code == 200
    wait(c, job)
    s = c.get(f"/status/{job}").get_json()["summary"]
    assert s["time_limit"]["seconds"] == 600 and s["product"]["final_score"] > before
