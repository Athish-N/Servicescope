"""Phase C: parts that are not ordinary rigid parts, cable routes, and the geometric checks behind a verdict."""
import cadquery as cq
import numpy as np
import pytest
import trimesh

from core import checks, fixes as F, soft
from core import constraints as C
from core.autofix import Design
from core.units import load_for_bom
from test_design import box
from test_fixes import FULL, OUT, RULES, judged


def solid(name, shape, category="other", **bom):
    v, f = shape.tessellate(0.1, 0.2)
    p = box(name, (0, 0, 0), (1, 1, 1), category, **bom)
    p.mesh = trimesh.Trimesh(np.array([x.toTuple() for x in v]), np.array(f))
    return p


def helix(turns=6, pitch=4, r=8, wire=0.8):
    path = cq.Workplane(cq.Wire.makeHelix(pitch, pitch * turns, r))
    return cq.Workplane("XZ", origin=(r, 0, 0)).circle(wire).sweep(cq.Wire.makeHelix(pitch, pitch * turns, r), isFrenet=True).val()


# ------------------------------------------------------------------ kinds
def test_a_coil_spring_is_seen_from_its_shape_and_other_round_parts_are_not():
    assert soft.is_coil(solid("BODY7", helix()).mesh)
    tube = cq.Workplane().circle(8).circle(7).extrude(24).val()
    rings = trimesh.util.concatenate([trimesh.creation.annulus(7, 9, 1.5).apply_translation([0, 0, 4 * i]) for i in range(6)])
    assert not soft.is_coil(solid("T", tube).mesh) and not soft.is_coil(rings)
    assert not soft.is_coil(trimesh.creation.cylinder(4, 20)) and not soft.is_coil(trimesh.creation.box((5, 5, 5)))


@pytest.mark.parametrize("name, bom, kind", [
    ("HARNESS", {}, "cable"), ("X", {"fastener_type": "cable"}, "cable"), ("X", {"fastener_type": "clip"}, "snap fit"),
    ("LABEL", {"fastener_type": "adhesive"}, "adhesive"), ("CHIP", {"fastener_type": "soldered"}, "solder"),
    ("RETURN_SPRING", {}, "spring"), ("O_RING_2", {}, "rubber"), ("X", {"material": "Silicone"}, "rubber"), ("BRACKET", {"material": "ABS"}, None)])
def test_kinds_are_declared_or_named(name, bom, kind):
    got = soft.kinds([box(name, (0, 0, 0), (9, 9, 9), "other", **bom)])
    assert (got[0]["kind"] if got else None) == kind and all(g["how"] for g in got)


def test_a_flexible_part_that_was_moved_as_a_rigid_one_is_a_doubt():
    parts = [box("SPRING", (0, 0, 0), (5, 5, 5)), box("SEAL", (0, 0, 9), (5, 5, 10), "structure")]
    plan = {"MOTOR": {"ok": True, "steps": [{"part": "SPRING", "with": []}, {"part": "MOTOR", "with": []}]}}
    doubts, info = soft.notes(soft.kinds(parts), plan)
    assert any("SPRING" in d and "rigid" in d for d in doubts) and not any("SEAL" in d for d in doubts)
    assert any("SEAL" in i for i in info)
    away = soft.notes(soft.kinds(parts), {"MOTOR": {"ok": True, "steps": [{"part": "MOTOR", "with": []}]}})
    assert away[0] == []


# ------------------------------------------------------------------ cable route
def route(**more):
    a, b = box("A", (0, 0, 0), (10, 10, 10)), box("B", (50, 0, 0), (60, 10, 10))
    wire = box("W", (10, 4, 4), (50, 6, 6), "other", fastener_type="cable")
    cons = C.check({"cables": [{"cable": "W", "ends": ["A", "B"], "max_length_mm": 100, **more}], "complete": ["cables"]}, [a, b, wire])
    moved = box("B", (60, 0, 0), (70, 10, 10))
    got = C.examine(cons, [a, b, wire], [a, moved, wire], {"B"}, ["cables"])
    return {c["result"] for c in got}, " ".join(c["text"] for c in got)


def test_an_unknown_route_or_bend_stays_unknown():
    assert "unknown" in route()[0] and "route" in route()[1]
    assert "unknown" in route(route=[])[0] and "bend" in route(route=[])[1]
    assert route(route=[], min_bend_mm=5)[0] == {"ok"}


def test_length_slack_and_bend_are_checked_along_the_route():
    up = [[10, 5, 40], [60, 5, 40]]                                          # up from A, across, down to B: 30 + 50 + 30 mm
    assert route(route=up, min_bend_mm=5, max_length_mm=200)[0] == {"ok"}
    res, text = route(route=up, min_bend_mm=5, max_length_mm=115, slack_mm=10)
    assert "fail" in res and "too short" in text
    res, text = route(route=up, min_bend_mm=40, max_length_mm=200)
    assert "fail" in res and "bend" in text


def test_the_drawn_length_of_a_round_cable():
    wire = cq.Workplane("YZ").circle(1.5).extrude(120).val()
    assert C.drawn_length(solid("W", wire).mesh) == pytest.approx(120, rel=0.03)


# ------------------------------------------------------------------ checks of a fix
def test_no_fix_is_feasible_before_an_engineer_has_answered():
    said, _, _ = judged(FULL)
    parts = load_for_bom(OUT / "appliance_revA.step", OUT / "bom_revA.csv")
    none = C.check({k: v for k, v in FULL.items() if k != "approved"}, parts)
    open_ = checks.engineer(none, "move", "PCB", [])
    assert open_["result"] == "unknown" and all(t in open_["text"] for t in ("strength", "heat", "electrical", "cost", "manufactur"))
    done = checks.engineer(C.check(FULL, parts), "move", "PCB", [])
    assert done["result"] == "ok" and "test" in done["text"]                  # names who approved it
    some = C.check({"approved": [{"fix": "move", "part": "PCB", "topics": ["heat"], "by": "A"}]}, parts)
    assert "heat" not in checks.engineer(some, "move", "PCB", [])["text"].split("(")[0]


@pytest.mark.parametrize("bad", [{"fix": "paint", "part": "PCB", "topics": ["heat"], "by": "A"}, {"fix": "move", "part": "PCB", "topics": ["luck"], "by": "A"},
                                 {"fix": "move", "part": "PCB", "topics": ["heat"], "by": ""}])
def test_an_approval_needs_a_known_change_a_topic_and_a_name(bad):
    with pytest.raises(ValueError, match="approved"):
        C.check({"approved": [bad]}, [])


def test_thread_engagement_is_measured_in_the_part_that_holds_the_screw():
    block = cq.Workplane().box(20, 20, 10, centered=(True, True, False)).faces(">Z").workplane().hole(3, 6).val()
    screw = cq.Workplane().workplane(offset=6).circle(1.5).extrude(6).val()   # tip at z 6, block ends at z 10
    held = checks.engagement(solid("S", screw, "fastener"), solid("B", block), "+Z", 3)
    assert held == pytest.approx(4, abs=0.1)


def test_wall_left_under_a_mounting_point():
    floor = box("F", (0, 0, 0), (50, 50, 2.5), "structure")
    post = box("P", (10, 10, 2.5), (16, 16, 12), "structure")
    assert checks.thickness(post, floor) == pytest.approx(2.5, abs=0.01)
    assert checks.thickness(box("P", (100, 100, 2.5), (106, 106, 12)), floor) is None


def test_a_hatch_says_how_long_its_thread_is():
    from test_fixes import found, of
    f = next(f for f in of(found("A", FULL), "removal_direction") if f["part"] == "BATTERY")
    by = {}
    for c in f["checks"]:
        by.setdefault(c["check"], []).append(c)
    assert "mm of thread" in by["thread"][0]["text"] and {"wall", "driver", "reassembly", "engineer"} <= set(by)


def test_a_screw_no_driver_reaches_any_more_stops_the_change():
    old, now = {"S": ("ok", "ok"), "T": ("blocked", "ok")}, {"S": ("blocked", "ok"), "T": ("blocked", "ok")}
    assert checks.driver(old, now)["result"] == "fail" and "S" in checks.driver(old, now)["text"]
    assert checks.driver(old, old)["result"] == "ok" and checks.driver(old, {"S": ("tight", "ok")})["result"] == "unknown"
