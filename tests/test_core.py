"""Fast tests on simple shapes and hand-made data."""
import cadquery as cq
import numpy as np
import pytest
import trimesh

from core.classify import classify_part
from core.collide import Body, inset
from core.loader import Part, clean_row, read_bom
from core.planner import Planner
from core.removal import build_blocking_matrix
from core.scoring import subsystem_of


def part(name, mesh, z=0.0, **bom):
    mesh = mesh.copy()
    mesh.apply_translation([0, 0, z])
    return Part(0, name, None, mesh, {"category": "structure", **bom})


def cup(inner_r, facets):
    return trimesh.creation.annulus(r_min=inner_r, r_max=inner_r + 3, height=40, sections=facets)


def test_round_part_in_equal_round_hole_can_slide_out():
    # different facet counts: the flat triangles of the two circles cross each other
    parts = [part("BASE", cup(50, 64)), part("DISC", trimesh.creation.cylinder(50, 3, sections=90))]
    m = build_blocking_matrix(parts, {"BASE"}, set(), verbose=False)
    assert m["DISC"]["+Z"] == [] and m["DISC"]["+X"] == ["BASE"]


def test_disc_under_a_real_lip_stays_blocked():
    lip = trimesh.creation.annulus(r_min=49, r_max=53, height=2, sections=64)
    parts = [part("BASE", cup(50, 64)), part("LIP", lip, 18),
             part("DISC", trimesh.creation.cylinder(50, 3, sections=90))]
    m = build_blocking_matrix(parts, {"BASE"}, set(), verbose=False)
    assert m["DISC"]["+Z"] == ["LIP"]


def test_small_cad_overlap_is_a_reported_tight_fit():
    parts = [part("BASE", cup(50, 64)), part("DISC", trimesh.creation.cylinder(50.3, 3, sections=64))]
    notes = []
    m = build_blocking_matrix(parts, {"BASE"}, set(), verbose=False, notes=notes)
    assert m["DISC"]["+Z"] == [] and len(notes) == 1


def test_inset_shrinks_outside_and_widens_hole():
    ring = inset(trimesh.creation.annulus(r_min=10, r_max=20, height=10, sections=64), 0.2)
    r = np.hypot(ring.vertices[:, 0], ring.vertices[:, 1])
    assert r.max() == pytest.approx(19.8, abs=0.02) and r.min() == pytest.approx(10.2, abs=0.02)
    assert ring.extents[2] == pytest.approx(9.6, abs=0.02)


def test_body_shift():
    a, b = Body(trimesh.creation.box([10, 10, 10])), Body(trimesh.creation.box([10, 10, 10]))
    assert a.hits(b, np.array([5.0, 0, 0])) and not a.hits(b, np.array([11.0, 0, 0]))


def planner(matrix, locking=None):
    return Planner(matrix, {"BASE"}, {}, locking or {}, {n: [0, 0, 0] for n in matrix})


def test_parts_that_lock_each_other_come_out_as_one_unit():
    p = planner({"BATTERY": {"+Z": ["HOLDER"]}, "HOLDER": {"+Z": ["BATTERY", "COVER"]},
                 "COVER": {"+Z": []}, "SCREW": {"+Z": []}}, {"HOLDER": ["SCREW"]}).plan("BATTERY")
    assert p["ok"] and {s["part"] for s in p["steps"][:-1]} == {"COVER", "SCREW"}
    assert p["steps"][-1]["part"] == "BATTERY" and p["steps"][-1]["unit"] == ["HOLDER"]


def test_cable_does_not_block_but_is_unplugged():
    m = {"MOTOR": {"+Z": ["WIRE"]}, "WIRE": {"+Z": ["BASE"]}}
    p = Planner(m, {"BASE"}, {}, {}, {n: [0, 0, 0] for n in m}, plugged={"MOTOR": ["WIRE"]}).plan("MOTOR")
    assert p["ok"] and [(s["part"], s["unplug"]) for s in p["steps"]] == [("MOTOR", ["WIRE"])]


def test_part_enclosed_by_base_fails_with_reason():
    p = planner({"A": {"+Z": ["BASE"], "-Z": ["BASE"]}}).plan("A")
    assert not p["ok"] and "fixed base" in p["error"] and p["steps"] == []


FEAT = {"longest": 10, "shank_d": 3, "head_ratio": 1, "round_section": False, "thinnest": 2}


@pytest.mark.parametrize("name,category,kind", [
    ("COVER_SCREW_1", "fastener", "screw"), ("battery bracket", "structure", ""),
    ("2X USB3.0 PORTS", "component", ""), ("PIN HEADER, IO", "component", ""),
    ("0603-NO:C12", "other", "soldered"), ("SKQUBAE010:SW5", "other", "soldered"),
    ("THERMAL_PAD", "other", "adhesive"), ("Body1", "unknown", "")])
def test_names(name, category, kind):
    r = classify_part(name, FEAT)
    assert (r["category"], r["fastener_type"]) == (category, kind)


def test_bom_cleaning(tmp_path):
    assert clean_row({"instance": "LABEL", "category": "Fastener", "fastener_type": "Adhesive"})[0]["category"] == "other"
    for m in ("Li-ion", "lithium ion", "LiPo", "Lithium-Ion battery"):
        assert clean_row({"instance": "B", "category": "component", "material": m})[0]["material"] == "Li-ion"
    assert clean_row({"instance": "B", "category": "component", "material": "Alkaline"})[0]["material"] == "Alkaline"
    row, note = clean_row({"instance": "BATTERY_1", "category": "component", "material": ""})
    assert row["material"] == "Li-ion" and note
    f = tmp_path / "excel.csv"
    f.write_bytes("\ufeffInstance;Category\r\nBASE;structure\r\n".encode("utf-8"))
    assert read_bom(f)["BASE"]["category"] == "structure"


def test_subsystem_by_word():
    rules = {"subsystems": {"power": ["BATTERY"], "io": ["USB", "PORT"]}}
    assert subsystem_of("BATTERY_1", rules) == "power"
    assert subsystem_of("2X USB3.0 PORTS", rules) == "io"
    assert subsystem_of("SUPPORT", rules) == "other"


# ---------------------------------------------------------------- recognition without names
def seen(shape):
    """What the shape alone says about a CadQuery solid."""
    from core.recognise import Shape, by_shape
    from core.stepread import measure
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        g = measure(shape.val().wrapped, 0.1, tmp)
    r = by_shape(Shape(g["verts"], shape.val().Volume(), g["surf"]))
    return (r["category"], r["label"]) if r else None


def _shapes():
    wp = cq.Workplane("XY")
    screw = wp.circle(1.5).extrude(10).faces(">Z").workplane().circle(2.75).extrude(3)
    yield screw, ("fastener", "M3 screw")
    yield wp.polygon(6, 5.5 / np.cos(np.pi / 6)).circle(1.5).extrude(2.4), ("fastener", "M3 nut")
    yield wp.circle(3.5).circle(1.6).extrude(0.5), ("fastener", "M3 washer")
    yield wp.circle(11).circle(4).extrude(7), ("component", "608 bearing")
    yield wp.circle(9.2).extrude(65), ("component", "18650 battery cell")
    yield (wp.rect(42.3, 42.3).extrude(40).faces(">Z").workplane().circle(11).extrude(2)
           .faces(">Z").workplane().circle(2.5).extrude(20)), ("component", "NEMA 17 motor")
    yield wp.rect(40, 40).circle(18.5).extrude(10), ("component", "40 mm fan")
    # nothing about a plain block says what it is, so nothing may be claimed
    yield wp.box(50, 24, 10), None
    yield wp.box(12, 9, 7), None


@pytest.mark.parametrize("shape,want", list(_shapes()))
def test_shape_says_what_it_is_or_nothing(shape, want):
    assert seen(shape) == want


def test_name_and_shape_that_disagree_are_sent_to_the_user():
    from core.classify import classify_part as c
    shape = {"category": "component", "confidence": "high", "label": "NEMA 17 motor", "reason": "", "fastener_type": "",
             "fastener_size": "", "drive": "", "material": ""}
    assert c("motor body", FEAT, shape)["confidence"] == "low"
    assert c("Body1", FEAT, shape)["category"] == "component"


def test_service_records_replace_the_estimate():
    from core.scoring import _read_service
    import csv, tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "s.csv")
        with open(f, "w", newline="") as h:
            csv.writer(h).writerows([["part", "minutes"], ["FAN", 4], ["FAN", 5], ["FAN", 9]])
        assert _read_service(f)["FAN"] == {"n_records": 3, "mean_min": 6.0, "median_min": 5.0,
                                           "sources": ["s.csv"], "tickets": []}


# ---------------------------------------------------------------- snap fits, thin coverage
def _box_with_lid(lip):
    """A tray whose rim reaches over the lid by `lip` mm, with a battery inside. Bottom is the base."""
    box = lambda x, y, z, at: cq.Workplane("XY").box(x, y, z, centered=(True, True, False)).translate((0, 0, at))
    tray = box(60, 40, 21, 0).cut(box(56, 36, 18, 2)).cut(box(56 - 2 * lip, 36 - 2 * lip, 5, 20))
    # the pocket for the lid is as wide as the lid; above it the rim is narrower by the lip
    lid, cell = box(55.8, 35.8, 1.5, 18.3), box(30, 20, 8, 2.2)
    def mk(i, n, s, c):
        v, f = s.val().tessellate(0.1)
        return Part(i, n, None, trimesh.Trimesh([x.toTuple() for x in v], f), {"category": c})
    return [mk(0, "TRAY", tray, "structure"), mk(1, "LID", lid, "structure"), mk(2, "BATTERY", cell, "component")]


def _plan_battery(parts):
    from core.removal import plan_all
    carried = {}
    m = build_blocking_matrix(parts, {"TRAY"}, set(), verbose=False, carried=carried)
    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    return plan_all(["BATTERY"], parts, m, {"TRAY"}, {}, {}, centers, carried, {})["BATTERY"]


def test_snapped_lid_is_unclipped_and_said_so():
    p = _plan_battery(_box_with_lid(0.7))
    assert p["ok"] and [(s["part"], s["direction"]) for s in p["steps"]] == [("LID", "+Z"), ("BATTERY", "+Z")]
    assert p["steps"][0]["snap"] == ["TRAY"] and "snap" not in p["steps"][1]


def test_thick_rim_is_not_mistaken_for_a_snap():
    tray, lid, cell = _box_with_lid(0.7)
    lid.mesh.apply_translation([0, 0, -3])                      # now it would have to be forced past for 5.7 mm
    assert not _plan_battery([tray, lid, cell])["ok"]


def test_wide_rim_is_not_mistaken_for_a_snap():
    assert not _plan_battery(_box_with_lid(4))["ok"]


def test_no_product_score_from_a_few_components():
    import yaml
    from core.scoring import score_assembly
    rules = yaml.safe_load(open("rules/rules.yaml", encoding="utf-8"))
    names = ["FAN", "PCB", "PUMP"]
    info = {n: {"category": "component", "bom": {}, "bounds": [[0, 0, 0], [9, 9, 9]]} for n in [*names, "BASE"]}
    info["BASE"]["category"] = "structure"
    out = lambda n, ok: {"target": n, "ok": ok, "error": None if ok else "stuck",
                         "steps": [{"part": n, "direction": "+Z", "with": [], "n": 1, "was_blocked_by": []}] if ok else []}
    contacts = {"nodes": [], "edges": []}
    few = score_assembly(info, {n: out(n, n == "FAN") for n in names}, contacts, rules, ["BASE"], {})
    most = score_assembly(info, {n: out(n, n != "FAN") for n in names}, contacts, rules, ["BASE"], {})
    assert few["product"]["final_score"] is None and few["parts"]["FAN"]["final_score"] is not None
    assert most["product"]["final_score"] is not None
