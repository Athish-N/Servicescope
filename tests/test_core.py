"""Fast tests on simple shapes and hand-made data."""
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
