"""Phase D: files the tool has not seen before: missing screws, housings drawn as one solid, hidden names."""
import csv

import cadquery as cq
import pytest

from conftest import ROOT
from core import identify, unfamiliar
from core.classify import name_rule
from core.design import is_cable
from core.pipeline import run_pipeline
from test_design import box

PRINT = ROOT / "assemblies/print/revA"


def save(parts, path):
    a = cq.Assembly()
    for n, s in parts.items():
        a.add(s.solids().val(), name=n)
    a.export(str(path))
    return path


def bom(path, **category):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance", "category", "fastener_type"])
        w.writerows([n, *(c if isinstance(c, tuple) else (c, ""))] for n, c in category.items())
    return path


# ------------------------------------------------------------------ missing screws
def plates(screws):
    holes = [(-20, -20), (20, -20), (-20, 20), (20, 20)]
    base = cq.Workplane().box(60, 60, 12, centered=(True, True, False)).faces(">Z").workplane().rect(40, 40).pushPoints(holes).circle(1.25).cutBlind(-8)
    lid = cq.Workplane(origin=(0, 0, 12)).box(60, 60, 3, centered=(True, True, False)).faces(">Z").workplane().pushPoints(holes).circle(1.6).cutThruAll()
    out = {"BASE": cq.Workplane().box(60, 60, 12, centered=(True, True, False)).faces(">Z").workplane().pushPoints(holes).circle(1.25).cutBlind(-8), "LID": lid,
           "MOTOR": cq.Workplane(origin=(0, 0, 15)).box(20, 20, 20, centered=(True, True, False))}
    for i, (x, y) in enumerate(holes if screws else [], 1):
        out[f"SCREW_{i}"] = cq.Workplane(origin=(x, y, 6)).circle(1.2).extrude(9).faces(">Z").workplane().circle(2.7).extrude(2)
    return out


@pytest.mark.parametrize("screws", [True, False])
def test_empty_screw_holes_are_reported(tmp_path, screws):
    cats = {"BASE": "structure", "LID": "structure", "MOTOR": "component", **{f"SCREW_{i}": ("fastener", "screw") for i in range(1, 5) if screws}}
    s = run_pipeline(save(plates(screws), tmp_path / "p.step"), tmp_path / "o", bom(tmp_path / "b.csv", **cats), fixed="BASE")
    said = " ".join(s["confidence"]["reasons"])
    assert ("holes" in said and "LID and BASE" in said.replace("BASE and LID", "LID and BASE")) is not screws


def test_a_complete_model_has_no_empty_screw_holes():
    from core.contacts import build_contact_graph
    from core.units import load_for_bom
    parts = load_for_bom(PRINT / "appliance_print_revA.step", PRINT / "bom_print_revA.csv")
    G = build_contact_graph(parts, tol=0.1)
    assert unfamiliar.empty_holes(parts, G) == {}
    left = [p for p in parts if not p.name.startswith("COVER_SCREW")]
    empty = unfamiliar.empty_holes(left, build_contact_graph(left, tol=0.1))
    assert empty and {n for pair in empty for n in pair} <= {"BASE", "COVER", "GASKET"} and len(set().union(*empty.values())) == 6


# ------------------------------------------------------------------ housings drawn as one solid
def test_a_closed_housing_is_named(tmp_path):
    shell = cq.Workplane().box(60, 60, 40).cut(cq.Workplane().box(50, 50, 30)).cut(
        cq.Workplane().circle(0.5).extrude(40))           # a hole for a wire is not a way out
    parts = {"PLATE": cq.Workplane(origin=(0, 0, -30)).box(200, 200, 10), "HOUSING": shell, "MOTOR": cq.Workplane().box(20, 20, 20), "FAN": cq.Workplane(origin=(70, 0, -20)).box(20, 20, 10)}
    f = save(parts, tmp_path / "s.step")
    s = run_pipeline(f, tmp_path / "o", bom(tmp_path / "b.csv", PLATE="structure", HOUSING="structure", MOTOR="component", FAN="component"), fixed="PLATE")
    motor = next(c for c in s["components"] if c["name"] == "MOTOR")
    assert motor["status"] == "not_analysed" and "HOUSING" in motor["reason"] and "one closed solid" in motor["reason"]
    assert any("HOUSING" in r and "halves" in r for r in s["confidence"]["reasons"])


def test_a_part_in_an_open_holder_is_not_sealed():
    from core.removal import is_sealed
    from test_flexible import solid
    ball = solid("CELL", cq.Workplane().box(20, 20, 20).val())
    closed = cq.Workplane().box(60, 60, 40).cut(cq.Workplane().box(22, 22, 22))
    lips = closed.cut(cq.Workplane(origin=(0, 0, 15)).box(14, 14, 20))                   # held by its rim, but in plain sight
    wire = closed.cut(cq.Workplane(origin=(0, 0, 15)).circle(0.5).extrude(20))
    assert is_sealed(ball, solid("A", closed.val())) and is_sealed(ball, solid("B", wire.val()))
    assert not is_sealed(ball, solid("C", lips.val()))


def test_the_reason_for_no_score_is_a_summary_not_a_list():
    parts = {f"M{i}": {"status": "not_analysed"} for i in range(60)} | {"X": {"status": "scored"}}
    say = unfamiliar.why_no_score(parts, {f"M{i}": "LEG" for i in range(50)}, ["PIN"])
    assert "60 of 61" in say and "50" in say and "LEG" in say and "10" in say and "PIN" in say and len(say) < 600


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("name, cable", [("timing belt", True), ("belt tensioner roller", False), ("cable clamp", False), ("power cable", True), ("belt pulley", False)])
def test_what_carries_a_cable_or_belt_is_not_one(name, cable):
    r = name_rule(name)
    assert ((r or {}).get("fastener_type") == "cable") is cable
    if "cable" in name:
        assert is_cable(box(name.upper().replace(" ", "_"), (0, 0, 0), (1, 1, 1))) is cable


# ------------------------------------------------------------------ hidden names against human labels
def test_precision_recall_and_every_safety_error():
    truth = [dict(instance=n, category=c, fastener_type=t, material=m) for n, c, t, m in (
        ("BAT", "component", "", "Li-ion"), ("BAT2", "component", "", "Li-ion"), ("FAN", "component", "", ""), ("S1", "fastener", "screw", ""), ("S2", "fastener", "screw", ""), ("LID", "structure", "", ""))]
    said = lambda n, c, m="", review="": dict(instance=n, category=c, material=m, review=review, fastener_type="screw" if c == "fastener" else "")
    r = identify.compare([said("BAT", "structure"), said("BAT2", "unknown", review="yes"), said("FAN", "component"), said("S1", "fastener"), said("S2", "other"), said("LID", "component", "Li-ion")], truth)
    assert r["classes"]["fastener"] == {"truth": 2, "said": 1, "right": 1, "precision": 1.0, "recall": 0.5}
    assert r["classes"]["component"]["recall"] == pytest.approx(1 / 3) and r["classes"]["component"]["precision"] == 0.5
    kinds = {(e["part"], e["error"], e["silent"]) for e in r["safety"]}
    assert ("BAT", "lithium battery missed", True) in kinds and ("BAT2", "lithium battery missed", False) in kinds
    assert ("LID", "taken for a lithium battery", True) in kinds and ("S2", "fastener missed", True) in kinds and len(kinds) == 4
