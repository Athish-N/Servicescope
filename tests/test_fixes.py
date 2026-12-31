"""Constraint-aware fixes: constraints.yaml, the kinds of change, verdicts, ranking and the exported file."""
import csv
import json
import subprocess
import sys

import pytest
import yaml

from conftest import ROOT
from core import constraints as C
from core import fixes as F
from core.autofix import Design, find_fixes
from core.units import load_for_bom
from test_design import box

RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "assemblies/output"
FULL = {"parts": {"PCB": {"position": "movable", "mounts": ["STANDOFF_1", "STANDOFF_2", "STANDOFF_3", "STANDOFF_4"]},
                  "COVER": {"min_screws": 4, "snap_fit": "yes", "opening": "yes"}, "BASE": {"opening": "yes"}},
        "cables": [{"cable": "HARNESS", "ends": ["USB_PORT", "SWITCH"], "max_length_mm": 150, "min_bend_mm": 5, "route": []},
                   {"cable": "BATTERY_WIRES", "ends": ["BATTERY", "PCB"], "max_length_mm": 150, "min_bend_mm": 5, "route": []}],
        "approved": [{"fix": kind, "part": part, "topics": ["strength", "heat", "electrical", "cost", "manufacture"], "by": "test"} for kind, part in (
            ("move", "PCB"), ("fewer_screws", "COVER"), ("snap_fit", "COVER"), ("one_screw_type", "FAN_SCREW"), ("removal_direction", "BATTERY"))],
        "thermal": [], "ports": [{"part": "USB_PORT", "side": "+X"}, {"part": "SWITCH", "side": "+X"}], "keep_out": [],
        "complete": ["cables", "thermal", "ports", "keep_out"]}
_seen = {}


def found(rev="A", cons=None, drives=None):
    key = json.dumps([rev, cons, drives], sort_keys=True)
    if key not in _seen:
        parts = load_for_bom(OUT / f"appliance_rev{rev}.step", OUT / f"bom_rev{rev}.csv", shapes=True)
        for p in parts:
            p.bom = {**p.bom, **next((v for k, v in (drives or {}).items() if p.name.startswith(k)), {})}
        _seen[key] = find_fixes(parts, RULES, {"BASE"}, cons=C.check(cons, parts) if cons else None)
    return _seen[key]


def judged(cons):
    """(verdict, checks, reason) of moving the PCB of version A off the battery, without trying anything else."""
    parts = load_for_bom(OUT / "appliance_revA.step", OUT / "bom_revA.csv")
    new, _, checks, why = Design(parts, RULES, {"BASE"}, None, C.check(cons, parts)).judge("PCB", {"BATTERY"}, 0, 52.0)
    return (F.verdict(checks) if new else "Infeasible"), checks, why


def full(**parts):
    return {**FULL, "parts": {**FULL["parts"], **parts}}


def of(result, kind):
    return [f for f in result["fixes"] if f["type"] == kind]


# ---------------------------------------------------------------- the file
def test_constraints_file_is_read_and_checked(tmp_path):
    parts = load_for_bom(OUT / "appliance_revA.step", OUT / "bom_revA.csv")
    f = tmp_path / "constraints.yaml"
    C.save(C.check(FULL, parts), f)
    assert C.load(f, parts) == C.check(FULL, parts)
    for bad, says in (({"parts": {"PCBX": {"position": "fixed"}}}, "PCBX"), ({"parts": {"PCB": {"position": "maybe"}}}, "maybe"),
                      ({"parts": {"PCB": {"colour": "red"}}}, "colour"), ({"ports": [{"part": "PCB", "side": "up"}]}, "up"),
                      ({"cables": [{"cable": "HARNESS", "ends": ["PCB"], "max_length_mm": 5}]}, "two ends"),
                      ({"cables": [{"cable": "HARNESS", "ends": ["PCB", "FAN"], "max_length_mm": -5}]}, "length"),
                      ({"keep_out": [{"name": "x", "min": [0, 0, 0], "max": [1, 1, -1]}]}, "keep-out"),
                      ({"parts": {"COVER": {"min_screws": 0}}}, "min_screws"), ({"prats": {}}, "prats"), ([1], "constraints")):
        with pytest.raises(ValueError, match=says):
            C.check(bad, parts)


def test_verdict_words():
    say = lambda *r: F.verdict([{"result": x, "text": ""} for x in r])
    assert say("ok", "ok") == "Feasible"
    assert say("ok", "change") == "Feasible with modifications"
    assert say("change", "unknown") == "Needs engineering verification"
    assert say("unknown", "fail") == "Infeasible"
    assert say() == "Needs engineering verification"                       # nothing checked proves nothing


# ---------------------------------------------------------------- verdicts
def test_missing_information_is_never_feasible():
    r = found("A")
    assert r["fixes"] and {f["verdict"] for f in r["fixes"]} == {"Needs engineering verification"}
    assert {m["verdict"] for m in r["moves"]} == {"Needs engineering verification"}


def test_move_with_everything_declared():
    f = of(found("A", FULL), "move")[0]
    assert f["verdict"] == "Feasible with modifications", [c for c in f["checks"] if c["result"] == "unknown"]
    assert any("mounting points on BASE" in c["text"] for c in f["checks"] if c["result"] == "change")
    assert {"interference", "support", "removal plan", "safety"} <= {c["check"] for c in f["checks"]}


@pytest.mark.parametrize("missing", ["cables", "thermal", "ports", "keep_out"])
def test_one_open_list_is_enough_for_doubt(missing):
    cons = {**FULL, "complete": [k for k in FULL["complete"] if k != missing]}
    assert judged(FULL)[0] == "Feasible with modifications" and judged(cons)[0] == "Needs engineering verification"


def test_conditional_part_names_its_condition():
    said, checks, _ = judged(full(PCB={**FULL["parts"]["PCB"], "position": "conditional", "condition": "antenna retest"}))
    assert said == "Needs engineering verification" and any("antenna retest" in c["text"] for c in checks)


def test_fixed_part_stays():
    r = found("A", full(PCB={"position": "fixed"}))
    x = next(x for x in r["refused"] if x["part"] == "PCB" and x["type"] == "move")
    assert not of(r, "move") and not r["moves"] and x["verdict"] == "Infeasible" and "fixed" in x["why"]


def test_short_cable_stops_the_move():
    why = judged({**FULL, "cables": [{"cable": "HARNESS", "ends": ["PCB", "COVER_SCREW_1"], "max_length_mm": 40}]})[2]
    assert "HARNESS is too short" in why


def test_keep_out_zone_stops_the_move():
    why = judged({**FULL, "keep_out": [{"name": "antenna", "min": [-20, -45, 16], "max": [80, 45, 40]}]})[2]
    assert "antenna" in why


def test_thermal_contact_must_stay():
    a, b = box("PAD", (0, 0, 0), (10, 10, 1)), box("CHIP", (0, 0, 1), (10, 10, 3))
    away = box("CHIP", (30, 0, 1), (40, 10, 3))
    cons = {"cables": [], "ports": [], "keep_out": [], "thermal": [{"parts": ["PAD", "CHIP"]}], "complete": ["thermal"]}
    result = lambda old, new: C.examine(cons, [a, old], [a, new], {"CHIP"}, ["thermal"])[0]["result"]
    assert result(b, b) == "ok" and result(b, away) == "fail" and result(away, away) == "unknown"


# ---------------------------------------------------------------- the other kinds of change
def test_fewer_screws():
    f = next(f for f in of(found("B", FULL), "fewer_screws") if f["part"] == "COVER")
    gone = f["ops"][0]["parts"]
    assert len(gone) == 2 and f["verdict"] == "Feasible with modifications" and f["saved_s"] > 10
    assert not any(f["part"] == "COVER" for f in of(found("B", full(COVER={"min_screws": 6})), "fewer_screws"))
    loose = found("B", full(PCB={"min_screws": 3}))
    assert not any(f["part"] == "PCB" for f in of(loose, "fewer_screws"))
    assert any("STANDOFF" in x["why"] and x["type"] == "fewer_screws" for x in loose["refused"])


def test_screws_left_over_still_surround_the_part():
    at = [(-80, -30), (0, -30), (80, -30), (-80, 30), (0, 30), (80, 30)]
    assert F.spread(at, 4, (0, 0)) == (0, 2, 3, 5)
    assert F.spread([(0, 0), (1, 0), (2, 0), (3, 1)], 3, (50, 50)) is None


def test_one_screw_type():
    assert not of(found("B", FULL), "one_screw_type")
    f = of(found("B", FULL, {"FAN_SCREW": {"drive": "Torx"}}), "one_screw_type")[0]
    assert f["verdict"] == "Feasible" and f["saved_s"] > 0 and f["score"][1] > f["score"][0]
    f = of(found("B", FULL, {"FAN_SCREW": {"drive": "Torx", "reason": "drive ASSUMED Torx"}}), "one_screw_type")[0]
    assert f["verdict"] == "Needs engineering verification"


def test_snap_fit():
    f = next(f for f in of(found("B", FULL), "snap_fit") if f["part"] == "COVER")
    assert f["verdict"] == "Feasible with modifications"
    r = found("B", full(COVER={"snap_fit": "no"}))
    assert not any(f["part"] == "COVER" for f in of(r, "snap_fit")) and any(x["type"] == "snap_fit" and x["part"] == "COVER" for x in r["refused"])


def test_opening_in_the_floor_frees_the_battery():
    f = next(f for f in of(found("A", FULL), "removal_direction") if f["part"] == "BATTERY")
    assert f["direction"] == "-Z" and f["steps"] == [17, 12] and f["safety"] == ["FAIL", "PASS"]
    # the cover still has to come off to unplug the battery, and nobody checked that plug and wires pass the opening
    assert f["verdict"] == "Needs engineering verification"
    assert [c["check"] for c in f["checks"] if c["result"] == "unknown"] == ["cables"]
    assert any("deeper" in c["text"] for c in f["checks"])                 # the lid sticks out below
    assert not of(found("A", full(BASE={"opening": "no"})), "removal_direction")


def test_ranked_by_time_for_the_change_needed():
    for r in (found("A", FULL), found("B", FULL)):
        rank = [f["saved_s"] / len(f["change_list"]) for f in r["fixes"]]
        assert rank == sorted(rank, reverse=True) and [f["id"] for f in r["fixes"]] == [f"F{i}" for i in range(1, len(rank) + 1)]
        assert all(f["saved_s"] > 0 or f["safety"] == ["FAIL", "PASS"] for f in r["fixes"])


# ---------------------------------------------------------------- the exported file
@pytest.mark.parametrize("kind", ["removal_direction", "snap_fit"])
def test_exported_step_gives_the_promised_result(tmp_path, kind):
    r = found("A", FULL)
    f = of(r, kind)[0]
    (tmp_path / "f.json").write_text(json.dumps(r), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "core.applyfix", OUT / "appliance_revA.step", "--bom", OUT / "bom_revA.csv", "--fixed", "BASE",
                    "--fixes", tmp_path / "f.json", "--pick", f["id"], "--out", tmp_path / "out"], cwd=ROOT, check=True)
    after = json.loads((tmp_path / "out/after/summary.json").read_text(encoding="utf-8"))
    assert not any("named like a battery" in x for x in after["confidence"]["reasons"])
    assert after["product"]["final_score"] == pytest.approx(f["score"][1], abs=0.2)
    assert next(c for c in after["components"] if c["name"] == "BATTERY")["seconds"] == pytest.approx(f["seconds"]["BATTERY"][1], abs=0.5)
    rows = list(csv.DictReader(open(tmp_path / "out/change_list.csv", encoding="utf-8-sig")))
    assert [x["part"] for x in rows if x["kind"] == "design change"] == [c["part"] for c in f["change_list"]]
    page = (tmp_path / "out/dashboard.html").read_text(encoding="utf-8")
    assert f["verdict"] in page and "change_list.csv" in page and "fixed_design.step" in page


def test_changes_are_made_in_the_right_place_in_a_turned_file():
    import cadquery as cq
    import numpy as np
    from core.loader import Part
    a = np.radians(30)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])       # file -> lined-up model
    shape = F._rotated(cq.Solid.makeBox(40, 20, 4, cq.Vector(5, 0, 0)), R.T)
    plate = Part(0, "PLATE", shape, F._mesh(shape, R), {}, turn=R)
    assert np.allclose(plate.bounds, [[5, 0, 0], [45, 20, 4]], atol=0.01)
    ops = [{"op": "shift", "parts": ["PLATE"], "axis": "X", "mm": 10}, {"op": "cut", "part": "PLATE", "solids": [{"box": [[15, 0, 0], [25, 20, 4]]}]},
           {"op": "add", "name": "PIN", "solids": [{"cyl": [2, [30, 10], 3, 4, 9]}], "bom": {}}]
    new = {p.name: p for p in F.rebuild([plate], ops)}
    for p, want in ((new["PLATE"], [[25, 0, 0], [55, 20, 4]]), (new["PIN"], [[27, 7, 4], [33, 13, 9]])):
        assert np.allclose(p.bounds, want, atol=0.05) and np.allclose(F._mesh(p.shape, R).bounds, want, atol=0.05)
    assert np.allclose(plate.bounds, [[5, 0, 0], [45, 20, 4]], atol=0.01)                     # the original is untouched
