"""A battery has to be unplugged, a criterion that tells nothing says so, filled-in constraints."""
import json

import networkx as nx
import numpy as np
import pytest
import trimesh
import yaml

from conftest import ROOT
from core import constraints, edim, scoring
from core.loader import Part, clean_row
from core.removal import find_attached, find_locking, find_plugged, plan_all
from core.contacts import build_contact_graph

RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
OUT = "assemblies/output/"


def part(s, name):
    return next(c for c in s["components"] if c["name"] == name)


def block(name, lo, hi, category, kind="", **more):
    box = trimesh.creation.box(bounds=np.array([lo, hi], float))
    return Part(0, name, None, box, {"instance": name, "category": category, "fastener_type": kind, **more})


def report(run):
    s, out = run
    return json.loads((out / s["files"]["score"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def revs(analysed):
    return {r: analysed(f"{OUT}appliance_rev{r}.step", f"{OUT}bom_rev{r}.csv") for r in "ABC"}


# ------------------------------------------------------------------ plan, time, handling
@pytest.mark.parametrize("rev, steps, seconds", [("A", 17, 101.4 + 1.8), ("B", 12, 74.4 + 1.8), ("C", 12, 74.4 + 1.8)])
def test_the_battery_is_unplugged_once_after_the_cover(revs, rev, steps, seconds):
    b = part(revs[rev][0], "BATTERY")
    order = [x["part"] for x in b["sequence"]]
    assert order.count("BATTERY_PLUG") == 1 and len(order) == b["steps"] == steps
    assert order.index("COVER") + 1 == order.index("BATTERY_PLUG")               # as soon as it can be reached
    assert b["seconds"] == pytest.approx(seconds)                                # 1.4 s to reach it + 0.4 s to pull it
    assert {r["task"]: r["count"] for r in b["time"]["rows"]}["plug"] == 1


def test_only_the_parts_that_are_plugged_in_lose_points_for_it(revs):
    parts = report(revs["A"])["parts"]
    score = {n: p["criteria"]["step_count"]["score"] for n, p in parts.items()}
    assert score == {"BATTERY": 87.5, "PCB": 87.5, "FAN": 100, "USB_PORT": 100, "SWITCH": 100, "HARNESS": 100}
    assert "1 plug" in parts["PCB"]["criteria"]["step_count"]["why"]
    assert parts["BATTERY"]["metrics"]["n_fasteners"] == 12 and "PLUG" not in parts["BATTERY"]["criteria"]["fastener_complexity"]["why"]
    assert "BATTERY_WIRES" not in parts and "BATTERY_SOCKET" not in parts        # neither is a component of its own


def test_a_plug_is_a_hand_job_in_every_view():
    info = {"P": {"category": "fastener", "bom": {"fastener_type": "plug"}, "thread": None}, "X": {"category": "component", "bom": {}}}
    steps = [{"part": n, "direction": "+Z", "with": []} for n in ("P", "X")]
    t = edim.estimate(steps, info, RULES, {})
    assert {r["task"]: r["count"] for r in t["rows"]} == {"plug": 1, "position": 1, "remove": 1} and t["removal_s"] == pytest.approx(3.2)
    v = scoring.view(steps, info, RULES, {})
    assert v["depth"]["steps"] == 2 and v["tools"]["points"] == 5
    assert clean_row({"instance": "P", "category": "fastener", "fastener_type": "Plug connector"})[0]["fastener_type"] == "plug"


# ------------------------------------------------------------------ safety
def scene():
    """A battery under a board. The plug sits on the board; its wires are drawn too short to touch it."""
    base = block("BASE", (-50, -50, -2), (50, 50, 0), "structure")
    walls = [((-50, -50, 0), (-45, 50, 40)), ((45, -50, 0), (50, 50, 40)), ((-45, -50, 0), (45, -45, 40)), ((-45, 45, 0), (45, 50, 40))]
    base.mesh = trimesh.util.concatenate([base.mesh] + [trimesh.creation.box(bounds=np.array(w, float)) for w in walls])
    return [base,
            block("BATTERY", (-10, -10, 0), (10, 10, 8), "component", material="Li-ion"),
            block("PCB", (-20, -20, 20), (20, 20, 22), "component", material="FR4"),
            block("SOCKET", (0, 4, 22), (6, 8, 26), "other", "soldered"),
            block("PLUG", (0, -3, 22), (6, 4, 26), "fastener", "plug"),
            block("WIRES", (10, -1, 7), (11, 1, 9), "other", "cable")]


def plan_of(parts, target="BATTERY", connects=None):
    if connects:
        next(p for p in parts if p.name == "PLUG").bom["connects"] = connects
    G = build_contact_graph(parts, tol=0.1)
    attached = {a: h for a, h in find_attached(parts, G).items() if h != "BASE"}
    from core.removal import build_blocking_matrix
    carried = {}
    matrix = build_blocking_matrix(parts, {"BASE"}, set(attached), verbose=False, carried=carried)
    centers = {p.name: p.bounds.mean(0).tolist() for p in parts}
    return plan_all([target], parts, matrix, {"BASE"}, attached, find_locking(parts, G), centers, carried, find_plugged(parts, G))[target]


def test_a_declared_connection_counts_when_the_wires_do_not_touch():
    """After a move in auto-fix the wires are drawn at the old place, but the battery is still plugged in."""
    plan = plan_of(scene(), connects="BATTERY; PCB; WIRES")
    order = [s["part"] for s in plan["steps"]]
    assert order == ["PLUG", "PCB", "BATTERY"] and not any(s.get("unplug") for s in plan["steps"])
    assert set(plan["steps"][0]["plug"]) == {"BATTERY", "PCB"}


def violated(plan, parts):
    info = edim.part_info(parts)
    return {v["id"] for v in scoring.check_safety("BATTERY", info, plan["steps"], RULES)}


def test_the_battery_is_live_until_its_plug_is_pulled():
    parts = scene()
    assert violated(plan_of(parts, connects="BATTERY; PCB; WIRES"), parts) == set()          # unplugged first
    late = plan_of(parts, connects="BATTERY; PCB; WIRES")
    late["steps"] = [late["steps"][1], late["steps"][0], late["steps"][2]]
    assert violated(late, parts) == {"S1"}                                                   # the board goes first
    assert violated(plan_of(parts, connects="PCB"), parts) == {"S1"}                         # the plug is not the battery's


def test_rev_a_passes_only_while_its_battery_can_be_unplugged_first(revs, live):
    a = report(revs["A"])["parts"]["BATTERY"]
    assert a["safety"] == "PASS" and "17 steps" in a["service_depth"]
    b = report(live)["parts"]["BATTERY"]
    assert b["safety"] == "FAIL" and b["final_score"] == 30
    assert [v["id"] for v in b["safety_violations"]] == ["S1"] and "PCB" in b["safety_violations"][0]["why"]
    assert part(revs["B"][0], "BATTERY")["safety"] == "PASS"


def test_a_battery_without_a_drawn_plug_is_pointed_out(revs, tmp_path):
    from core.pipeline import run_pipeline
    step, bom = ROOT / OUT / "appliance_revB.step", ROOT / OUT / "bom_revB.csv"
    text = bom.read_text(encoding="utf-8").replace(",fastener,Nylon,plug", ",other,Nylon,").replace(",other,Copper,cable", ",other,Copper,")
    (tmp_path / "bom.csv").write_text(text, encoding="utf-8")
    s = run_pipeline(step, tmp_path / "out", tmp_path / "bom.csv")
    say = " ".join(s["confidence"]["reasons"])
    assert "how BATTERY is connected" in say and s["confidence"]["level"] != "High"
    known = " ".join(revs["B"][0]["confidence"]["reasons"])
    assert "how BATTERY is connected" not in known and "FAN" in known and "unplugging" in known


# ------------------------------------------------------------------ hatches and moves
@pytest.fixture(scope="module")
def fixes():
    from core.autofix import find_fixes
    from core.units import load_for_bom
    parts = load_for_bom(ROOT / OUT / "appliance_revA.step", ROOT / OUT / "bom_revA.csv", shapes=True)
    return find_fixes(parts, RULES, {"BASE"})


def test_a_hatch_does_not_save_the_unplugging(fixes):
    hatch = next(f for f in fixes["fixes"] if f["part"] == "BATTERY" and f["type"] == "removal_direction")
    assert hatch["steps"] == [17, 12]                    # cover (6 + 1), plug, hatch (2 + 1), battery
    assert hatch["seconds"]["BATTERY"][1] > 60           # it was 19 s while the plug was ignored
    assert any(c["check"] == "cables" and c["result"] == "unknown" for c in hatch["checks"])


def test_a_hatch_for_a_part_with_unknown_wiring_is_not_called_feasible(fixes):
    for f in fixes["fixes"]:
        if f["type"] in ("removal_direction", "access_hatch") and f["part"] in ("SWITCH", "USB_PORT"):
            assert any("connected" in c["text"] and c["result"] == "unknown" for c in f["checks"])


def test_a_moved_board_is_still_plugged_in(fixes):
    move = next(o for o in fixes["options"] if o["move"] == "PCB")
    assert {"BATTERY_PLUG", "BATTERY_SOCKET"} <= set(move["with"]) and "BATTERY_WIRES" not in move["with"]
    assert move["changes"]["BATTERY"]["seconds"][1] == pytest.approx(74.4 + 1.8)
    assert any("BATTERY_WIRES" in c for c in move["checks"])


# ------------------------------------------------------------------ names without a parts list
def test_plug_wires_and_socket_are_found_by_name_and_contact(analysed):
    s, out = analysed(f"{OUT}appliance_revA.step")
    import csv
    rows = {r["instance"]: r for r in csv.DictReader(open(out / s["files"]["bom"], encoding="utf-8"))}
    kind = lambda n: (rows[n]["category"], rows[n]["fastener_type"])
    assert kind("BATTERY_PLUG") == ("fastener", "plug") and kind("BATTERY_WIRES") == ("other", "cable")
    assert kind("BATTERY_SOCKET") == ("other", "soldered") and rows["BATTERY"]["material"] == "Li-ion"


# ------------------------------------------------------------------ a criterion that tells nothing
def test_a_criterion_that_is_the_same_for_all_parts_is_named(revs):
    s = revs["A"][0]
    rep = report(revs["A"])["parts"]
    same = {c for c in scoring.CRITERIA if len({p["criteria"][c]["score"] for p in rep.values()}) == 1}
    assert set(s["product"]["same_for_all"]) == same and "fastener_complexity" in same and "step_count" not in same
    assert any("fastener complexity" in r.lower() and "same" in r for r in s["confidence"]["reasons"])


# ------------------------------------------------------------------ filled-in constraints
@pytest.mark.parametrize("folder, rev", [("output", "A"), ("output", "B"), ("output", "C"), ("print/revA", "A"), ("print/revB", "B")])
def test_constraints_of_the_test_models_are_valid_and_leave_open_what_nobody_said(folder, rev):
    from core.units import load_for_bom
    stem = "print_" if folder.startswith("print") else ""
    at = ROOT / "assemblies" / folder
    parts = load_for_bom(at / f"appliance_{stem}rev{rev}.step", at / f"bom_{stem}rev{rev}.csv")
    cons = constraints.load(at / f"constraints_{stem}rev{rev}.yaml", parts)
    assert {x["part"] for x in cons["ports"]} == {"USB_PORT", "SWITCH"} and cons["parts"]["PCB"]["position"] == "movable"
    assert "cables" not in cons["complete"] and "keep_out" not in cons["complete"]
    assert not any({"min_screws", "snap_fit", "opening"} & set(r) for r in cons["parts"].values())
