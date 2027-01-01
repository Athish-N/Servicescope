"""One test or more for every bug found in the audit of 2026-12-30."""
import copy
import csv
import io
import threading
import time

import cadquery as cq
import numpy as np
import pytest
import yaml

import app as web
from conftest import ROOT
from core import memory, validate
from core.loader import clean_row, load_assembly
from core.pipeline import PipelineError, run_pipeline
from core.planner import AXES, Planner
from core.scoring import check_rules, check_safety

STEP, BOM = ROOT / "assemblies/output/appliance_revA.step", ROOT / "assemblies/output/bom_revA.csv"
AIR, AIR_BOM = ROOT / "Dump/air_purifier.step", ROOT / "Dump/air_purifier_bom.csv"
RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))


def rebuild(folder, change, step=STEP, bom=BOM, **rows):
    """Save a changed copy of a model. change(part) returns its new shape, or None to leave it out.
    rows: {part name: {BOM column: value}}."""
    a = cq.Assembly(name="changed")
    for p in load_assembly(step, bom, shapes=True)[0]:
        shape = change(p)
        if shape is not None:
            a.add(cq.Workplane().newObject([shape]), name=p.name)
    a.export(str(folder / "m.step"))
    with open(bom, encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    with open(folder / "b.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, table[0])
        w.writeheader()
        w.writerows({**r, **rows.get(r["instance"], {})} for r in table)
    return folder / "m.step", folder / "b.csv"


def reasons(summary):
    return " | ".join(summary["confidence"]["reasons"])


def part(summary, name):
    return next(c for c in summary["components"] if c["name"] == name)


# ---------------------------------------------------------------- 1: battery material
@pytest.mark.parametrize("text", ["Lithum", "Li-on cell", "Lion", "LCO", "???"])
def test_unknown_battery_material_keeps_the_safety_rules_on(text):
    row, note = clean_row({"instance": "BATTERY", "category": "component", "material": text})
    assert row["material"] == "Li-ion" and text in note


@pytest.mark.parametrize("text", ["NiMH", "Ni-Cd", "Alkaline", "lead acid", "not lithium", "Zinc carbon"])
def test_known_other_battery_materials_are_kept(text):
    assert clean_row({"instance": "BATTERY", "category": "component", "material": text}) == \
        ({"instance": "BATTERY", "category": "component", "material": text, "fastener_type": ""}, None)


def test_battery_typo_does_not_raise_the_score(tmp_path):
    bom = tmp_path / "b.csv"
    bom.write_text(BOM.read_text(encoding="utf-8").replace("Li-ion", "Lithum"), encoding="utf-8")
    s = run_pipeline(STEP, tmp_path / "r", bom)
    assert s["product"]["final_score"] == pytest.approx(82.5) and part(s, "BATTERY")["safety"] == "PASS"
    assert "Lithum" in reasons(s) and s["confidence"]["level"] != "High"


def test_battery_listed_as_housing_is_questioned(tmp_path):
    s = run_pipeline(*_paths(tmp_path, BATTERY={"category": "structure"}))
    assert "BATTERY" in reasons(s) and s["confidence"]["level"] != "High"


def _paths(folder, **rows):
    step, bom = rebuild(folder, lambda p: p.shape, **rows)
    return step, folder / "r", bom


# ---------------------------------------------------------------- 2: solids that cannot be read
@pytest.mark.parametrize("bom", [None, BOM])
def test_unreadable_solids_stop_the_product_score(tmp_path, bom):
    f = tmp_path / "damaged.step"
    f.write_text(STEP.read_text(encoding="utf-8").replace("MANIFOLD_SOLID_BREP", "MANIFOLD_SOLID_BREX", 3), encoding="utf-8")
    for _ in range(2):                                 # the second time it comes from the cache
        s = run_pipeline(f, tmp_path / "r", bom)
        assert s["product"]["final_score"] is None and s["confidence"]["level"] == "Low"
        assert all(n in reasons(s) for n in ("BASE", "COVER", "GASKET"))


# ---------------------------------------------------------------- 3: safety rule and joined parts
INFO = {n: {"category": c, "bom": {"material": m}} for n, c, m in
        (("BATTERY", "component", "Li-ion"), ("PCB", "component", ""), ("TRAY", "structure", ""))}


def test_battery_that_comes_out_with_the_board_breaks_the_rule():
    m = {n: {d: ["BASE"] for d in AXES} for n in ("BATTERY", "PCB")}
    m["BATTERY"]["+Z"], m["PCB"]["+Z"] = ["PCB"], ["BATTERY"]
    plan = Planner(m, {"BASE"}, {}, {}, {n: [0, 0, 0] for n in ("BATTERY", "PCB", "BASE")}).plan("BATTERY")
    assert plan["steps"][-1]["unit"] == ["PCB"]
    assert [v["id"] for v in check_safety("BATTERY", INFO, plan["steps"], RULES)] == ["S1"]


def test_battery_in_a_module_with_a_board_breaks_the_rule():
    steps = [{"part": "TRAY", "with": [], "module": ["BATTERY", "PCB", "TRAY"]}, {"part": "BATTERY", "with": []}]
    assert [v["id"] for v in check_safety("BATTERY", INFO, steps, RULES)] == ["S1"]


def test_battery_with_its_tray_does_not_break_the_rule():
    assert not check_safety("BATTERY", INFO, [{"part": "BATTERY", "with": ["TRAY"], "unit": ["TRAY"]}], RULES)


# ---------------------------------------------------------------- 4: nothing holds the part
def test_parts_that_nothing_holds_are_reported(tmp_path):
    s = run_pipeline(*_missing(tmp_path, "PCB_SCREW"))
    assert "PCB" in reasons(s) and "Nothing in the CAD file holds" in reasons(s)
    assert s["confidence"]["level"] != "High"


def test_model_without_screws_is_low_confidence(tmp_path):
    s = run_pipeline(*_missing(tmp_path, "SCREW"))     # two clips are left
    assert "COVER" in reasons(s) and s["confidence"]["level"] == "Low"


def _missing(folder, word):
    step, bom = rebuild(folder, lambda p: None if word in p.name else p.shape)
    return step, folder / "r", bom


# ---------------------------------------------------------------- 5: turned models
downloaded = pytest.mark.skipif(not AIR.is_file(), reason="the sample models in Dump/ are not part of the project")


@pytest.mark.parametrize("model, parts, axis, angle", [
    (STEP, BOM, (1, 0, 0), 10), (STEP, BOM, (0, 0, 1), 45), (STEP, BOM, (1, 2, 3), 33),
    pytest.param(AIR, AIR_BOM, (1, 0, 0), 10, marks=downloaded), pytest.param(AIR, AIR_BOM, (0, 0, 1), 45, marks=downloaded),
    pytest.param(AIR, AIR_BOM, (1, 2, 3), 33, marks=downloaded)])
def test_a_turned_model_gets_the_same_score(tmp_path, analysed, model, parts, axis, angle):
    want = analysed(model, parts)[0]
    step, bom = rebuild(tmp_path, lambda p: p.shape.rotate(cq.Vector(), cq.Vector(*axis), angle), model, parts)
    s = run_pipeline(step, tmp_path / "r", bom)
    assert s["product"]["final_score"] == pytest.approx(want["product"]["final_score"], abs=0.3)
    assert s["confidence"]["level"] == want["confidence"]["level"] and "turned" in reasons(s)


def test_fixed_file_of_a_turned_model_keeps_its_position(tmp_path):
    step, bom = rebuild(tmp_path, lambda p: p.shape.rotate(cq.Vector(), cq.Vector(0, 0, 1), 45))
    p = next(p for p in load_assembly(step, bom, shapes=True)[0] if p.name == "PCB")
    corners = np.array([v.toTuple() for v in p.shape.Vertices()])
    assert np.allclose((corners @ p.turn.T).min(axis=0), p.bounds[0], atol=0.2)        # file -> lined up


# ---------------------------------------------------------------- 6, 7, 11: tool room
def headless(p):
    if not p.name.startswith("PCB_SCREW"):
        return p.shape
    lo, hi = p.bounds
    x, y, _ = (lo + hi) / 2
    return cq.Workplane("XY", origin=(x, y, lo[2])).circle(1.25).extrude(hi[2] - lo[2]).val()


def test_headless_screws_are_checked_too(tmp_path):
    step, bom = rebuild(tmp_path, headless)
    assert run_pipeline(step, tmp_path / "r", bom)["clearance"]["checked"] == 16


def test_cable_over_a_screw_is_reported(tmp_path):
    screw = next(p for p in load_assembly(STEP, BOM)[0] if p.name == "PCB_SCREW_1").bounds
    x, y, _ = screw.mean(axis=0)
    wire = cq.Workplane("XY", origin=(x, y, screw[1][2] + 3)).circle(6).extrude(4).val()
    step, bom = rebuild(tmp_path, lambda p: p.shape.fuse(wire) if p.name == "HARNESS" else p.shape,
                        HARNESS={"fastener_type": "cable"})
    s = run_pipeline(step, tmp_path / "r", bom)
    assert "HARNESS" in reasons(s) and "PCB_SCREW_1" in reasons(s) and s["confidence"]["level"] != "High"


def _block(lo, hi, category, kind="", size="M3"):
    b = cq.Workplane("XY").box(*np.subtract(hi, lo), centered=False).translate(tuple(lo)).val()
    v, f = b.tessellate(0.1)
    return {"verts": np.array([p.toTuple() for p in v]), "faces": np.array(f), "category": category,
            "bom": {"fastener_type": kind, "fastener_size": size, "drive": "Phillips"}, "geom": None, "matrix": None,
            "axis": (np.array([0, 0, 1.0]), [1]) if kind == "screw" else None}


def test_a_part_that_is_already_off_does_not_block_the_screwdriver():
    from core.clearance import evaluate_clearance
    parts = {"S": _block((-1, -1, 0), (1, 1, 10), "fastener", "screw"), "LID": _block((2, -20, 30), (40, 20, 32), "structure"),
             "A": _block((-5, -5, -5), (5, 5, 0), "component"), "B": _block((50, -5, -5), (60, 5, 0), "component")}
    step = lambda n, blk=(): {"part": n, "direction": "+Z", "was_blocked_by": list(blk), "with": []}
    plan = lambda *steps: {"ok": True, "steps": list(steps)}
    res = evaluate_clearance(parts, {"plans": {"A": plan(step("LID"), step("S"), step("A"))}, "attached": {}}, RULES)
    assert res["fasteners"]["S"]["shaft_status"] == "ok"
    # another plan leaves the lid on: there it is in the way, and only there
    res = evaluate_clearance(parts, {"plans": {"A": plan(step("LID"), step("S"), step("A")), "B": plan(step("S"), step("B"))},
                                     "attached": {}}, RULES)
    assert res["by_component"]["A"]["S"]["shaft_status"] == "ok"
    assert res["fasteners"]["S"]["shaft_status"] != "ok" and res["fasteners"]["S"]["shaft_limited_by"] == "LID"


# ---------------------------------------------------------------- hands: grip, clips and plugs
def test_room_for_fingers_is_checked():
    from core.clearance import evaluate_clearance
    wall = lambda x: _block((x, -30, 0), (x + 2, 30, 60), "structure")
    end = lambda y: _block((-30, y, 0), (30, y + 2, 60), "structure")
    parts = {"PUMP": _block((-10, -10, 0), (10, 10, 20), "component"), "CLIP": _block((-2, 11, 0), (2, 13, 5), "fastener", "clip"),
             "W1": wall(-14), "W2": wall(12), "E1": end(-14), "E2": end(14),
             "WIRE": _block((9, -1, 5), (11, 1, 7), "component", "cable")}
    removal = {"attached": {}, "plans": {"PUMP": {"ok": True, "steps": [
        {"part": "CLIP", "direction": "+Z", "was_blocked_by": [], "with": []},
        {"part": "PUMP", "direction": "+Z", "was_blocked_by": [], "with": [], "unplug": ["WIRE"]}]}}}
    found = {r["what"] for r in evaluate_clearance(parts, removal, RULES)["reach"]["PUMP"]}
    assert found == {"grip", "clip", "plug"}
    for n in ("W1", "W2", "E1", "E2"):
        parts.pop(n)
    assert not evaluate_clearance(parts, removal, RULES)["reach"].get("PUMP")


# ---------------------------------------------------------------- 8, 9, 10: web page
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS", tmp_path)
    monkeypatch.setattr(web, "LEARNED", tmp_path / "learned_parts.json")
    return web.app.test_client()


def finished(client):
    job = client.post("/run", data={"step": (io.BytesIO(STEP.read_bytes()), "a.step"), "bom": (io.BytesIO(BOM.read_bytes()), "b.csv")},
                      content_type="multipart/form-data").location.split("/")[-1]
    while client.get(f"/status/{job}").get_json()["state"] == "running":
        time.sleep(0.1)
    return job


def at_once(n, work):
    gate, out = threading.Barrier(n), []

    def go():
        gate.wait()
        out.append(work())
    threads = [threading.Thread(target=go) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def test_many_clicks_start_one_analysis(client, monkeypatch):
    job, runs, real = finished(client), [], web.pipeline.analyse

    def slow(*a, **k):
        runs.append(1)
        time.sleep(0.5)
        return real(*a, **k)
    monkeypatch.setattr(web.pipeline, "analyse", slow)
    codes = at_once(6, lambda: web.app.test_client().post(f"/confirm/{job}", json={"types": {}}).status_code)
    while client.get(f"/status/{job}").get_json()["state"] == "running":
        time.sleep(0.1)
    assert sorted(codes) == [200] + [409] * 5 and len(runs) == 1


def test_auto_fix_is_one_background_job_with_a_time_limit(client, monkeypatch):
    job, calls, go_on, ended = finished(client), [], threading.Event(), []

    class Fake:
        def __init__(self, cmd, **k):
            self.cmd = cmd

        def communicate(self, timeout=None):
            calls.append(timeout)
            go_on.wait(10)
            raise web.subprocess.TimeoutExpired(self.cmd, timeout or 0)
    monkeypatch.setattr(web.subprocess, "Popen", Fake)
    monkeypatch.setattr(web, "_kill", ended.append)
    assert client.get(f"/fix/{job}").get_json()["state"] == "none" and not calls         # looking starts nothing
    assert {r.status_code for r in (client.post(f"/fix/{job}"), client.post(f"/fix/{job}"))} == {202}
    now = client.get(f"/fix/{job}").get_json()
    assert now["state"] == "running" and now["message"]
    assert client.post(f"/confirm/{job}", json={"types": {}}).status_code == 409         # its files are in use
    go_on.set()
    while client.get(f"/fix/{job}").get_json()["state"] == "running":
        time.sleep(0.05)
    assert len(calls) == len(ended) == 1 and calls[0] and "too long" in client.get(f"/fix/{job}").get_json()["error"]


def test_other_websites_are_refused(client):
    form = lambda: {"step": (io.BytesIO(b"x"), "a.stl")}
    assert client.post("/run", data=form(), headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.post("/run", data=form(), headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/run", data=form(), headers={"Origin": "http://localhost"}).status_code == 400      # ours, wrong file
    assert client.get("/", headers={"Host": "127.0.0.1:5000"}).status_code == 200


# ---------------------------------------------------------------- 12: rules file
@pytest.mark.parametrize("path, value", [
    (("access", "per_obstructing_part"), -25), (("safety", "gate", "cap"), 300), (("repair_time", "part_lift_min"), "abc"),
    (("bands",), [{"min": 75, "label": "Good"}]), (("repair_frequency", "min_records"), 0),
    (("clearance", "penalties", "per_shaft_blocked"), float("nan")), (("safety", "gate", "enabled"), "maybe"),
    (("fastener_complexity", "type_weight", "screw"), -1)])
def test_bad_values_in_the_rules_are_refused(path, value):
    r = copy.deepcopy(RULES)
    check_rules(r)
    at = r
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = value
    with pytest.raises(ValueError, match=str(path[-1])):
        check_rules(r)


def test_missing_rule_is_named():
    r = copy.deepcopy(RULES)
    del r["ergonomics"]["arm_opening_mm"]
    with pytest.raises(ValueError, match="arm_opening_mm"):
        check_rules(r)


# ---------------------------------------------------------------- 13: validation needs enough data
def _items(n):
    return {("A", f"P{i}"): dict(tool_score=i, baseline_score=-i, gate=False, est_min=5, required_parts={"X"}) for i in range(n)}


def _ratings(n, reviewers=("R1", "R2", "R3"), value=lambda i: 1 + i % 10):
    return [dict(revision="A", component=f"P{i}", reviewer=r, ease_1_to_10=str(value(i))) for r in reviewers for i in range(n)]


def test_too_little_data_is_never_met(capsys):
    items = _items(3)
    validate.print_report({"experts": validate.analyze_experts(items, _ratings(3)),
                           "trials": validate.analyze_trials(items, [dict(revision="A", component="P0", minutes="5")]),
                           "truth": validate.analyze_truth(items, [dict(revision="A", component="P0", part="X")])})
    text = capsys.readouterr().out
    assert "MET" not in text.replace("NOT MET", "") and text.count("TOO LITTLE DATA") == 3


def test_enough_data_gets_a_verdict(capsys):
    items = _items(10)
    trials = [dict(revision="A", component=f"P{i}", minutes="5") for i in range(10) for _ in range(3)]
    truth = [dict(revision="A", component=f"P{i}", part="X") for i in range(10)]
    validate.print_report({"experts": validate.analyze_experts(items, _ratings(10)), "trials": validate.analyze_trials(items, trials),
                           "truth": validate.analyze_truth(items, truth)})
    assert capsys.readouterr().out.count("-> MET") == 3


def test_ratings_outside_the_scale_are_left_out():
    res = validate.analyze_experts(_items(10), _ratings(10, value=lambda i: 999 if i == 0 else i))
    assert res["consensus"]["n_items"] == 9 and res["out_of_range"] == 3


# ---------------------------------------------------------------- 14: base, 15: memory
def test_battery_cannot_be_the_base(tmp_path, client):
    with pytest.raises(PipelineError, match="BATTERY"):
        run_pipeline(STEP, tmp_path / "r", BOM, fixed="BATTERY")
    job = finished(client)
    r = client.post(f"/confirm/{job}", json={"types": {}, "fixed": "BATTERY"})
    assert r.status_code == 400 and "BATTERY" in r.get_json()["error"]
    assert client.get(f"/status/{job}").get_json()["state"] == "done"                    # the page can go on


def test_other_component_as_base_is_reported(tmp_path):
    s = run_pipeline(STEP, tmp_path / "r", BOM, fixed="PCB")
    assert "PCB" in reasons(s) and s["confidence"]["level"] != "High"


def test_corrections_saved_at_the_same_time_are_all_kept(tmp_path):
    parts = [p for p in load_assembly(STEP, BOM)[0] if p.name in ("PCB", "BATTERY", "FAN", "COVER", "BASE", "HARNESS")]
    for n in range(5):
        store, todo = tmp_path / f"{n}.json", list(parts)
        at_once(6, lambda: (lambda p: memory.learn([(p, p.bom)], "x", store))(todo.pop()))
        assert len(memory.load(store)) == 6
