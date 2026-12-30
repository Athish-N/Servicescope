"""Phase 2: repair times from published values, every number with its source, nothing counted twice."""
import copy
import json

import numpy as np
import pytest
import trimesh
import yaml

from conftest import ROOT
from core.scoring import score_assembly

RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
REV = {r: (f"assemblies/output/appliance_rev{r}.step", f"assemblies/output/bom_rev{r}.csv") for r in "ABC"}
BOX = [[0, 0, 0], [9, 9, 9]]


def row(category, kind="", size="M3", drive="Phillips", thread=(3, 5), **bom):
    screw = category == "fastener"
    return {"category": category, "bounds": BOX, "thread": thread if screw else None,
            "bom": {"fastener_type": kind, "fastener_size": size if screw else "", "drive": drive if screw else "", **bom}}


def step(part, direction="+Z", **more):
    return {"part": part, "direction": direction, "with": [], "was_blocked_by": [], **more}


def score(steps, rules=RULES, edges=(), clearance=None, mass=None, **info):
    """The report of one component T; info: the other parts."""
    info = {"T": row("component"), "BASE": row("structure"), **info}
    plan = {"T": {"ok": True, "error": None, "steps": [*steps, step("T")]}}
    contacts = {"nodes": [], "edges": [{"a": a, "b": b} for a, b in edges]}
    rep = score_assembly(info, plan, contacts, rules, ["BASE"], {}, clearance=clearance, mass=mass)
    return rep["parts"]["T"]


def seconds(*a, **k):
    return score(*a, **k)["metrics"]["removal_s"]


# ---------------------------------------------------------------- the published table
def test_values_are_those_of_the_published_table():
    """Table 4 and 5 of doi 10.1007/s13243-023-00124-1, which cites the eDiM reports."""
    want = {"tool_change": 1.4, "hidden": 3.6, "turn": 1.8, "turn_heavy": 3.6, "position": 1.4, "remove": 1.4,
            "screw_short": 5.0, "screw_medium": 5.8, "screw_long": 7.2, "clip": 1.1, "plug": 0.4}
    assert {k: RULES["times"][k]["s"] for k in want} == want
    assert all("Table" in RULES["times"][k]["source"] for k in want)
    guesses = set(RULES["times"]) - set(want)
    assert guesses and all(RULES["times"][k]["source"].startswith("Team assumption") for k in guesses)


def test_one_screw_adds_up():
    # pick up the driver 1.4, put it on the screw 1.4, loosen and remove 5.0; lift the part 1.4
    assert seconds([step("S")], S=row("fastener", "screw")) == pytest.approx(9.2)
    assert seconds([]) == pytest.approx(1.4)


def test_a_rivet_is_slower_than_any_screw():
    rivet = seconds([step("F")], F=row("fastener", "rivet"))
    assert all(rivet > seconds([step("F")], F=row("fastener", "screw", thread=t)) for t in ((3, 5), (3, 8), (3, 14), (8, 80), None))


@pytest.mark.parametrize("thread, extra", [((3, 5.9), 5.0), ((3, 7), 5.8), ((3, 12), 7.2), (None, 7.2)])
def test_longer_screws_take_longer(thread, extra):
    assert seconds([step("S")], S=row("fastener", "screw", thread=thread)) == pytest.approx(4.2 + extra)


def test_tools_turns_plugs_and_hidden_screws():
    S = {"S1": row("fastener", "screw"), "S2": row("fastener", "screw")}
    base = seconds([step("S1"), step("S2")], **S)
    assert seconds([step("S1"), step("S2")], S1=S["S1"], S2=row("fastener", "screw", drive="Torx")) == pytest.approx(base + 1.4)
    assert seconds([step("S1", "-Z"), step("S2")], **S) == pytest.approx(base + 1.8)
    assert seconds([step("S1", "-Z"), step("S2")], mass=3, **S) == pytest.approx(base + 3.6)
    assert seconds([step("S1"), step("S2", unplug=["W"])], W=row("component", "cable"), **S) == pytest.approx(base + 1.8)
    hidden = {"fasteners": {"S1": {"shaft_status": "blocked", "hand_status": "ok", "shaft_limited_by": "T", "shaft_gap_mm": -1}}}
    assert seconds([step("S1"), step("S2")], clearance=hidden, **S) == pytest.approx(base + 3.6)


def test_glue_costs_time_only_where_it_holds_something_else():
    pad = row("other", "adhesive")
    lid = step("LID", **{"with": ["PAD"]})
    alone = seconds([lid], LID=row("structure"), PAD=pad, edges=[("LID", "PAD")])
    both = seconds([lid], LID=row("structure"), PAD=pad, edges=[("LID", "PAD"), ("PAD", "BASE")])
    assert both == pytest.approx(alone + RULES["times"]["glue"]["s"])


def test_every_second_has_a_line_and_a_source(analysed):
    s, out = analysed(*REV["A"])
    for c in s["components"]:
        t = c["time"]
        assert sum(r["total_s"] for r in t["rows"]) == pytest.approx(t["removal_s"], abs=0.05)
        assert all(r["source"] and r["count"] > 0 for r in t["rows"])
        assert t["reassembly_s"] and "not calibrated" in t["reassembly_note"]
    assert "Reassembly" in next(out.glob("*_report.txt")).read_text(encoding="utf-8")


def test_reassembly_is_not_part_of_the_score():
    r = copy.deepcopy(RULES)
    r["repair_time"]["reassembly_factor"] = 5
    S = {"S": row("fastener", "screw")}
    assert score([step("S")], r, **S)["final_score"] == score([step("S")], **S)["final_score"]


@pytest.mark.parametrize("size, thread, mass, word", [("M8", (8, 10), None, "M8"), ("M3", (3, 40), None, "long"), ("M3", (3, 5), 9, "4 kg")])
def test_outside_the_table_there_is_a_warning(size, thread, mass, word):
    assert word in " ".join(score([step("S")], S=row("fastener", "screw", size, thread=thread), mass=mass)["metrics"]["time_warnings"])


def test_inside_the_table_there_is_no_warning():
    assert not score([step("S")], S=row("fastener", "screw"), mass=1)["metrics"]["time_warnings"]


def test_thread_is_measured_from_the_shape():
    from core.edim import thread_of
    from core.loader import Part
    rod = trimesh.creation.cylinder(radius=1.5, height=8, sections=48)
    head = trimesh.creation.cylinder(radius=2.8, height=2, sections=48)
    head.apply_translation([0, 0, 5])
    p = Part(0, "S", None, trimesh.util.concatenate([rod, head]), {"category": "fastener", "fastener_type": "screw"})
    assert thread_of(p) == pytest.approx((3, 8), abs=0.1)


# ---------------------------------------------------------------- nothing counted twice
def changed(a, b):
    return {c for c in a["criteria"] if a["criteria"][c]["score"] != b["criteria"][c]["score"]}


def test_each_thing_moves_its_own_criterion_and_the_time():
    S = {f"S{i}": row("fastener", "screw") for i in range(6)}
    few, many = (score([step(n) for n in list(S)[:k]], **S) for k in (2, 6))
    assert changed(few, many) == {"repair_time"}                                    # more of the same screws
    lid = score([step("LID"), *(step(n) for n in list(S)[:2])], LID=row("structure"), **S)
    assert changed(few, lid) == {"access", "repair_time"}                           # one more cover
    fan = score([step("FAN"), *(step(n) for n in list(S)[:2])], FAN=row("component"), **S)
    assert changed(few, fan) == {"replaceability", "repair_time"}                   # one more working part
    hard = score([step(n) for n in list(S)[:2]], **{**S, "S0": row("fastener", "screw", drive="security"),
                                                    "S1": row("fastener", "screw", drive="security")})
    assert changed(few, hard) == {"fastener_complexity"}                            # the same number, harder ones
    turned = score([step("S0", "-Z"), step("S1")], **S)
    assert changed(few, turned) == {"step_count", "repair_time"}                    # the product has to be turned


# ---------------------------------------------------------------- safety beside the score
def test_safety_is_pass_fail_or_not_checked(analysed):
    a, b = analysed(*REV["A"])[0], analysed(*REV["B"])[0]
    part = lambda s, n: next(c for c in s["components"] if c["name"] == n)
    assert a["product"]["safety"] == "FAIL" and part(a, "BATTERY")["safety"] == "FAIL" and part(a, "BATTERY")["score"] == 30
    assert b["product"]["safety"] == "PASS" and part(b, "BATTERY")["safety"] == "PASS"
    assert part(b, "FAN")["safety"] is None                                         # no rule applies to a fan
    assert score([])["safety"] is None


def test_a_battery_that_could_not_be_analysed_is_never_a_pass():
    info = {"BATTERY": row("component", material="Li-ion"), "FAN": row("component"), "BASE": row("structure")}
    plans = {"BATTERY": {"ok": False, "steps": [], "error": "stuck"}, "FAN": {"ok": True, "error": None, "steps": [step("FAN")]}}
    rep = score_assembly(info, plans, {"nodes": [], "edges": []}, RULES, ["BASE"], {})
    assert rep["product"]["safety"] == "NOT CHECKED"


# ---------------------------------------------------------------- where the numbers come from
def test_every_number_in_the_rules_has_a_basis():
    from core.scoring import basis
    listed = basis(RULES)
    assert all(b["what"] and b["basis"] and b["value"] != "" for b in listed)
    paths = [b["path"] for b in listed]

    def leaves(at, path):
        if isinstance(at, dict):
            for k, v in at.items():
                yield from leaves(v, f"{path}.{k}" if path else str(k))
        elif isinstance(at, list) and at and isinstance(at[0], dict):
            for x in at:
                yield from leaves(x, path)
        elif isinstance(at, (int, float)) and not isinstance(at, bool):
            yield path
    bare = {p for p in leaves(RULES, "") if not any(p == b or p.startswith(b + ".") for b in paths)}
    assert not bare


# ---------------------------------------------------------------- standards view
def test_standards_view_follows_the_regulation():
    from core.standards import view
    S = {f"S{i}": row("fastener", "screw") for i in range(3)}
    v = lambda *a, **k: score(*a, **k)["standards"]
    x = v([step("LID"), step("S0"), step("S1"), step("S2")], LID=row("structure"), **S)
    # steps: LID off, driver picked up, T off. Screws of the same tool are not steps of their own
    assert (x["depth"]["steps"], x["depth"]["points"]) == (3, 4)
    assert x["fasteners"]["points"] == 5 and x["tools"]["points"] == 4
    assert v([])["tools"]["points"] == 5 and v([])["depth"]["points"] == 5
    assert v([step("S0")], S0=row("fastener", "screw", drive="security"))["tools"]["points"] == 1
    assert v([step("S0")], S0=row("fastener", "rivet"))["fasteners"]["points"] == 1
    text = json.dumps(x).lower()
    assert "2023/1669" in text and "aligned with" in text and "certified" not in text.replace("not certified", "")
    from core.standards import depth_points
    assert [depth_points(n) for n in (2, 3, 5, 6, 10, 11, 15, 16)] == [5, 4, 4, 3, 3, 2, 2, 1]


# ---------------------------------------------------------------- sensitivity
def test_sensitivity_brackets_the_score_and_repeats(analysed):
    from core.sensitivity import cases, report
    rep = json.loads(next(analysed(*REV["B"])[1].glob("*_score.json")).read_text(encoding="utf-8"))
    r = report(rep, RULES)
    assert r == report(rep, RULES) == rep["sensitivity"]
    assert r["low"] <= rep["product"]["final_score"] <= r["high"] and r["high"] > r["low"]
    base = cases(rep, RULES)[0]
    assert base["product"] == pytest.approx(rep["product"]["final_score"], abs=0.1)
    assert r["cases"] == len(cases(rep, RULES)) - 1 >= 18 and 0 <= r["order_changed"] <= r["cases"]


def test_safety_limit_holds_in_every_case(analysed):
    from core.sensitivity import cases
    rep = json.loads(next(analysed(*REV["A"])[1].glob("*_score.json")).read_text(encoding="utf-8"))
    assert all(c["parts"]["BATTERY"] <= 30 for c in cases(rep, RULES))


def test_comparison_says_how_often_the_winner_wins(analysed):
    from core.sensitivity import winner
    a, b = (json.loads(next(analysed(*REV[r])[1].glob("*_score.json")).read_text(encoding="utf-8")) for r in "AB")
    w = winner(a, b, RULES)
    assert w["b_better"] == w["cases"]


# ---------------------------------------------------------------- calibration and learned correction
def trial_table(n, times=3, factor=1.5):
    est = np.linspace(0.5, 3, n)
    return [(f"P{i}", float(e), [float(e) * factor * f for f in (0.95, 1.0, 1.05)[:times]]) for i, e in enumerate(est)]


def test_calibration_needs_enough_trials():
    from core.timemodel import fit_factor
    assert fit_factor(trial_table(6))["factor"] == pytest.approx(1.5, abs=0.02)
    assert fit_factor(trial_table(5))["factor"] is None and "5 of at least 6" in fit_factor(trial_table(5))["status"]
    assert fit_factor(trial_table(8, times=2))["factor"] is None
    noise = [(f"P{i}", 1.0, [m] * 3) for i, m in enumerate((0.2, 5, 0.3, 4, 0.25, 6))]
    assert fit_factor(noise)["factor"] is None                                      # no better than without


def test_calibration_changes_the_time_and_is_named(tmp_path, monkeypatch):
    from core import pipeline
    from core.timemodel import fit_factor
    f = tmp_path / "time_factor.json"
    monkeypatch.setattr(pipeline, "TIME_FACTOR", f)
    go = lambda: pipeline.run_pipeline(ROOT / REV["B"][0], tmp_path / "r", ROOT / REV["B"][1])
    before = go()
    f.write_text(json.dumps(fit_factor(trial_table(6))), encoding="utf-8")
    after = go()
    assert after["components"][0]["minutes"] == pytest.approx(1.5 * before["components"][0]["minutes"], rel=0.03)
    assert any("calibrated" in r.lower() for r in after["confidence"]["reasons"])
    f.write_text(json.dumps({"factor": 3.0}), encoding="utf-8")                     # no proof of its trials
    assert go()["components"][0]["minutes"] == before["components"][0]["minutes"]


def test_learned_correction_is_off_unless_its_checks_passed():
    from core.edim import VERSION
    from core.timemodel import usable
    good = {"model": 1, "estimate": VERSION, "report": {"status": "TRAINED", "items_train": 12, "loo_gain": 0.2}}
    assert usable(good) is None
    for bad in ({"estimate": None}, {"report": {"status": "TRAINED", "items_train": 5, "loo_gain": 0.2}},
                {"report": {"status": "TRAINED", "items_train": 12, "loo_gain": 0.01}}, {"report": {}}):
        assert usable({**good, **bad})


def test_service_records_are_shown_but_not_mixed_with_bench_time():
    """A record covers the whole repair, the estimate only the removal on the bench."""
    info = {"FAN": row("component"), "BASE": row("structure")}
    plans = {"FAN": {"ok": True, "error": None, "steps": [step("FAN")]}}
    run = lambda s: score_assembly(info, plans, {"nodes": [], "edges": []}, RULES, ["BASE"], {}, service=s)["parts"]["FAN"]
    rec = run({"FAN": {"n_records": 3, "median_min": 21.0, "mean_min": 22.0, "sources": [], "tickets": []}})
    assert rec["metrics"]["recorded_min"] == 21 and rec["criteria"]["repair_time"]["score"] == run({})["criteria"]["repair_time"]["score"]
