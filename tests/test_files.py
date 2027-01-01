"""Whole-pipeline tests on the sample assemblies."""
import json

import pytest

from conftest import ROOT

OUT = "assemblies/output/"
needs_samples = pytest.mark.skipif(not (ROOT / "Dump/fan_unit.step").is_file(),
                                   reason="downloaded sample models are not in the repository")
REV = {r: (f"{OUT}appliance_rev{r}.step", f"{OUT}bom_rev{r}.csv") for r in "ABC"}


def comps(s):
    return {c["name"]: c for c in s["components"]}


@pytest.mark.parametrize("rev", ["A", "B", "C"])
def test_hand_derived_blockers(analysed, rev):
    _, out = analysed(*REV[rev])
    truth = json.loads((ROOT / OUT / f"ground_truth_rev{rev}.json").read_text(encoding="utf-8"))
    removal = json.loads((out / f"appliance_rev{rev}_removal.json").read_text(encoding="utf-8"))
    assert set(removal["matrix"]["BATTERY"]["+Z"]) == set(truth["direct_blockers_plus_z"])


def test_moving_the_pcb_improves_the_battery(analysed):
    a, b = (comps(analysed(*REV[r])[0])["BATTERY"] for r in "AB")
    assert (a["steps"], b["steps"]) == (17, 12)
    assert not a["gate"] and a["score"] == pytest.approx(76.8) and not b["gate"] and b["score"] == pytest.approx(82.9)


def test_bad_tool_access_is_found_and_costs_points(analysed):
    b, c = analysed(*REV["B"]), analysed(*REV["C"])
    truth = json.loads((ROOT / OUT / "ground_truth_revC.json").read_text(encoding="utf-8"))
    screws = json.loads((c[1] / "appliance_revC_clearance.json").read_text(encoding="utf-8"))["fasteners"]
    tight = {n: v for n, v in screws.items() if v["shaft_status"] != "ok"}
    no_hand = {n: v for n, v in screws.items() if v["hand_status"] != "ok"}
    for found, want, gap in ((tight, truth["tight_driver"], "shaft"), (no_hand, truth["no_room_for_hand"], "hand")):
        assert set(found) == set(want)
        for n, w in want.items():
            assert found[n][f"{gap}_limited_by"] == w["near"] and found[n][f"{gap}_gap_mm"] == pytest.approx(w["gap_mm"], abs=0.1)
    report = lambda r: json.loads((r[1] / r[0]["files"]["score"]).read_text(encoding="utf-8"))["parts"]["FAN"]
    # the driver gap costs 3, the hand 5, and the RIB also narrows the opening over the fan
    lost = [report(r)["criteria"]["ergonomics"]["score"] for r in (b, c)]
    assert lost[0] == 100 and lost[1] == pytest.approx(100 * report(c)["metrics"]["hand_share"] - 3 - 5, abs=0.1) and report(c)["metrics"]["hand_share"] < 1
    assert not any(v["shaft_status"] != "ok" or v["hand_status"] != "ok" for v in json.loads(
        (b[1] / "appliance_revB_clearance.json").read_text(encoding="utf-8"))["fasteners"].values())


@needs_samples
def test_fan_unit_scores_the_same_with_and_without_its_bom(analysed):
    with_bom = analysed("Dump/fan_unit.step", "Dump/fan_unit_bom.csv")[0]
    without = analysed("Dump/fan_unit.step")[0]
    assert with_bom["product"]["final_score"] == pytest.approx(90.2)
    assert without["product"]["final_score"] == pytest.approx(90.2, abs=0.3)      # the gasket counts as glued


@needs_samples
def test_air_purifier_batteries_are_sealed_in_their_bracket(analysed):
    """BRACKET is one solid block with two closed cavities (sections at seven heights show no opening). Until 31 December 2026
    the batteries were scored as if they could be separated from it by hand: 9 of 9 components, product 61.2."""
    s, _ = analysed("Dump/air_purifier.step", "Dump/air_purifier_bom.csv")
    p, c = s["product"], comps(s)
    assert (p["scored"], p["components"], p["final_score"], p["safety"]) == (7, 9, 49, "NOT CHECKED")
    for n in ("BATTERY_1", "BATTERY_2"):
        assert c[n]["status"] == "not_analysed" and "BRACKET" in c[n]["reason"]
    assert all(c[n]["status"] == "scored" for n in c if not n.startswith("BATTERY")) and "BATTERY_1" in p["capped"]["why"]


def test_every_score_is_explained_by_its_points(analysed):
    s, _ = analysed(*REV["A"])
    for c in s["components"]:
        lost = sum(x["lost"] for x in c["justification"]["losses"])
        assert c["gate"] or 100 - lost == pytest.approx(c["score"], abs=0.5)
        assert all(x["formula"] and x["why"] for x in c["justification"]["losses"])


def test_failed_part_has_a_reason_and_does_not_change_the_average():
    from core.scoring import rate_confidence, score_assembly
    import yaml
    rules = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
    box = [[0, 0, 0], [10, 10, 10]]
    info = {n: {"category": c, "bom": {}, "bounds": box}
            for n, c in (("BASE", "structure"), ("FAN", "component"), ("PCB", "component"))}
    good = {"ok": True, "error": None, "steps": [{"part": "FAN", "direction": "+Z", "with": [], "was_blocked_by": []}]}
    bad = {"ok": False, "steps": [], "error": "PCB: every direction is blocked by the fixed base"}
    run = lambda plans: score_assembly(info, plans, {"edges": [], "nodes": []}, rules, ["BASE"], {})
    rep, only_good = run({"FAN": good, "PCB": bad}), run({"FAN": good})
    assert rep["product"]["final_score"] == only_good["product"]["final_score"]
    assert rep["parts"]["PCB"]["final_score"] is None and "straight line" in rep["parts"]["PCB"]["reason"]
    assert rate_confidence(rep, rules, [], [], 3, [])["level"] == "Low"
    assert run({"PCB": bad})["product"]["final_score"] is None


def test_comparison_dashboard_copes_with_missing_scores(analysed):
    from core.dashboard import build_dashboard
    a, b = (json.loads((analysed(*REV[r])[1] / f"appliance_rev{r}_score.json").read_text(encoding="utf-8")) for r in "AB")
    b["parts"]["FAN"].update(final_score=None, criteria={}, metrics={})
    assert "not comparable" in build_dashboard(a, b)
