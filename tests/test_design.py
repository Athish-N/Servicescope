"""Repair frequency in the score, and moves that respect the rest of the design."""
import csv

import numpy as np
import pytest
import trimesh
import yaml

from conftest import ROOT
from core import design
from core.autofix import find_fixes
from core.loader import Part, clean_row
from core.scoring import check_rules
from core.units import load_for_bom

RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "assemblies/output"


def box(name, lo, hi, category="component", **bom):
    m = trimesh.creation.box(bounds=np.array([lo, hi], float))
    return Part(0, name, None, m, bom={"category": category, **bom})


def bom_with(folder, rev, **changes):
    """The parts list of a version with extra columns filled in: PART={"position": "locked"}."""
    rows = list(csv.DictReader(open(OUT / f"bom_rev{rev}.csv", encoding="utf-8")))
    for r in rows:
        r.update({"repair": "", "position": "", "keep_near": "", **changes.get(r["instance"], {})})
    f = folder / "bom.csv"
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return f


def fixes(rev, bom=None):
    return find_fixes(load_for_bom(OUT / f"appliance_rev{rev}.step", bom or OUT / f"bom_rev{rev}.csv"), RULES, {"BASE"})


# ---------------------------------------------------------------- how often a part is repaired
def test_repair_rates_prefer_the_user_then_records_then_assumptions():
    rows = {"BATTERY_1": {}, "FAN": {}, "PCB": {}, "PACK": {"material": "Li-ion"}}
    level = lambda r: {n: x["level"] for n, x in r.items()}
    assert level(design.repair_rates(rows, RULES)) == {"BATTERY_1": "often", "FAN": "sometimes", "PCB": "rarely", "PACK": "often"}
    few = {"PCB": {"n_records": 3}}
    assert level(design.repair_rates(rows, RULES, few))["PCB"] == "rarely"
    records = {"PCB": {"n_records": 12}, "FAN": {"n_records": 6}}
    r = design.repair_rates({**rows, "PACK": {"repair": "sometimes"}}, RULES, records)
    assert (r["PCB"]["weight"], r["FAN"]["weight"], r["BATTERY_1"]["weight"], r["PACK"]["weight"]) == (3, 2, 1, 2)


def test_product_score_is_the_weighted_average(analysed):
    s, _ = analysed("assemblies/output/appliance_revA.step", "assemblies/output/bom_revA.csv")
    w = {"often": 3, "sometimes": 2, "rarely": 1}
    c = s["components"]
    assert {x["name"]: x["repair"]["level"] for x in c}["BATTERY"] == "often"
    by_hand = sum(w[x["repair"]["level"]] * x["score"] for x in c) / sum(w[x["repair"]["level"]] for x in c)
    assert s["product"]["final_score"] == pytest.approx(by_hand, abs=0.06)
    assert s["product"]["calculation"].endswith(f"= {s['product']['final_score']}")


def test_wrong_repair_weights_are_refused():
    for bad in ({"often": 3, "rarely": 1}, {"often": 3, "sometimes": 0, "rarely": 1}):
        with pytest.raises(ValueError, match="repair_frequency"):
            check_rules({**RULES, "repair_frequency": {"weights": bad}})


def test_parts_list_words():
    r = clean_row({"instance": "X", "category": "component", "repair": "High", "position": "Fixed"})[0]
    assert (r["repair"], r["position"]) == ("often", "locked")
    assert clean_row({"instance": "X", "category": "component", "repair": "?"})[0]["repair"] == ""


# ---------------------------------------------------------------- moves
def test_board_moves_with_its_standoffs():
    r = fixes("A")
    move = r["moves"][0]
    assert move["move"] == "PCB" and {f"STANDOFF_{i}" for i in range(1, 5)} <= set(move["with"])
    # 0.3 below version B: the battery wires are still drawn at the old place, through the moved board
    assert r["reachable"] == pytest.approx(82.2) and move["changes"]["BATTERY"]["score"][0] == 30
    assert any("HARNESS" in c for c in move["checks"])


def test_holder_stays_with_what_it_holds():
    r = fixes("B")
    assert not r["moves"] and r["reachable"] == r["score"]
    assert "no longer hold BATTERY" in next(x["why"] for x in r["refused"] if x["part"] == "BATTERY_BRACKET")


@pytest.mark.parametrize("change, reason", [
    ({"PCB": {"position": "locked"}}, "locked"),
    ({"PCB": {"keep_near": "FOOT_1; FOOT_2; FOOT_3; FOOT_4"}}, "must stay together"),
    ({"PCB": {"repair": "often"}, "BATTERY": {"repair": "rarely"}}, "repaired more often")])
def test_the_user_can_rule_a_move_out(tmp_path, change, reason):
    r = fixes("A", bom_with(tmp_path, "A", **change))
    assert not r["moves"] and reason in next(x["why"] for x in r["refused"] if x["part"] == "PCB")


# ---------------------------------------------------------------- openings and cooling
def housing(hole):
    """Four walls and two lids around 100 x 60 x 40; the wall at +X has a 20 x 10 opening if hole."""
    B = lambda n, lo, hi: box(n, lo, hi, "structure")
    parts = [B("FLOOR", (0, 0, 0), (100, 60, 2)), B("LID", (0, 0, 38), (100, 60, 40)), B("W1", (0, 0, 2), (2, 60, 38)),
             B("W2", (2, 0, 2), (98, 2, 38)), B("W3", (2, 58, 2), (98, 60, 38))]
    if not hole:
        return parts + [B("W4", (98, 0, 2), (100, 60, 38))]
    return parts + [B("W4A", (98, 0, 2), (100, 20, 38)), B("W4B", (98, 40, 2), (100, 60, 38)),
                    B("W4C", (98, 20, 2), (100, 40, 10)), B("W4D", (98, 20, 20), (100, 40, 38))]


@pytest.mark.parametrize("hole, x, locked", [(True, 97, True), (False, 97, False), (True, 60, False)])
def test_part_in_an_opening_is_locked(hole, x, locked):
    parts = housing(hole) + [box("BODY7", (x - 10, 21, 11), (x, 39, 19))]
    assert ("BODY7" in design.locked_parts(parts, RULES, {"FLOOR"})) == locked
    parts[-1].bom["position"] = "free"
    assert "BODY7" not in design.locked_parts(parts, RULES, {"FLOOR"})


def test_fan_is_kept_with_what_it_blows_at():
    fan, bat = box("FAN", (0, 0, 0), (10, 40, 40)), box("BATTERY", (25, 0, 0), (60, 40, 40), material="Li-ion")
    assert [p[:2] for p in design.keep_together([fan, bat], RULES)] == [("FAN", "BATTERY")]
    beside, far = box("BATTERY", (0, 60, 0), (10, 90, 40)), box("BATTERY", (80, 0, 0), (120, 40, 40))
    assert not design.keep_together([fan, beside], RULES) and not design.keep_together([fan, far], RULES)
    assert design.airflow([fan, box("PLATE", (15, 0, 0), (17, 40, 40), "structure"), bat], RULES) == {"FAN": {"PLATE"}}


def test_fan_must_keep_facing_what_it_cools():
    fan, at = box("FAN", (0, 0, 0), (10, 40, 40)), lambda x, y: box("BATTERY", (x, y, 0), (x + 30, y + 40, 40), material="Li-ion")
    apart = lambda new: design.pulled_apart((fan, at(20, 0)), (fan, new), RULES)
    assert not apart(at(20, 5)) and not apart(at(15, 0))
    assert apart(at(20, 25)) and apart(at(40, 0))


def test_battery_that_gets_closer_to_a_motor_is_reported():
    motor = box("MOTOR", (0, 0, 0), (10, 10, 10))
    at = lambda x: box("BATTERY", (x, 0, 0), (x + 10, 10, 10), material="Li-ion")
    notes = design.heat_notes([motor, at(40)], [motor, at(18)], {"BATTERY"}, RULES)
    assert len(notes) == 1 and "30 mm -> 8 mm" in notes[0]
    assert not design.heat_notes([motor, at(18)], [motor, at(40)], {"BATTERY"}, RULES)
