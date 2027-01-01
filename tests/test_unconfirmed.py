"""A name that came from AI and that nobody confirmed never decides a safety result."""
import csv
import json

from core import battery, pipeline
from core.scoring import UNRELIABLE, score_assembly
from conftest import ROOT
from test_times import REV, RULES, row, step


def product(**info):
    info = {"BASE": row("structure"), "BAT": row("component", material="Li-ion"), "FAN": row("component"), **info}
    ok = lambda steps: {"ok": True, "error": None, "steps": steps}
    plans = {"BAT": ok([step("FAN"), step("BAT")]), "FAN": ok([step("FAN")])}
    return score_assembly(info, plans, {"nodes": [], "edges": []}, RULES, ["BASE"], {}), info, plans


def test_confirmed_parts_still_fail():
    rep, *_ = product()
    assert rep["parts"]["BAT"]["safety"] == "FAIL" and rep["product"]["safety"] == "FAIL"


def test_a_suggestion_gives_neither_pass_nor_fail():
    for who in ("BAT", "FAN"):
        part = {**dict(BAT=row("component", material="Li-ion", source="ai"), FAN=row("component", source="ai"))[who]}
        rep, info, plans = product(**{who: part})
        b = rep["parts"]["BAT"]
        assert b["safety"] == "NOT CHECKED" and not b["gate_triggered"] and who in b["criteria"]["safety"]["why"], who
        assert rep["product"]["safety"] == "NOT CHECKED" and rep["product"]["band"] == UNRELIABLE
        assert who in " ".join(rep["product"]["unreliable"])
        assert battery.check(info, plans, {}, {"BAT": (0.1, 0.5)}, [])[0]["answer"] == "unknown"


def test_any_suggestion_in_the_product_may_be_a_battery():
    rep, *_ = product(BAT=row("component", material="NiMH"), X=row("other", source="ai"))
    assert rep["product"]["safety"] == "NOT CHECKED" and "X" in " ".join(rep["product"]["unreliable"])


def test_a_saved_parts_list_does_not_turn_a_suggestion_into_a_fact(tmp_path):
    step_file, bom = (ROOT / x for x in REV["A"])
    rows = list(csv.DictReader(bom.open(encoding="utf-8-sig")))
    for r in rows:
        r["source"] = "ai" if r["instance"] == "BATTERY" else ""
    saved = tmp_path / "saved.csv"
    with saved.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    prep = pipeline.prepare(step_file, tmp_path / "r", saved)
    r = next(r for r in prep.rows if r["instance"] == "BATTERY")
    assert r["source"] == "ai" and r["review"] == "yes"                          # shown to the user to confirm
    pipeline.apply_edits(prep, {"BATTERY": {"category": "component", "material": "Li-ion"}}, tmp_path / "r")
    assert r["source"] == "user" and not r["review"]
