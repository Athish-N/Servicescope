"""Can an end user take the battery out and put one back? Yes, no or unknown, apart from the score."""
import json

import pytest

from core import battery
from test_times import REV, row, step

BAT = lambda **k: row("component", material="Li-ion", **k)
PLUG = {**step("WIRE"), "plug": ["BAT"]}


def check(steps, edges=(), mass=(0.1, 0.8), unreliable=(), ok=True, error=None, bat=None, **info):
    info = {"BASE": row("structure"), "WIRE": row("fastener", "plug"), "BAT": bat or BAT(), **info}
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    got = battery.check(info, {"BAT": {"ok": ok, "error": error, "steps": [*steps, step("BAT")] if ok else []}}, adj, {"BAT": mass}, list(unreliable))
    return got[0]


def why(r):
    return {q["question"]: (q["answer"], q["why"]) for q in r["questions"]}


def test_basic_screws_and_a_drawn_plug_give_yes():
    r = check([PLUG, step("S")], S=row("fastener", "screw"))
    assert r["answer"] == "yes" and {q["answer"] for q in r["questions"]} == {"yes"} and len(r["questions"]) == 5


def test_a_rivet_gives_no():
    r = check([PLUG, step("R")], R=row("fastener", "rivet"))
    assert r["answer"] == "no" and "R" in why(r)["Without damage"][1] and why(r)["Without damage"][0] == "no"


@pytest.mark.parametrize("what, question", [
    (dict(S=row("fastener", "screw", drive="security")), "With tools anyone can buy"),
    (dict(S=row("fastener", "screw", drive="")), "With tools anyone can buy"),
    (dict(S=row("fastener", "screw", reason="drive ASSUMED")), "With tools anyone can buy")])
def test_a_drive_that_is_not_known_to_be_ordinary_gives_unknown(what, question):
    r = check([PLUG, step("S")], **what)
    assert r["answer"] == "unknown" and why(r)[question][0] == "unknown"


def test_glue_gives_unknown_because_nobody_said_whether_it_needs_heat():
    last = {**step("BAT"), "with": ["PAD"]}
    info = {"BASE": row("structure"), "BAT": BAT(), "WIRE": row("fastener", "plug"), "PAD": row("other", "adhesive", description="Epoxy")}
    r = battery.check(info, {"BAT": {"ok": True, "error": None, "steps": [PLUG, last]}}, {"PAD": ["BASE", "BAT"], "BASE": ["PAD"]}, {"BAT": (0.1, 0.5)}, [])[0]
    assert r["answer"] == "unknown" and why(r)["Without heat or solvent"][0] == "unknown" and "PAD" in why(r)["Without heat or solvent"][1]


def test_a_connection_that_is_not_drawn_gives_unknown():
    r = check([step("S")], S=row("fastener", "screw"))
    assert r["answer"] == "unknown" and "solder" in why(r)["Without heat or solvent"][1]
    assert check([{**step("S"), "unplug": ["W"]}], S=row("fastener", "screw"), W=row("other", "cable", connects="BAT"))["answer"] == "unknown"
    assert check([], W=row("other", "cable"))["answer"] == "unknown"


def test_no_way_out_in_the_file_is_unknown_and_not_no():
    r = check([], ok=False, error="BAT is sealed inside X")
    assert r["answer"] == "unknown" and "sealed" in why(r)["Can come out"][1]


def test_missing_screws_in_the_file_give_unknown():
    assert check([PLUG, step("S")], S=row("fastener", "screw"), unreliable=["screws are probably missing"])["answer"] == "unknown"


def test_a_battery_above_five_kilograms_is_not_a_portable_one():
    r = check([PLUG], mass=(6, 47))
    assert r["answer"] == "does not apply" and "5 kg" in r["why"]
    assert check([PLUG], mass=(1, 7.9))["answer"] == "unknown"                     # may be either


def test_the_last_step_unplugs_the_battery():
    info = {"BASE": row("structure"), "BAT": BAT(), "W": row("other", "cable")}
    r = battery.check(info, {"BAT": {"ok": True, "error": None, "steps": [{**step("BAT"), "unplug": ["W"]}]}}, {}, {"BAT": (0.1, 0.5)}, [])[0]
    assert r["answer"] == "yes"


def test_it_is_on_every_report_beside_the_score(analysed, tmp_path, monkeypatch):
    from core import pdf_report
    s, out = analysed(*REV["A"])
    x = s["battery_check"]
    assert x["label"] == "Design pre-check, not a compliance test" and "2023/1542" in x["source"] and "2026/1770" in x["source"]
    assert [b["battery"] for b in x["batteries"]] == ["BATTERY"] and len(x["exemptions"]) >= 8 and x["not_checked"]
    text = (out / s["files"]["report"]).read_text(encoding="utf-8")
    assert x["label"] in text and "BATTERY" in text.split(x["label"])[1]
    said, real = [], pdf_report.Paragraph
    monkeypatch.setattr(pdf_report, "Paragraph", lambda t, *a, **k: said.append(t) or real(t, *a, **k))
    pdf_report.build_pdf(s, tmp_path / "x.pdf")
    assert any(x["label"] in t for t in said)


def test_it_never_touches_the_score(analysed, monkeypatch):
    s, out = analysed(*REV["A"])
    rep = json.loads((out / s["files"]["score"]).read_text(encoding="utf-8"))
    assert "battery_check" not in json.dumps(rep["parts"]) and "battery_check" not in json.dumps(rep["product"])
    assert not any("battery_check" in f["measures"] for f in rep["feeds"])


def test_a_file_without_a_battery_has_no_check(tmp_path):
    assert battery.check({"FAN": row("component")}, {"FAN": {"ok": True, "steps": [step("FAN")]}}, {}, {}, []) == []
