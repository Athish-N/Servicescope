"""Every number that gives points is changed by half, every rule is switched off once, and the scoring really runs again."""
import json

import pytest

from core import sensitivity
from core.pdf_report import build_pdf
from test_times import REV, RULES


@pytest.fixture(scope="module")
def reps(analysed):
    def load(r):
        s, out = analysed(*REV[r])
        return json.loads((out / s["files"]["score"]).read_text(encoding="utf-8"))
    return {r: load(r) for r in "ABC"}


def leaves(at, path=()):
    if isinstance(at, dict):
        for k, v in at.items():
            yield from leaves(v, (*path, str(k)))
    elif isinstance(at, (int, float)) and not isinstance(at, bool):
        yield path


def test_every_number_in_the_rules_is_varied_or_named_as_not_scored():
    varied = {p for c in sensitivity.plan(RULES) for p in c["paths"]}
    for p in leaves({k: v for k, v in RULES.items() if k not in ("bands", "basis")}):
        named = any(".".join(p).startswith(x) for x in sensitivity.NOT_SCORED)
        assert (p in varied) != named, f"{'.'.join(p)}: varied {p in varied}, named as not scored {named}"


def test_the_cases_include_switching_rules_off():
    labels = [c["label"] for c in sensitivity.plan(RULES)]
    assert len(labels) == len(set(labels)) >= 100
    for r in RULES["safety"]["rules"]:
        assert f"without safety rule {r['id']}" in labels
    assert {"without the cap of a broken safety rule", "without the cap for damage", "all parts repaired equally often"} <= set(labels)


def test_the_result_brackets_the_score_and_repeats(reps, analysed, tmp_path):
    from core.pipeline import run_pipeline
    from conftest import ROOT
    x = reps["B"]["sensitivity"]
    assert x["low"] < reps["B"]["product"]["final_score"] < x["high"]
    assert x["cases"] == len(x["table"]) == len(sensitivity.plan(RULES)) and 0 <= x["order_changed"] <= x["cases"]
    top = [abs(t["change"]) for t in x["top"]]
    assert top == sorted(top, reverse=True) and x["largest"] == x["top"][0]["label"] and top[0] > 0
    again = run_pipeline(ROOT / REV["B"][0], tmp_path / "r", ROOT / REV["B"][1])
    assert again["sensitivity"] == x


def test_a_case_is_what_the_program_gives_with_that_number(reps, tmp_path):
    """Not an approximation: the same score as an analysis with the changed rules file."""
    import yaml
    from conftest import ROOT
    from core import pipeline
    prep = pipeline.prepare(ROOT / REV["C"][0], tmp_path / "r", ROOT / REV["C"][1])
    for path, label in ((("access", "per_obstructing_part"), "access: per obstructing part 50% higher"),
                        (("clearance", "hand_radius_mm"), "clearance: hand radius mm 50% higher"),
                        (("ergonomics", "arm_opening_mm"), "ergonomics: arm opening mm 50% higher")):
        r = json.loads(json.dumps(RULES))
        r[path[0]][path[1]] *= 1.5
        f = tmp_path / "rules.yaml"
        f.write_text(yaml.safe_dump(r), encoding="utf-8")
        s = pipeline.analyse(prep, tmp_path / "r", rules_path=f)
        assert s["product"]["final_score"] == reps["C"]["sensitivity"]["table"][label], label


def test_limits_hold_unless_the_case_changes_them(live):
    rep = json.loads((live[1] / live[0]["files"]["score"]).read_text(encoding="utf-8"))
    low, high = rep["sensitivity"]["parts"]["BATTERY"]
    assert low == pytest.approx(15) and high > 45                      # cap halved; rule or cap switched off


def test_the_comparison_names_the_assumption_that_matters_most(reps):
    w = sensitivity.winner(reps["A"], reps["B"])
    base = reps["B"]["product"]["final_score"] - reps["A"]["product"]["final_score"]
    diff = {k: round(y - reps["A"]["sensitivity"]["table"][k], 1) for k, y in reps["B"]["sensitivity"]["table"].items()}
    far = max(abs(d - base) for d in diff.values())
    assert w["difference"] == pytest.approx(base) and abs(diff[w["largest"]] - base) == pytest.approx(far)
    assert w["with_it"] == diff[w["largest"]] and w["b_better"] + w["a_better"] + w["equal"] == w["cases"] == len(diff)
    assert set(w["reversed"]) == {k for k, d in diff.items() if d * base <= 0}


def test_it_is_on_the_comparison_page_and_in_the_pdf(reps, analysed, tmp_path, monkeypatch):
    from core import pdf_report
    from core.dashboard import build_dashboard
    w = sensitivity.winner(reps["A"], reps["B"])
    html = build_dashboard(reps["A"], reps["B"])
    assert w["largest"] in html and "changes the difference most" in html
    said, real = [], pdf_report.Paragraph
    monkeypatch.setattr(pdf_report, "Paragraph", lambda text, *a, **k: said.append(text) or real(text, *a, **k))
    a, b = (analysed(*REV[r])[0] for r in "AB")
    build_pdf(b, tmp_path / "x.pdf", a)
    assert any(w["largest"] in t and "changes the difference most" in t for t in said)
    assert any(b["sensitivity"]["top"][1]["label"] in t for t in said)


def test_old_reports_without_the_table_give_no_claim(reps):
    old = json.loads(json.dumps(reps["A"]))
    del old["sensitivity"]["table"]
    assert sensitivity.winner(old, reps["B"]) is None
