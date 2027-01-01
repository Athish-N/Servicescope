"""What people read must be what the program does: the rating after a safety failure, the safety rules, the numbers in the guides."""
import json
import re
import shutil
import subprocess

import pytest
import yaml

from conftest import ROOT

RULES = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
OUT = "assemblies/output/"
FAIL = "FAIL (safety)"
# only README.md is in the repository; the other guides are checked where they exist
GUIDES = ["README.md", "PROJECT_DETAILS.md", "docs/HOW_IT_WORKS.md", "docs/HOW_TO_USE.md", "context/PROJECT_UNDERSTANDING.txt"]


def read(name):
    f = ROOT / name
    if not f.is_file():
        pytest.skip(f"{name} is not on this computer")
    return f.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def revs(analysed):
    return {r: analysed(f"{OUT}appliance_rev{r}.step", f"{OUT}bom_rev{r}.csv") for r in "AB"}


def part(s, name):
    return next(c for c in s["components"] if c["name"] == name)


# ------------------------------------------------------------------ the rating after a safety failure
def test_a_safety_failure_is_the_rating_of_the_part_and_of_the_product(revs, live):
    a, b = live[0], revs["B"][0]
    assert a["product"]["safety"] == "FAIL" and a["product"]["band"] == FAIL and part(a, "BATTERY")["band"] == FAIL
    assert b["product"]["safety"] == "PASS" and b["product"]["band"] == "Good" and part(b, "BATTERY")["band"] == "Good"
    assert part(a, "FAN")["band"] == "Good"                                      # a part that passes keeps its own rating


def test_every_report_shows_it(revs, live):
    from core.dashboard import build_dashboard
    s, out = live
    text = (out / s["files"]["report"]).read_text(encoding="utf-8")
    assert f"({FAIL})" in text.split("Subsystems")[0] and re.search(r"BATTERY: 30(\.0)? / 100 \(FAIL \(safety\)\)", text)
    a, b = (json.loads((o / x["files"]["score"]).read_text(encoding="utf-8")) for x, o in (live, revs["B"]))
    html = build_dashboard(a, b)
    assert FAIL in html and ">Fair<" not in html


def test_results_saved_before_this_rule_show_it_too(live, tmp_path, monkeypatch):
    import app
    from core import pdf_report
    from core.dashboard import build_dashboard
    s, out = live
    old = json.loads(json.dumps(s))
    old["product"]["band"], part(old, "BATTERY")["band"] = "Fair", "Poor"
    said = []
    real = pdf_report.Paragraph
    monkeypatch.setattr(pdf_report, "Paragraph", lambda text, *a, **k: said.append(text) or real(text, *a, **k))
    pdf_report.build_pdf(old, tmp_path / "x.pdf")
    assert sum(FAIL in t for t in said) >= 3 and not any(re.search(r"100  Fair|\(Poor\)|>Poor<", t) for t in said)      # title, table, reasons
    rep = json.loads((out / s["files"]["score"]).read_text(encoding="utf-8"))
    rep["product"]["band"] = "Fair"
    assert ">Fair<" not in build_dashboard(rep, rep)
    monkeypatch.setattr(app, "RUNS", tmp_path)
    folder = tmp_path / "0123456789"
    shutil.copytree(out, folder)
    (folder / "summary.json").write_text(json.dumps(old), encoding="utf-8")
    got = app.app.test_client().get("/status/0123456789").get_json()
    got = got.get("summary") or got
    assert got["product"]["band"] == FAIL and part(got, "BATTERY")["band"] == FAIL


# ------------------------------------------------------------------ the guides
def sentences():
    """The safety rules in words, with the numbers the program uses."""
    rules = {r["type"]: r for r in RULES["safety"]["rules"]}
    assert set(rules) == {"energy_source_buried"}, "the rules changed: change these sentences and the guides with them"
    assert all(r["applies_to_material"] == ["Li-ion"] for r in rules.values())
    return ["A lithium battery fails when another component has to come off, or comes out in one piece with it, while the battery is still connected.",
            f"Many steps are not a hazard: more than {RULES['service_depth']['warn_steps']} give a service-depth warning and cost no points.",
            "It counts as connected until every plug of it in the CAD file is pulled, and until the end when no plug is drawn.",
            f"A battery that fails gets 0 points for safety and at most {RULES['safety']['gate']['cap']} in total. The battery and the product are then rated {FAIL}, whatever the product score is."]


@pytest.mark.parametrize("name", GUIDES)
def test_every_guide_states_the_safety_rules_as_the_program_applies_them(name):
    text = " ".join(read(name).replace("**", "").split())
    assert not [s for s in sentences() if s not in text]


def test_the_list_of_numbers_names_the_safety_rule():
    text = next(b["what"] for b in RULES["basis"] if b["path"] == "safety.rules")
    assert "connected" in text and "steps" not in text


@pytest.mark.parametrize("name", ["README.md", "PROJECT_DETAILS.md", "docs/HOW_IT_WORKS.md"])
def test_the_example_in_the_guides_is_what_the_program_gives(revs, name):
    """Every table row 'what | A | B' about the appliance, compared with a fresh run."""
    runs = [revs[r][0] for r in "AB"]
    battery = [part(s, "BATTERY") for s in runs]
    want = {"product score": [s["product"]["final_score"] for s in runs], "battery score": [b["score"] for b in battery],
            "steps": [b["steps"] for b in battery], "steps to take the battery out": [b["steps"] for b in battery],
            "removal time": [round(b["seconds"]) for b in battery], "time to take the battery out": [round(b["seconds"]) for b in battery]}
    found, wrong = 0, []
    table = False
    for line in read(name).splitlines():
        cells = [c.strip(" *") for c in line.strip().strip("|").split("|")]
        if not line.startswith("|"):
            table = False
        elif cells[1:] == ["Version A", "Version B"]:
            table = True
        elif table and (cells[0].lower() in want or cells[0].lower().startswith("steps")):       # an unknown way to count steps is wrong
            found += 1
            got = [float(re.match(r"[\d.]+", c)[0]) for c in cells[1:]]
            if got != want.get(cells[0].lower()):
                wrong.append((line, want.get(cells[0].lower())))
    assert found >= 4 and not wrong


def test_no_notes_from_a_conversation_in_the_project_files():
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    names = {n for n in listed if n.endswith((".py", ".md", ".txt", ".yaml", ".html", ".bat", ".csv"))}
    names |= {g for g in [*GUIDES, "docs/DEMO_SCRIPT.md", "assemblies/print/README.md"] if (ROOT / g).is_file()}
    names |= {f.relative_to(ROOT).as_posix() for f in (ROOT / "docs").glob("REPORT_*.md")}
    note = re.compile(r"our chat|shared in (the|our|this) chat|when the owner asks|at the owner's request|(first|second|the) brief\b|^\W*Phases? [0-9A-F]\b", re.I | re.M)
    names.discard("tests/test_documents.py")
    assert not [(n, m[0]) for n in sorted(names) for m in note.finditer((ROOT / n).read_text(encoding="utf-8", errors="ignore"))]
