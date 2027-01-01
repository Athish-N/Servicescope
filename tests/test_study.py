"""Validation tools: frozen predictions, blind forms, video timing and claims that need enough data."""
import csv
import io
import json
import shutil

import pytest

import app as web
from conftest import ROOT
from core import study, validate

OUT = "assemblies/output/"


@pytest.fixture
def runs(analysed):
    return {v: analysed(f"{OUT}appliance_rev{v}.step", f"{OUT}bom_rev{v}.csv")[1] for v in "AB"}


@pytest.fixture
def frozen(runs, tmp_path):
    return study.freeze(runs, tmp_path / "s")


def times(per):
    """{(revision, component): [minutes]} as trial rows."""
    return [dict(revision=r, component=c, trial=str(i), tester="T", minutes=str(m)) for (r, c), ms in per.items() for i, m in enumerate(ms, 1)]


# ---------------------------------------------------------------- frozen predictions
def test_frozen_file_names_code_rules_and_cad_files(frozen):
    d = json.loads((frozen / "predictions.json").read_text(encoding="utf-8"))
    a = d["versions"]["A"]
    assert all(len(x) == 64 for x in (d["code_sha256"], d["rules_sha256"], a["step_sha256"], a["bom_sha256"], d["digest"]))
    assert d["frozen_at"] and a["components"]["BATTERY"]["seconds"] == pytest.approx(103.2) and a["product"]["score"] == 82.5
    assert study.load(frozen)["digest"] == d["digest"]
    items = study.items(d)
    assert items["B", "BATTERY"]["est_min"] == pytest.approx(76.2 / 60, abs=0.001) and "COVER" in items["B", "BATTERY"]["required_parts"]


def test_changed_predictions_are_refused(frozen, runs):
    with pytest.raises(ValueError, match="already"):
        study.freeze(runs, frozen)
    f = frozen / "predictions.json"
    f.write_text(f.read_text(encoding="utf-8").replace("82.5", "88.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        study.load(frozen)


def test_two_versions_must_come_from_the_same_rules(runs, tmp_path):
    other = tmp_path / "B"
    shutil.copytree(runs["B"], other)
    f = next(other.glob("*_score.json"))
    r = json.loads(f.read_text(encoding="utf-8"))
    r["meta"]["rules_sha256"] = "0" * 12
    f.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="rules"):
        study.freeze({"A": runs["A"], "B": other}, tmp_path / "s2")


# ---------------------------------------------------------------- forms
def test_rows_are_checked_before_they_are_kept(frozen):
    ok = dict(reviewer="Asha", revision="A", component="BATTERY", ease_1_to_10="4", safety_concern_y_n="Y")
    study.add(frozen, "ratings", [ok])
    for kind, row, says in (("ratings", ok, "already"), ("ratings", {**ok, "reviewer": ""}, "name"), ("ratings", {**ok, "reviewer": "B", "ease_1_to_10": "11"}, "1 to 10"),
                            ("ratings", {**ok, "reviewer": "B", "component": "NOPE"}, "NOPE"), ("truth", dict(observer="Asha", revision="A", component="BATTERY", part="NOPE"), "NOPE"),
                            ("trials", dict(tester="Asha", revision="A", component="BATTERY", minutes="0"), "above 0"),
                            ("trials", dict(tester="Asha", revision="A", component="BATTERY", minutes="nan"), "above 0")):
        with pytest.raises(ValueError, match=says):
            study.add(frozen, kind, [row])
    assert len(study.rows(frozen, "ratings")) == 1
    study.add(frozen, "ratings", [{**ok, "reviewer": "=HYPERLINK(1)"}])         # a name must not become a formula in Excel
    assert "\n=" not in (frozen / "expert_scores.csv").read_text(encoding="utf-8-sig")


def test_component_that_comes_straight_out_counts_as_observed(frozen):
    study.add(frozen, "truth", [dict(observer="Asha", revision="A", component="BATTERY", part="(none)")])
    t = validate.analyze_truth(study.items(study.load(frozen)), study.rows(frozen, "truth"))
    wanted = study.items(study.load(frozen))["A", "BATTERY"]["required_parts"]
    assert t["n_rows"] == 0 and t["precision"] == 0 and set(t["items"][0]["extra"]) == wanted


# ---------------------------------------------------------------- analysis
def test_saving_is_only_confirmed_with_enough_clear_trials(frozen):
    items = study.items(study.load(frozen))
    s = lambda a, b: validate.analyze_savings(items, times({("A", "BATTERY"): a, ("B", "BATTERY"): b}))["items"][0]
    clear = s([1.70, 1.72, 1.68], [1.20, 1.25, 1.22])
    assert clear["verdict"] == "CONFIRMED" and clear["predicted_s"] == 27.0 and 25 < clear["measured_s"] < 32 and clear["ci95_s"][0] > 0
    assert s([1.70, 1.72], [1.20, 1.25])["verdict"].startswith("TOO LITTLE DATA")
    assert s([1.0, 2.0, 3.0], [1.1, 1.9, 2.5])["verdict"] == "NOT SHOWN"
    assert s([1.20, 1.25, 1.22], [1.70, 1.72, 1.68])["verdict"] == "CONTRADICTED"


def test_intervals():
    lo, hi = validate.wilson(9, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.596, 0.982)                      # published example values of the Wilson interval
    assert validate.kendall_w([[1, 2, 3, 4]] * 3) == pytest.approx(1) and validate.kendall_w([[1, 2, 3], [3, 2, 1]]) == pytest.approx(0)


def ratings(items, spread):
    rank = sorted(items, key=lambda k: items[k]["tool_score"])
    return [dict(reviewer=f"R{r}", revision=k[0], component=k[1], ease_1_to_10=str(1 + (i * 9 // len(rank) + r * spread) % 10))
            for r in range(3) for i, k in enumerate(rank)]


def claims(items, **rows):
    return {c["id"]: c for c in validate.claims(validate.analyze(items, **rows))}


def test_claims_are_refused_without_data(frozen):
    items = study.items(study.load(frozen))
    c = claims(items)
    assert set(c) == {"experts", "agreement", "checklist", "time", "recall", "precision", "saving"}
    assert all(x["verdict"] == "NO DATA" for x in c.values())
    few = claims(items, experts=ratings(items, 0)[:9], truth=[dict(revision="A", component="BATTERY", part="COVER")])
    assert few["experts"]["verdict"].startswith("TOO LITTLE DATA") and few["recall"]["verdict"].startswith("TOO LITTLE DATA")


def test_enough_agreeing_data_meets_the_target(frozen):
    items = study.items(study.load(frozen))
    for (version, _), i in items.items():
        i["product"] = version                                                 # as if they were two products: 12 different components
    c = claims(items, experts=ratings(items, 0), trials=times({k: [v["est_min"]] * 3 for k, v in items.items()}),
               truth=[dict(revision=k[0], component=k[1], part=p) for k, v in items.items() for p in v["required_parts"]])
    assert c["experts"]["verdict"] == c["time"]["verdict"] == c["recall"]["verdict"] == "MET"
    assert c["checklist"]["verdict"].startswith("TOO LITTLE DATA")            # nobody filled in the checklist by hand


def test_target_inside_the_interval_is_said(frozen):
    items = study.items(study.load(frozen))
    truth = [dict(revision=k[0], component=k[1], part=p) for k, v in items.items() for p in sorted(v["required_parts"])][:12]
    c = claims(items, truth=truth)["recall"]
    assert c["verdict"] == "MET, NOT CERTAIN" and "target" in c["note"]


# ---------------------------------------------------------------- web pages
@pytest.fixture
def client(tmp_path, monkeypatch, runs):
    monkeypatch.setattr(web, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(web, "STUDIES", tmp_path / "studies")
    for j, v in (("a" * 10, "A"), ("b" * 10, "B")):
        shutil.copytree(runs[v], tmp_path / "runs" / j)
    (tmp_path / "runs" / ("b" * 10) / web.PARTNER).write_text("a" * 10, encoding="utf-8")
    return web.app.test_client()


def test_study_on_the_web_page(client):
    r = client.post("/study", json={"job": "b" * 10})
    assert r.status_code == 200, r.text
    s = r.get_json()["url"]
    assert all(client.get(s + p).status_code == 200 for p in ("", "/rate", "/observe", "/time", "/checklist"))
    form = client.get(s + "/form").get_json()
    assert set(form["versions"]) == {"A", "B"} and "BATTERY" in form["versions"]["A"]["components"]
    page = client.get(s + "/view/A").text                                       # nobody may see the prediction before answering
    shown = json.JSONDecoder().raw_decode(page.split("const D = ", 1)[1])[0]
    assert shown["blind"] and not any(shown[k] for k in ("product", "scores", "plans", "heat", "needed_by", "clearance", "subsystems", "attached"))
    assert "68.0" not in json.dumps(form) and "steps" not in json.dumps(form) and "68.0" not in json.dumps({**shown, "shapes": 0, "parts": 0})
    row = dict(reviewer="Asha", revision="A", component="BATTERY", ease_1_to_10="4", safety_concern_y_n="N")
    assert client.post(s + "/rows/ratings", json=[row]).status_code == 200
    again = client.post(s + "/rows/ratings", json=[row])
    assert again.status_code == 400 and "already" in again.get_json()["error"]
    trial = dict(tester="Asha", revision="A", component="BATTERY", minutes=1.7, video_date="2020-01-01T00:00:00Z",
                 steps=[dict(step="COVER", start_s=1, end_s=60), dict(step="BATTERY", start_s=60, end_s=103)])
    assert client.post(s + "/rows/trials", json=[trial]).status_code == 200
    page = client.get(s).text
    assert "TOO LITTLE DATA" in page and "older than the frozen predictions" in page
    steps = list(csv.DictReader(io.StringIO(client.get(s + "/files/steps.csv").data.decode("utf-8-sig"))))
    assert [x["seconds"] for x in steps] == ["59.0", "43.0"] and steps[0]["trial"] == "1"
    assert client.get(s + "/files/../../app.py").status_code == 404 and client.get("/study/zzz").status_code == 404


def test_names_are_kept_exactly(frozen):
    """Part names from CAD can start like a formula or hold two spaces; the comparison must still find them."""
    d = json.loads((frozen / "predictions.json").read_text(encoding="utf-8"))
    odd = "=>[0:1:1]  PLATE"
    d["versions"]["A"]["parts"].append(odd)
    d["versions"]["A"]["components"]["BATTERY"]["required_parts"].append(odd)
    d["digest"] = study._digest(d)
    (frozen / "predictions.json").write_text(json.dumps(d), encoding="utf-8")
    study.add(frozen, "truth", [dict(observer="Asha", revision="A", component="BATTERY", part=odd)])
    assert validate.analyze_truth(study.items(d), study.rows(frozen, "truth"))["recall"] == 1
    for bad in ("inf", "nan", "1.5", "-1"):
        with pytest.raises(ValueError, match="whole number"):
            study.add(frozen, "checklist", [dict(person="Asha", revision="A", component="BATTERY", screws=bad, other_parts="1", tools="1")])


def test_protocol_exists_once(frozen, tmp_path):
    validate.write_templates(study.items(study.load(frozen)), tmp_path / "forms")
    assert (tmp_path / "forms" / "README.txt").read_bytes() == (ROOT / "validation" / "README.txt").read_bytes()
