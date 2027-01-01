"""One validation test over several products: nothing counted twice, nothing compared across products, fake data kept apart."""
import json
import shutil

import pytest

import app as web
from conftest import ROOT
from core import study, validate
from test_study import claims, ratings, runs, times  # noqa: F401

FAN, FAN_BOM = ROOT / "Dump/fan_unit.step", "Dump/fan_unit_bom.csv"


@pytest.fixture
def several(runs, analysed):  # noqa: F811
    """Three products: the appliance in two versions, and two more files."""
    c = analysed("assemblies/output/appliance_revC.step", "assemblies/output/bom_revC.csv")[1]
    p = analysed("assemblies/print/revA/appliance_print_revA.step", "assemblies/print/revA/bom_print_revA.csv")[1]
    return {**runs, "C": c, "D": p}


PRODUCTS = {"A": 1, "B": 1, "C": 2, "D": 3}


def test_two_versions_of_one_product_are_six_components_not_twelve(runs, tmp_path):  # noqa: F811
    items = study.items(study.load(study.freeze(runs, tmp_path / "s")))
    c = claims(items, experts=ratings(items, 0))
    assert c["experts"]["verdict"] == "TOO LITTLE DATA (6 of at least 10 different components rated by 3 reviewers)"


def test_three_products_give_enough(several, tmp_path):
    d = study.load(study.freeze(several, tmp_path / "s", PRODUCTS))
    items = study.items(d)
    c = claims(items, experts=ratings(items, 0))
    assert c["experts"]["verdict"].startswith(("MET", "NOT MET")) and "18 different" in c["experts"]["data"] and "3 products" in c["experts"]["data"]


def test_versions_are_resampled_together():
    import numpy as np
    seen = []
    validate.bootstrap(4, lambda i: seen.append(sorted(i.tolist())) or 0.0, n=200, groups=["x", "x", "y", "z"])
    assert all(s.count(0) == s.count(1) for s in seen) and len({np.size(s) for s in seen}) > 1


def test_savings_never_compare_two_products(several, tmp_path):
    items = study.items(study.load(study.freeze({k: several[k] for k in "AC"}, tmp_path / "s", {"A": 1, "C": 2})))
    t = times({("A", "BATTERY"): [1.7, 1.7, 1.8], ("C", "BATTERY"): [1.2, 1.2, 1.3]})
    assert "error" in validate.analyze_savings(items, t)
    items = study.items(study.load(study.freeze(several, tmp_path / "t", PRODUCTS)))
    got = validate.analyze_savings(items, t + times({("B", "BATTERY"): [1.2, 1.25, 1.3]}))
    assert [(x["versions"], x["component"]) for x in got["items"]] == [(["A", "B"], "BATTERY")]


def test_the_list_of_an_outsider_counts_alone(runs, tmp_path):  # noqa: F811
    folder = study.freeze(runs, tmp_path / "s")
    row = dict(revision="A", component="BATTERY", tag="")
    study.add(folder, "truth", [{**row, "observer": "Member", "outsider": "N", "part": "PCB"}])
    assert "no list came from someone outside the team" in {c["id"]: c for c in study.analyse(folder)[2]}["recall"]["note"]
    study.add(folder, "truth", [{**row, "observer": "Guest", "outsider": "Y", "part": p} for p in ("PCB", "COVER")])
    got = study.analyse(folder)[1]["truth"]
    assert got["n_rows"] == 2 and got["outsiders"] == 1
    with pytest.raises(ValueError, match="outsider"):
        study.add(folder, "truth", [{**row, "observer": "X", "outsider": "maybe", "part": "PCB"}])


def test_simple_methods_are_compared_on_the_same_parts(several, tmp_path):
    items = study.items(study.load(study.freeze(several, tmp_path / "s", PRODUCTS)))
    got = validate.analyze(items)["alike"]
    assert got["n"] == len(items) and -1 <= got["steps"] <= 1 and -1 <= got["edim"] <= 1
    assert got["steps"] == pytest.approx(validate.spearman([i["tool_score"] for i in items.values()], [-i["n_steps"] for i in items.values()]), abs=1e-3)


def test_fake_data_stays_in_a_rehearsal(several, tmp_path):
    real, fake = study.freeze(several, tmp_path / "real", PRODUCTS), study.freeze(several, tmp_path / "fake", PRODUCTS, rehearsal=True)
    row = dict(revision="A", component="BATTERY", ease_1_to_10="4", safety_concern_y_n="N")
    with pytest.raises(ValueError, match="fake"):
        study.add(real, "ratings", [{**row, "reviewer": "FAKE 1"}])
    with pytest.raises(ValueError, match="rehearsal"):
        study.add(fake, "ratings", [{**row, "reviewer": "Asha"}])
    study.rehearse(fake)
    _, rep, got, notes = study.analyse(fake)
    assert all(c["verdict"].startswith("FAKE DATA") for c in got) and "invented" in notes[0]
    assert rep["experts"]["n_reviewers"] == 3 and rep["truth"]["outsiders"] == 1 and {b["method"] for b in rep["baselines"]} >= {"steps", "checklist", "edim"}
    assert not any((real / f).exists() for f in study.FILES.values())


def test_several_products_on_the_web_page(several, tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(web, "STUDIES", tmp_path / "studies")
    job = {k: k.lower() * 10 for k in several}
    for k, folder in several.items():
        shutil.copytree(folder, tmp_path / "runs" / job[k])
    (tmp_path / "runs" / job["B"] / web.PARTNER).write_text(job["A"], encoding="utf-8")
    client = web.app.test_client()
    assert "appliance_revC.step" in client.get("/study").text
    r = client.post("/study", json={"jobs": [job["B"], job["C"], job["D"]]})
    assert r.status_code == 200, r.text
    url = r.get_json()["url"]
    d = json.loads((tmp_path / "studies" / url.split("/")[-1] / "predictions.json").read_text(encoding="utf-8"))
    assert [(k, v["step_file"][:-5], v["product_no"]) for k, v in d["versions"].items()] == [
        ("A", "appliance_revA", 1), ("B", "appliance_revB", 1), ("C", "appliance_revC", 2), ("D", "appliance_print_revA", 3)]
    assert all(client.get(url + p).status_code == 200 for p in ("", "/rate", "/observe", "/time", "/checklist", "/view/D"))
    assert client.post("/study", json={"jobs": [job["C"], job["C"]]}).status_code == 400
