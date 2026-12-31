"""Phase E: figures of the validation, baselines, separation of fitting and test products, repeatability of the preparation."""
import csv
import json
import shutil

import pytest

from core import repro, study, validate
from test_study import client, frozen, ratings, runs, times  # noqa: F401  (fixtures)


# ---------------------------------------------------------------- statistics with known answers
def test_icc_gives_the_published_example():
    """Six targets, four judges: Shrout and Fleiss 1979, Table 2; ICC(2,1) = 0.29, ICC(2,k) = 0.62 in Table 4."""
    judges = [[9, 6, 8, 7, 10, 6], [2, 1, 4, 1, 5, 2], [5, 3, 6, 2, 6, 4], [8, 2, 8, 6, 9, 7]]
    one, mean = validate.icc(judges)
    assert round(one, 2) == 0.29 and round(mean, 2) == 0.62
    assert validate.icc([[1, 2, 3], [1, 2, 3]])[0] == pytest.approx(1)


def test_time_figures_by_hand():
    s = validate.agreement([10, 20, 30], [12, 20, 25])                      # differences -2, 0, 5
    assert s["bias"] == pytest.approx(1) and s["sd"] == pytest.approx(13 ** 0.5)
    assert s["limits"] == pytest.approx((1 - 1.96 * 13 ** 0.5, 1 + 1.96 * 13 ** 0.5))
    assert s["mape"] == pytest.approx(100 * (2 / 12 + 0 + 5 / 25) / 3)
    assert s["r2"] == pytest.approx(1 - 29 / 86)                             # against the line estimate = measured
    assert s["r2"] < 1 and validate.agreement([100, 200, 300], [1, 2, 3])["r2"] < 0   # correlated, yet useless as a time


def test_kappa():
    assert validate.kappa(list("aabb"), list("aabb")) == 1 and validate.kappa(list("aabb"), list("abab")) == 0


# ---------------------------------------------------------------- what a trial records
TRIAL = dict(tester="Asha", revision="A", component="BATTERY", minutes=1.7, experience="practised", errors="1", damage="", video="https://example.org/v1")


def test_a_trial_keeps_person_experience_order_errors_damage_and_video(frozen):  # noqa: F811
    study.add(frozen, "trials", [TRIAL])
    study.add(frozen, "trials", [{**TRIAL, "component": "FAN", "experience": "first", "damage": "clip broken"}])
    a, b = study.rows(frozen, "trials")
    assert (a["order"], b["order"]) == ("1", "2") and (a["experience"], b["experience"]) == ("practised", "first")
    assert a["errors"] == "1" and b["damage"] == "clip broken" and a["video"].endswith("v1")
    for bad in ({"experience": "expert"}, {"errors": "-1"}, {"errors": "x"}):
        with pytest.raises(ValueError):
            study.add(frozen, "trials", [{**TRIAL, **bad}])


def test_an_older_trial_file_gets_the_new_columns(frozen):  # noqa: F811
    (frozen / "timed_trials.csv").write_text("revision,component,trial,tester,minutes,notes,video_date,date\nA,BATTERY,1,Old,1.5,film.mp4,,2027-01-01\n", encoding="utf-8")
    study.add(frozen, "trials", [TRIAL])
    a, b = study.rows(frozen, "trials")
    assert (a["tester"], a["minutes"], a["notes"], a["experience"]) == ("Old", "1.5", "film.mp4", "") and b["experience"] == "practised" and b["trial"] == "2"


def test_first_attempts_do_not_count_as_practised_times(frozen):  # noqa: F811
    items = study.items(study.load(frozen))
    rows = [{**r, "experience": e, "damage": d} for r, e, d in zip(times({("A", "BATTERY"): [1.7, 1.7, 5.0]}), ("practised", "", "first"), ("", "", "clip"))]
    t = validate.analyze_trials(items, rows)
    assert t["items"][0]["observed_min"] == 1.7 and t["items"][0]["trials"] == 2
    assert t["first_attempts"] == 1 and t["damaged"] == 1


# ---------------------------------------------------------------- baselines
def test_every_baseline_is_judged_on_the_same_parts(frozen):  # noqa: F811
    items = study.items(study.load(frozen))
    hand = [dict(person="P", revision=k[0], component=k[1], screws=str(v["n_fasteners"]), other_parts=str(v["n_steps"]), tools="1") for k, v in items.items()]
    rep = validate.analyze(items, experts=ratings(items, 0), trials=times({k: [v["edim_min"]] * 3 for k, v in items.items()}), checklist=hand)
    b = {x["method"]: x for x in rep["baselines"]}
    assert set(b) == {"steps", "checklist", "edim", "access", "score"} and len({x["n_time"] for x in b.values() if x["n_time"]}) == 1
    assert b["edim"]["time_error_pct"] == pytest.approx(0, abs=0.1) and b["steps"]["time_error_pct"] > 1
    assert b["access"]["time_error_pct"] is None and "not fitted" in b["access"]["note"]
    assert all(-1 <= x["rho"] <= 1 for x in b.values() if x["rho"] is not None) and rep["figures"]["time"]["n"] == len(items)


# ---------------------------------------------------------------- fitting products and test products
def test_a_product_used_for_fitting_cannot_prove_the_times(runs, tmp_path, monkeypatch):  # noqa: F811
    reports = [json.loads(next(runs["A"].glob("*_score.json")).read_text(encoding="utf-8"))]
    (tmp_path / "models").mkdir()
    (tmp_path / "models/time_factor.json").write_text(json.dumps({"fitted_on": validate.fitted_on(reports)}), encoding="utf-8")
    monkeypatch.setattr(study, "MODELS", tmp_path / "models")
    with pytest.raises(ValueError, match="models folder"):                    # these results were made without the factor
        study.freeze(runs, tmp_path / "s")
    now = {}
    for v, folder in runs.items():                                            # the same results as if made with it
        now[v] = shutil.copytree(folder, tmp_path / v)
        f = next(now[v].glob("*_score.json"))
        r = json.loads(f.read_text(encoding="utf-8"))
        r["meta"]["models_sha256"] = study.model_hashes()
        f.write_text(json.dumps(r), encoding="utf-8")
    folder = study.freeze(now, tmp_path / "s")
    d = study.load(folder)
    assert len(d["models"]["time_factor.json"]["sha256"]) == 64
    items = study.items(d)
    study.add(folder, "trials", [dict(tester="T", revision=r, component=c, minutes=v["est_min"]) for (r, c), v in items.items() for _ in range(3)])
    _, _, claims, notes = study.analyse(folder)
    c = {x["id"]: x for x in claims}
    assert c["time"]["verdict"] == "NOT A TEST" and "fitted" in c["time"]["note"] and any("A" in n and "fitted" in n for n in notes)


def test_another_product_is_not_mistaken_for_the_fitted_one(analysed, runs):  # noqa: F811
    read = lambda f: json.loads(next(f.glob("*_score.json")).read_text(encoding="utf-8"))
    used = validate.fitted_on([read(runs["A"])])
    assert validate.used_for_fitting(read(runs["A"]), used) == "same file"
    assert validate.used_for_fitting(read(runs["B"]), used) == "same product"
    other = read(analysed("assemblies/print/revA/appliance_print_revA.step", "assemblies/print/revA/bom_print_revA.csv")[1])
    other["parts"] = {f"X_{k}": v for k, v in other["parts"].items()}
    for p in other["parts"].values():
        p["steps"] = []
    assert validate.used_for_fitting(other, used) is None


def test_page_shows_the_figures(client):  # noqa: F811
    s = client.post("/study", json={"job": "b" * 10}).get_json()["url"]
    for c, m in (("BATTERY", 1.7), ("FAN", 0.9), ("PCB", 1.1)):
        assert client.post(s + "/rows/trials", json=[{**TRIAL, "component": c, "minutes": m}]).status_code == 200
    page = client.get(s).text
    assert "Bland-Altman" in page and "Plain eDiM time" in page and "below the smallest amount of data" in page
    assert "Have you taken" in client.get(s + "/time").text


def test_changed_program_or_models_are_named(frozen, monkeypatch):  # noqa: F811
    monkeypatch.setattr(study, "code_sha", lambda: "0" * 64)
    assert any("program" in n for n in study.analyse(frozen)[3])


# ---------------------------------------------------------------- two people prepare the same file
def test_two_people_prepare_the_same_file(runs, tmp_path):  # noqa: F811
    other = tmp_path / "second"
    shutil.copytree(runs["A"], other)
    same = repro.compare(runs["A"], other)
    assert same["agreement"] == 1 and same["kappa"] == 1 and same["different"] == [] and same["product"]["difference"] == 0
    f = next(other.glob("*_bom.csv"))
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    next(r for r in rows if r["instance"] == "FAN")["category"] = "structure"
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    r = repro.compare(runs["A"], other)
    assert r["agreement"] == pytest.approx(1 - 1 / len(rows)) and [d["part"] for d in r["different"]] == ["FAN"] and 0 < r["kappa"] < 1
    with pytest.raises(ValueError, match="same CAD file"):
        repro.compare(runs["A"], runs["B"])


def test_limits_page_claims_no_validation(client):  # noqa: F811
    page = client.get("/limits").text
    assert "Nothing has been validated by trial yet" in page and "4000" in page.replace(",", "") and 'href="/limits"' in client.get("/").text
    assert not any(state == "Validated by trial" for _, state, _ in __import__("app").STATES)
