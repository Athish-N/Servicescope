"""One test for every bug found in the review of 2026-12-29."""
import json

import numpy as np
import pytest
import yaml

from conftest import ROOT
from core import loader, pipeline
from core.loader import clean_row, read_bom
from core.planner import AXES, Planner
from core.scoring import _read_service, check_rules

A = ROOT / "assemblies/output/appliance_revA.step"
BOM_A = ROOT / "assemblies/output/bom_revA.csv"


def _write(folder, text, encoding="utf-8", name="t.csv"):
    f = folder / name
    f.write_bytes(text.encode(encoding))
    return f


def _clean(**row):
    return clean_row({"instance": "X", **row})[0]


# ---------------------------------------------------------------- rules
@pytest.mark.parametrize("change", [
    lambda r: r["criteria_weights"].update(access=0.45),                      # adds up to 1.3
    lambda r: r["criteria_weights"].pop("safety"),
    lambda r: r["criteria_weights"].update(access=-0.15, safety=0.45),
    lambda r: r["criteria_weights"].update(access=float("nan")),
    lambda r: r["step_count"].update(full_scale_steps=0)])
def test_wrong_rules_stop_the_analysis(tmp_path, change):
    rules = yaml.safe_load((ROOT / "rules/rules.yaml").read_text(encoding="utf-8"))
    check_rules(rules)
    change(rules)
    f = tmp_path / "rules.yaml"
    f.write_text(yaml.safe_dump(rules), encoding="utf-8")
    prep = pipeline.prepare(A, tmp_path, bom_path=BOM_A)
    with pytest.raises(pipeline.PipelineError, match="rules.yaml"):
        pipeline.analyse(prep, tmp_path, rules_path=f)


# ---------------------------------------------------------------- BOM
@pytest.mark.parametrize("text", ["Li-ion", "Li-ion 18650", "LiPo 3.7V", "Li-Po battery 2000mAh", "Lithium Ion Cell", "LiFePO4"])
def test_lithium_is_recognised_in_every_spelling(text):
    assert _clean(category="component", material=text)["material"] == "Li-ion"


@pytest.mark.parametrize("text", ["NiMH", "Alkaline", "Aluminium", "Silicone, insulation"])
def test_other_materials_are_not_lithium(text):
    from core.ai_classify import _material
    assert _clean(category="component", material=text)["material"] == text
    assert _material(text) != "Li-ion"


def test_battery_connector_is_not_a_battery():
    row = lambda name, text="": clean_row({"instance": name, "category": "component", "description": text})[0]
    assert row("BATTERY_CONNECTOR").get("material") != "Li-ion"
    assert row("BATTERY_HOLDER").get("material") != "Li-ion"
    assert row("BATTERY_2")["material"] == "Li-ion"
    assert row("PACK1", "Li-ion battery pack")["material"] == "Li-ion"


def test_usual_spellings_of_screws_and_categories():
    r = _clean(category="Fasteners", fastener_type="Machine screw", fastener_size="m3 x 14", drive="PH1")
    assert (r["category"], r["fastener_type"], r["fastener_size"], r["drive"]) == ("fastener", "screw", "M3", "Phillips")
    assert _clean(category="fastener", fastener_type="bolt", drive="TORX")["drive"] == "Torx"


def test_part_listed_twice_with_different_details_is_reported(tmp_path):
    text = "instance,category,fastener_type\nA,fastener,screw\nA,structure,\nB,component,\nB,component,\n"
    notes = []
    rows = read_bom(_write(tmp_path, text), notes)
    assert rows["A"]["category"] == "fastener" and rows["A"]["review"] == "yes" and not rows["B"].get("review")
    assert len(notes) == 1 and "A is listed twice" in notes[0]


def test_bom_rows_without_a_part_are_reported(tmp_path):
    f = _write(tmp_path, BOM_A.read_text(encoding="utf-8") + "\nEXTRA_SCREW,99,x,fastener,Steel,screw,M3,Phillips\n")
    s = pipeline.run_pipeline(A, tmp_path / "out", f)
    assert s["product"]["final_score"] == pytest.approx(68.0)
    assert any("EXTRA_SCREW" in r for r in s["confidence"]["reasons"])


def test_bom_encodings(tmp_path):
    for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
        assert list(read_bom(_write(tmp_path, "instance;category\nLüfter;component\n", enc))) == ["Lüfter"]
    with pytest.raises(ValueError, match="Excel"):
        read_bom(_write(tmp_path, "PK\x03\x04zzz"))


def test_part_names_stay_unique(monkeypatch):
    real = loader._read_named_parts

    def renamed(*a):
        parts, note = real(*a)
        for i, n in ((5, "DUP"), (6, "DUP"), (7, "DUP#2")):
            parts[i] = (n, *parts[i][1:])
        return parts, note
    monkeypatch.setattr(loader, "_read_named_parts", renamed)
    names = [p.name for p in loader.load_assembly(A)[0]]
    assert len(names) == len(set(names)) == 41


# ---------------------------------------------------------------- service records
def test_service_records(tmp_path):
    read = lambda text, enc="utf-8": _read_service(_write(tmp_path, text, enc))
    assert read("part,minutes\nB,10\nB,20\nB,12\nB,14\n")["B"]["median_min"] == 13
    assert read("part;minutes\nB;10,5\n")["B"]["median_min"] == 10.5
    assert read("part,minutes,source\nB,10,Käufer\n", "cp1252")["B"]["n_records"] == 1
    assert read("part,minutes\nB,-5\nB,nan\nB,0\nB,inf\n") == {}


def test_unusable_service_file_is_reported(tmp_path):
    s = pipeline.run_pipeline(A, tmp_path / "out", BOM_A, service_path=_write(tmp_path, "nothing useful"))
    assert any("service records were not used" in r for r in s["confidence"]["reasons"])


# ---------------------------------------------------------------- removal
def test_label_on_a_cable_does_not_block():
    matrix = {"FAN": {"+Z": ["LABEL"], "+X": ["BASE"]}, "CABLE": {"+Z": []}}
    plan = Planner(matrix, {"BASE"}, {"LABEL": "CABLE"}, {}, {n: [0, 0, 0] for n in matrix},
                   plugged={"FAN": ["CABLE"]}).plan("FAN")
    assert plan["ok"] and [s["part"] for s in plan["steps"]] == ["FAN"]


def test_cables_are_unplugged_before_a_module_is_lifted():
    names = [f"M{i}" for i in range(14)]
    matrix = {n: {"+Z": [names[(i + 1) % 14]], "+X": ["BASE"] + ([names[i - 1]] if i > 1 else [])}
              for i, n in enumerate(names)}
    plan = Planner(matrix, {"BASE"}, {}, {}, {n: [0, 0, 0] for n in names}, plugged={"M3": ["CABLE"]}).plan("M3")
    assert plan["steps"][0]["module"] and plan["steps"][0]["unplug"] == ["CABLE"]
    assert sum("CABLE" in s.get("unplug", []) for s in plan["steps"]) == 1


def test_random_plans_can_be_carried_out():
    """Replays each plan: at every step the way must be free and the screws out."""
    rnd = np.random.default_rng(1)
    for _ in range(300):
        parts = [f"p{i}" for i in range(rnd.integers(2, 7))] + ["s0", "s1"]
        M = {p: {d: [q for q in [*parts, "BASE"] if q != p and rnd.random() < 0.25] for d in AXES} for p in parts}
        lock = {p: [s for s in ("s0", "s1") if rnd.random() < 0.25] for p in parts if p[0] == "p"}
        planner = Planner(M, {"BASE"}, {}, lock, {p: rnd.random(3) for p in parts})
        for p in parts:
            plan, gone = planner.plan(p), set()
            for s in plan["steps"] if plan["ok"] else []:
                now = {s["part"], *s.get("unit", [])}
                for m in now:
                    assert not (set(M[m][s["direction"]]) | set(lock.get(m, []))) - gone - now
                gone |= now


# ---------------------------------------------------------------- corrections and results
def test_editing_keeps_nuts_and_can_say_not_sure(tmp_path):
    import app
    prep = pipeline.prepare(A, tmp_path, bom_path=BOM_A)
    row = {r["instance"]: r for r in prep.rows}
    row["COVER_SCREW_1"]["fastener_type"] = "nut"
    assert app._type_of(row["COVER_SCREW_1"]) == "nut"
    pipeline.apply_edits(prep, {"FAN": {"category": "unknown"}}, tmp_path)
    row = {r["instance"]: r for r in prep.rows}
    assert row["FAN"]["category"] == "unknown" and row["FAN"]["review"] == "yes"


def test_own_part_list_keeps_its_doubts(tmp_path):
    """A list saved by the tool must not turn guesses into facts when it is loaded again."""
    first = pipeline.prepare(A, tmp_path / "a")
    first.rows[5].update(review="yes", reason="a guess")
    text = "instance,category,review,reason\n" + "".join(
        f"{r['instance']},{r['category']},{r['review']},{r['reason'].replace(',', ' ')}\n" for r in first.rows)
    again = pipeline.prepare(A, tmp_path / "b", bom_path=_write(tmp_path, text))
    assert [r["instance"] for r in again.rows if r["review"] == "yes"] == [first.rows[5]["instance"]]


def test_comparison_names_parts_found_in_one_version_only(tmp_path):
    from core.compare import compare
    pipeline.run_pipeline(A, tmp_path, BOM_A)
    read = lambda: json.loads(next(tmp_path.glob("*_score.json")).read_text(encoding="utf-8"))
    a, b = read(), read()
    del a["parts"]["PCB"], b["parts"]["FAN"]
    c = compare(a, b)
    assert c["only_in_a"] == ["FAN"] and c["only_in_b"] == ["PCB"]


def test_pdf_with_a_very_long_reason(tmp_path):
    from core.pdf_report import build_pdf
    long = ", ".join(f"PART_{i}" for i in range(900))
    stretch = lambda x: ({k: long if k == "why" else stretch(v) for k, v in x.items()} if isinstance(x, dict)
                         else [stretch(v) for v in x] if isinstance(x, list) else x)
    summary = pipeline.run_pipeline(A, tmp_path / "run", BOM_A)
    changed = stretch(summary)
    assert changed != summary
    build_pdf(changed, tmp_path / "x.pdf")
    assert (tmp_path / "x.pdf").stat().st_size > 5000


def test_malformed_request_is_refused(tmp_path, monkeypatch):
    import app
    monkeypatch.setattr(app, "RUNS", tmp_path)
    monkeypatch.setitem(app.JOBS, "0123456789", {"state": "review", "prep": type("P", (), {"rows": []})()})
    assert app.app.test_client().post("/confirm/0123456789", json=[1]).status_code == 400
