"""Phase B: time as a range, table slots, a separate access term, a cap for damage, how bundles are counted.
Trial data in these tests is made up to test the arithmetic. It says nothing about real repairs."""
import copy
import json

import numpy as np
import pytest
import trimesh

from core import access, validate
from core.scoring import basis, check_rules, score_assembly
from test_times import BOX, REV, RULES, row, score, step

T = {k: v["s"] for k, v in RULES["times"].items()}


def filled(**tables):
    return {**copy.deepcopy(RULES), **tables}


def table(factor, *leave_out):
    return {k: {"s": round(factor * s, 3), "source": "test"} for k, s in T.items() if k not in leave_out}


# ------------------------------------------------------------------ range
def test_time_is_a_range_around_the_estimate():
    m = score([step("S")], S=row("fastener", "screw"))["metrics"]
    share = RULES["repair_time"]["range"]
    assert m["scored_s"] == pytest.approx(9.2)
    assert m["range_s"] == pytest.approx([9.2 * (1 - share["published"]), 9.2 * (1 + share["published"])])


def test_a_team_assumption_makes_the_range_wider():
    share = RULES["repair_time"]["range"]
    m = score([step("R")], R=row("fastener", "rivet"))["metrics"]
    known = m["scored_s"] - T["rivet"]
    assert share["assumed"] > share["published"]
    assert m["range_s"][1] == pytest.approx(known * (1 + share["published"]) + T["rivet"] * (1 + share["assumed"]))


def test_what_the_cad_file_does_not_tell_makes_the_range_wider():
    p = RULES["repair_time"]["range"]["published"]
    m = score([step("S")], S=row("fastener", "screw", thread=None))["metrics"]          # length unknown: taken as long
    assert m["range_s"][0] == pytest.approx((m["scored_s"] - T["screw_long"] + T["screw_short"]) * (1 - p))
    S = {"S": row("fastener", "screw")}
    m = score([step("S", "-Z")], mass=(1, 8), **S)["metrics"]                            # one hand or two: unknown
    assert m["range_s"][1] == pytest.approx((m["scored_s"] - T["turn"] + T["turn_heavy"]) * (1 + p))


def test_the_range_is_shown_everywhere(analysed):
    s, out = analysed(*REV["A"])
    b = next(c for c in s["components"] if c["name"] == "BATTERY")
    assert b["range_s"] == pytest.approx([82.56, 123.84], abs=0.02) and b["seconds"] == pytest.approx(103.2)
    text = next(out.glob("*_report.txt")).read_text(encoding="utf-8")
    assert "83 to 124 s" in text and "not a confidence interval" in text


# ------------------------------------------------------------------ tables
def test_reassembly_uses_its_own_table_only_when_it_is_complete():
    S = {"S": row("fastener", "screw")}
    none = score([step("S")], **S)["time"]
    assert not RULES["reassembly_times"] and "not calibrated" in none["reassembly_note"]        # nobody gave the values yet
    full = score([step("S")], filled(reassembly_times=table(2)), **S)["time"]
    assert full["reassembly_s"] == pytest.approx(18.4) and "not calibrated" not in full["reassembly_note"]
    part = score([step("S")], filled(reassembly_times=table(2, "screw_short")), **S)["time"]
    assert part["reassembly_s"] == none["reassembly_s"] and "short screw" in part["reassembly_note"]


def test_second_table_is_shown_beside_and_never_scored():
    S = {"S": row("fastener", "screw")}
    plain = score([step("S")], **S)
    two = score([step("S")], filled(second_times={"name": "DaRT", "times": table(3)}), **S)
    assert plain["time"]["second"] is None and two["time"]["second"] == {"name": "DaRT", "removal_s": pytest.approx(27.6), "missing": []}
    assert two["final_score"] == plain["final_score"]
    gap = score([step("S")], filled(second_times={"name": "DaRT", "times": table(3, "position")}), **S)["time"]["second"]
    assert gap["removal_s"] is None and gap["missing"] == ["put the tool or fingers on a fastener"]


@pytest.mark.parametrize("bad", [{"screw": {"s": 1, "source": "x"}}, {"clip": {"s": 0, "source": "x"}}, {"clip": {"s": 1, "source": ""}}, {"clip": 1}])
def test_a_table_needs_known_tasks_positive_seconds_and_a_source(bad):
    for rules in (filled(reassembly_times=bad), filled(second_times={"name": "DaRT", "times": bad})):
        with pytest.raises(ValueError, match="clip|screw"):
            check_rules(rules)
    assert any(b["path"] == "reassembly_times.clip" and b["basis"] == "test" for b in basis(filled(reassembly_times=table(2))))


def trials(seconds, n=3):
    return [{"revision": "A", "component": k, "minutes": str(s / 60)} for k, s in seconds.items() for _ in range(n)]


def test_which_table_fits_the_trials_better():
    items = {("A", f"P{i}"): {"est_min": e / 60, "edim_min": e / 60, "second_min": 2 * e / 60, "second_name": "DaRT"}
             for i, e in enumerate((20, 30, 45, 60, 80, 110))}
    near = {f"P{i}": 1.05 * e for i, e in enumerate((20, 30, 45, 60, 80, 110))}
    r = validate.analyze_tables(items, trials(near))
    assert r["better"] == "eDiM" and r["error_pct"]["eDiM"] < r["error_pct"]["DaRT"]
    far = {k: 1.9 * s for k, s in near.items()}
    assert validate.analyze_tables(items, trials(far))["better"] == "DaRT"
    few = validate.analyze_tables(items, trials(near, 2))
    assert few["better"] is None and "TOO LITTLE DATA" in few["verdict"]
    assert validate.analyze_tables({k: {**v, "second_min": None} for k, v in items.items()}, trials(near)) is None


# ------------------------------------------------------------------ access term
def test_access_is_measured_from_the_cad_file(analysed):
    s, out = analysed(*REV["C"])
    rep = json.loads(next(out.glob("*_score.json")).read_text(encoding="utf-8"))["parts"]
    fan, battery = rep["FAN"]["time"]["access"], rep["BATTERY"]["time"]["access"]
    assert set(fan["measured"]) == set(access.FEATURES) and fan["measured"]["tool"] >= 1 and fan["measured"]["hand"] >= 1
    assert battery["measured"]["tool"] == battery["measured"]["hand"] == 0
    # by hand: 6 cover screws at the opening; plug top at z 33.6 and 2 bracket screws at z 17; the opening is at z 45
    assert battery["measured"]["depth"] == pytest.approx((45 - 33.6 + 2 * (45 - 17)) / 10, abs=0.15)
    assert fan["s"] == battery["s"] == 0 and "not used" in fan["note"]


def test_a_screw_under_a_shelf_is_out_of_sight():
    from core.clearance import evaluate_clearance
    def part(lo, hi, category="structure", kind=""):
        m = trimesh.creation.box(bounds=np.array([lo, hi], float))
        return {"verts": m.vertices, "faces": m.faces, "category": category, "bom": {"fastener_type": kind}}
    plug = part((-2, -2, 0), (2, 2, 4), "fastener", "plug")
    plan = {"plans": {"T": {"ok": True, "steps": [step("P"), step("T")]}}, "attached": {}}
    T_ = part((20, 20, 0), (30, 30, 5), "component")
    sees = lambda **more: evaluate_clearance({"P": plug, "T": T_, **more}, plan, RULES)["out_of_sight"]["T"]
    assert sees() == [] and sees(SHELF=part((-90, -90, 10), (90, 90, 12))) == ["P"]
    assert sees(SMALL=part((-3, -3, 10), (3, 3, 12))) == []                               # looking past it from the side


def made_up(per, noise=0.0, products=4):
    """Timed parts of several products: seconds = 1.2 x eDiM + per[0] x tight + per[1] x hand ..."""
    rng, out = np.random.default_rng(3), []
    for p in range(products):
        for k in range(5):
            x = [int(rng.integers(0, 4)), int(rng.integers(0, 3)), float(rng.uniform(0, 12)), int(rng.integers(0, 3))]
            est = float(rng.uniform(20, 100))
            obs = 1.2 * est + float(np.dot(per, x)) + noise * float(rng.normal()) * est
            out.append({"product": f"P{p}", "part": f"C{k}", "edim_s": est, "x": x, "trials_s": [obs] * 3})
    return out


def test_access_term_is_kept_only_when_it_helps_on_products_it_has_not_seen():
    good = access.fit(made_up([10, 6, 1, 8]))
    assert good["status"] == "FITTED" and access.usable(good) is None
    assert good["seconds"]["tool"] == pytest.approx(10, rel=0.05) and good["error_access"] < good["error_best_without"]
    useless = access.fit(made_up([0, 0, 0, 0], noise=0.1))
    assert useless["status"].startswith("NOT FITTED") and access.usable(useless)
    assert "3 products" in access.fit(made_up([10, 6, 1, 8], products=2))["status"]
    thin = made_up([10, 6, 1, 8])
    assert access.fit([{**r, "trials_s": r["trials_s"][:2]} for r in thin])["status"].startswith("NOT FITTED")
    assert access.usable({**good, "estimate": "old"}) and access.usable({**good, "seconds": {"tool": -1}})


def test_a_fitted_term_is_added_as_its_own_line():
    fit = access.fit(made_up([10, 6, 1, 8]))
    clear = {"fasteners": {"S": {"shaft_status": "tight", "hand_status": "ok", "shaft_gap_mm": 1, "shaft_limited_by": "T"}}, "out_of_sight": {"T": []}}
    info = {"T": row("component"), "BASE": row("structure"), "S": row("fastener", "screw")}
    plan = {"T": {"ok": True, "error": None, "steps": [step("S"), step("T")]}}
    p = score_assembly(info, plan, {"nodes": [], "edges": []}, RULES, ["BASE"], {}, clearance=clear, access_fit=fit)["parts"]["T"]
    assert p["time"]["removal_s"] == pytest.approx(9.2)                                  # the published part stays as it is
    assert p["time"]["access"]["s"] == pytest.approx(fit["seconds"]["tool"], abs=0.01)
    assert p["metrics"]["scored_s"] == pytest.approx(9.2 * fit["scale"] + fit["seconds"]["tool"], abs=0.02)


# ------------------------------------------------------------------ damage
def product(battery_steps, fan_ok=True, **info):
    info = {"BATTERY": row("component", material="NiMH"), "FAN": row("component"), "BASE": row("structure"), **info}
    ok = lambda steps: {"ok": True, "error": None, "steps": steps}
    plans = {"BATTERY": ok([*battery_steps, step("BATTERY")]) if battery_steps is not None else {"ok": False, "steps": [], "error": "stuck"},
             "FAN": ok([step("FAN")]) if fan_ok else {"ok": False, "steps": [], "error": "stuck"}}
    edges = [{"a": "BATTERY", "b": "PAD"}, {"a": "PAD", "b": "BASE"}] if "PAD" in info else []
    return score_assembly(info, plans, {"nodes": [], "edges": edges}, RULES, ["BASE"], {})


def test_an_often_repaired_part_that_needs_damage_caps_the_product():
    cap = RULES["damage"]["product_cap"]
    fine = product([step("S")], S=row("fastener", "screw"))["product"]
    assert fine["final_score"] > cap and fine["capped"] is None
    rivet = product([step("R")], R=row("fastener", "rivet"))["product"]
    assert rivet["final_score"] == cap and "BATTERY" in rivet["capped"]["why"] and "rivet" in rivet["capped"]["why"]
    assert rivet["capped"]["from"] > cap and rivet["band"] == "Poor" and "capped" in rivet["calculation"]
    info = {"BATTERY": row("component", material="NiMH"), "FAN": row("component"), "BASE": row("structure"), "PAD": row("other", "adhesive", description="Epoxy glue bead")}
    plans = {"BATTERY": {"ok": True, "error": None, "steps": [step("BATTERY", **{"with": ["PAD"]})]}, "FAN": {"ok": True, "error": None, "steps": [step("FAN")]}}
    glue = score_assembly(info, plans, {"nodes": [], "edges": [{"a": "BATTERY", "b": "PAD"}, {"a": "PAD", "b": "BASE"}]}, RULES, ["BASE"], {})["product"]
    assert glue["final_score"] == cap and "glue" in glue["capped"]["why"]


def test_glue_is_known_by_name_description_or_material():
    from core.scoring import _is_glue
    is_glue = lambda name, **bom: _is_glue(name, {"bom": bom})
    assert is_glue("GLUE_1") and is_glue("X", description="Epoxy bead") and is_glue("X", material="Resin")
    assert not any(is_glue(n) for n in ("THERMAL_PAD", "LABEL", "FOOT_1", "TAPE"))


def test_a_pad_that_may_simply_peel_off_is_named_but_does_not_cap():
    info = {"BATTERY": row("component", material="NiMH"), "FAN": row("component"), "BASE": row("structure"), "PAD": row("other", "adhesive", description="Thermal pad")}
    plans = {"BATTERY": {"ok": True, "error": None, "steps": [step("BATTERY", **{"with": ["PAD"]})]}, "FAN": {"ok": True, "error": None, "steps": [step("FAN")]}}
    p = score_assembly(info, plans, {"nodes": [], "edges": [{"a": "BATTERY", "b": "PAD"}, {"a": "PAD", "b": "BASE"}]}, RULES, ["BASE"], {})["product"]
    assert p["capped"] is None and p["final_score"] > RULES["damage"]["product_cap"]
    assert "PAD" in p["damage_unknown"] and "does not say" in p["damage_unknown"]


def test_no_way_out_also_caps_but_does_not_claim_damage():
    p = product(None)["product"]
    assert p["final_score"] == RULES["damage"]["product_cap"] and "no way out was found" in p["capped"]["why"]


def test_a_part_that_is_rarely_repaired_does_not_cap():
    assert product([], fan_ok=False)["product"]["capped"] is None


def test_the_cap_holds_in_the_sensitivity_cases():
    from core.sensitivity import cases
    rep = product([step("R")], R=row("fastener", "rivet"))
    assert all(c["product"] <= RULES["damage"]["product_cap"] for c in cases(rep, RULES))


# ------------------------------------------------------------------ bundles
def test_how_bundles_are_counted_is_written_down():
    s = [step("CASE", module=["CASE", "T", "S"] + [f"X{i}" for i in range(12)]), step("S")]
    p = score(s, CASE=row("structure"), S=row("fastener", "screw"), **{f"X{i}": row("structure") for i in range(12)})
    say = " ".join(p["bundles"])
    assert "15 parts" in say and "one lift" in say and "bench" in say
    assert {r["task"]: r["count"] for r in p["time"]["rows"]}["remove"] == 2               # the module, then T
    p = score([step("H", unit=["T2"], **{"with": ["T2"]})], H=row("structure"), T2=row("structure"))
    assert "separat" in " ".join(p["bundles"])
    assert score([])["bundles"] == []


def test_bought_in_units_are_listed_with_their_pieces(tmp_path):
    from core.pipeline import bundle_notes
    say = bundle_notes({"SERVO": 9, "PCB": 40}, {})
    assert "SERVO (9 pieces)" in say[0] and "one part" in say[0] and "never opened" in say[0]
