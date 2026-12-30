"""
ServiceScope step 5 - configurable scoring engine.

For every serviceable component it scores 8 criteria (0-100, 100 = easy), using the
disassembly plan from core/removal.py, the contact graph from core/contacts.py,
the BOM and the numbers in rules/rules.yaml. A deterministic safety gate caps the
score when a safety rule is broken. Every number comes with a plain-language reason
and a trace back to the STEP file, BOM line and rule version.

Run from the servicescope folder:
  python -m core.scoring --step assemblies/output/appliance_revA.step ^
      --bom assemblies/output/bom_revA.csv ^
      --removal assemblies/output/removal_revA.json ^
      --contacts assemblies/output/contacts_revA.json ^
      --rules rules/rules.yaml --out assemblies/output/score_revA.json
"""
import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

import yaml

from core.design import LEVELS, locked_by_row, repair_rates

CRITERIA = ["access", "step_count", "fastener_complexity", "replaceability",
            "repair_time", "ergonomics", "modularity", "safety"]


def check_rules(rules):
    """Stops the analysis when rules.yaml was edited in a way that would give meaningless scores."""
    W = rules.get("criteria_weights") or {}
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
    if set(W) != set(CRITERIA):
        raise ValueError(f"rules.yaml: criteria_weights must list exactly these criteria: {', '.join(CRITERIA)}")
    if not all(number(x) for x in W.values()):
        raise ValueError("rules.yaml: every weight must be a number of 0 or more")
    if abs(sum(W.values()) - 1) > 1e-6:
        raise ValueError(f"rules.yaml: the criteria weights add up to {sum(W.values()):g}. They must add up to 1")
    if not all(number(x) for x in (rules.get("component_weights") or {}).values()):
        raise ValueError("rules.yaml: every component weight must be a number of 0 or more")
    if "repair_frequency" in rules:
        F = (rules["repair_frequency"] or {}).get("weights") or {}
        if set(F) != set(LEVELS) or not all(number(x) and x > 0 for x in F.values()):
            raise ValueError(f"rules.yaml: repair_frequency needs a weight above 0 for {', '.join(LEVELS)}")
    for group, key in (("step_count", "full_scale_steps"), ("repair_time", "target_max_min")):
        if not number(rules[group][key]) or rules[group][key] == 0:
            raise ValueError(f"rules.yaml: {group}.{key} must be more than 0")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _clamp(x):
    return max(0.0, min(100.0, float(x)))


def _names(items):
    return ", ".join(items) if items else "none"


def _n(count, word):
    return f"{count} {word}" + ("" if count == 1 else "s")


def _few(items, n=3):
    """The first n names, for text that must stay short."""
    return _names(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


def _tool_name(rules, drive, size):
    """Driver name including its size, so M3 and M4 screws count as different bits."""
    base = rules["tools"].get(drive) or f"{drive} driver"
    code = rules.get("tool_size", {}).get(drive, {}).get(size, "")
    return f"{base} {code}".strip()


# ------------------------------------------------------------------ safety rules
def check_safety(name, info, steps, rules):
    """Return a list of violated rules: [{id, name, why}]."""
    material = info[name]["bom"].get("material", "")
    cat = lambda n: info[n]["category"]
    violations = []
    for r in rules["safety"]["rules"]:
        if material not in r.get("applies_to_material", [material]):
            continue
        if r["type"] == "energy_source_buried":
            before = [s["part"] for s in steps[:-1] if cat(s["part"]) == "component"]
            if before:
                violations.append({"id": r["id"], "name": r["name"],
                                   "why": f"{_few(before)} must be removed before {name}, "
                                          f"while the {material} battery is still connected"})
        elif r["type"] == "max_steps":
            if len(steps) > r["limit"]:
                violations.append({"id": r["id"], "name": r["name"],
                                   "why": f"{name} takes {len(steps)} steps to reach, the limit is {r['limit']}"})
    return violations


def subsystem_of(name, rules):
    """Subsystem whose keyword appears as a word in the part name (BATTERY_1 -> power)."""
    words = [re.sub(r"\d+$", "", w) for w in re.split(r"[^A-Z0-9]+", name.upper()) if w]
    best = None
    for sub, keys in rules["subsystems"].items():
        for k in keys:
            k = str(k).upper()
            for i, w in enumerate(words):
                if w in (k, k + "S") and (best is None or i > best[0]):
                    best = (i, sub)
    return best[1] if best else "other"


def explain_failure(error):
    """Plain-language version of a planner error."""
    e = error or "no removal sequence found"
    if "every direction is blocked by the fixed base" in e:
        return (f"{e.split(':')[0]} cannot leave the housing in a straight line. In reality it may tilt, "
                "bend or snap out, or the wrong part was chosen as the fixed base.")
    if "circular dependency" in e:
        return ("These parts block each other: " + e.split(": ", 1)[1] +
                ". One of them may have the wrong type, or they must be removed together.")
    return e[0].upper() + e[1:] + "."


def not_analysed(plan):
    """A part without a removal sequence gets no score: 0 would claim the design is bad."""
    return {"status": "not_analysed", "reason": explain_failure(plan.get("error")),
            "final_score": None, "weighted_score": None, "band": "Not analysed",
            "gate_triggered": False, "safety_violations": [], "criteria": {}, "steps": [],
            "metrics": {}, "recommendations": [], "justification": None}


def justify(name, final, weighted, crit, gate_hit, violations, cap):
    """Where the points went, largest loss first."""
    losses = sorted(({"criterion": c, "lost": round(100 * k["weight"] - k["contribution"], 1),
                      "why": k["why"], "formula": k["formula"]} for c, k in crit.items()),
                    key=lambda x: -x["lost"])
    losses = [x for x in losses if x["lost"] >= 0.1]
    label = lambda c: c.replace("_", " ")
    if losses:
        text = (f"{name} starts at 100 and loses {100 - weighted:.1f} points, mostly on "
                + " and ".join(f"{label(x['criterion'])} (-{x['lost']})" for x in losses[:2]) + ".")
    else:
        text = f"{name} loses no points."
    if gate_hit:
        text += " A safety rule is broken: " + "; ".join(v["why"] for v in violations) + "."
        if final < weighted:
            text += f" The score is therefore capped at {cap} instead of {weighted:.1f}."
    return {"summary": text, "losses": losses}


# ------------------------------------------------------------------ one component
def score_component(name, plan, info, contacts, rules, opening, attached, service,
                    clearance=None, time_fix=None):
    cat = lambda n: info[n]["category"]
    W = rules["criteria_weights"]
    if not plan["ok"]:
        return not_analysed(plan)
    else:
        steps = plan["steps"]
        pre = steps[:-1]
        units = [n for s in steps for n in s.get("unit", [])]      # come out as one block
        obstruct = [s["part"] for s in pre if cat(s["part"]) != "fastener"]
        obstruct += [n for n in units if cat(n) != "fastener" and n not in obstruct]
        obstruct_comp = [n for n in obstruct if cat(n) == "component"]
        fasteners = [s["part"] for s in steps if cat(s["part"]) == "fastener"]
        cables = [c for s in steps for c in s.get("unplug", [])]
        glued = lambda ns: sum(info[n]["bom"].get("fastener_type") == "adhesive" for n in ns)
        n_adh_total = sum(glued(s["with"]) for s in steps)
        n_adh_self = glued(steps[-1]["with"])
        crit = {}
        buried = [{"fastener": s["part"], "covered_by": s["was_blocked_by"]}
                  for s in steps if cat(s["part"]) == "fastener"
                  and len(s.get("was_blocked_by", [])) >= 2]

        # 1. access
        R = rules["access"]
        sc = _clamp(100 - R["per_obstructing_part"] * len(obstruct))
        why = (f"{_n(len(obstruct), 'part')} must come off first: {_names(obstruct)}" if obstruct
               else "nothing else has to come off first")
        if buried:
            why += f"; {_n(len(buried), 'fastener')} buried under other parts"
        if units:
            why += f"; it comes out as one unit with {_names(units)}, to be separated afterwards"
        modules = [s for s in steps if s.get("module")]
        if modules:
            why += f"; it sits in a module of {len(modules[0]['module'])} parts that is lifted out and opened on the bench"
        crit["access"] = {"score": sc, "why": why,
                          "formula": f"100 - {R['per_obstructing_part']} x {len(obstruct)} parts"}

        # 2. step count
        R = rules["step_count"]
        sc = _clamp(100 * (1 - (len(steps) - 1) / R["full_scale_steps"]))
        crit["step_count"] = {"score": sc, "why": f"{_n(len(steps), 'step')} in total "
                                                  f"(score hits 0 at {R['full_scale_steps']})",
                              "formula": f"100 x (1 - {len(steps) - 1} / {R['full_scale_steps']})"}

        # 3. fastener complexity
        R = rules["fastener_complexity"]
        pts, tools = 0.0, set()
        for f in fasteners:
            b = info[f]["bom"]
            t = b.get("fastener_type") or "screw"
            d = b.get("drive") or "none"
            sz = b.get("fastener_size") or ""
            pts += (R["type_weight"].get(t, 1.0) * R["drive_multiplier"].get(d, 1.0)
                    * R["size_multiplier"].get(sz, 1.0))
            tools.add(_tool_name(rules, d, sz))
        sc = _clamp(100 - R["penalty_per_point"] * pts)
        crit["fastener_complexity"] = {"score": sc, "why": f"{_n(len(fasteners), 'fastener')} = "
                                                           f"{pts:.1f} complexity points",
                                       "formula": f"100 - {R['penalty_per_point']} x {pts:.1f} points"}

        # 4. replaceability
        R = rules["replaceability"]
        sc = _clamp(100 - R["per_obstructing_component"] * len(obstruct_comp)
                    - R["per_adhesive_on_part"] * n_adh_self)
        crit["replaceability"] = {"score": sc, "why": (
            f"other components to disturb: {_names(obstruct_comp)}"
            + (f"; glued items on the part: {n_adh_self}" if n_adh_self else "")),
            "formula": (f"100 - {R['per_obstructing_component']} x {len(obstruct_comp)} components"
                        f" - {R['per_adhesive_on_part']} x {n_adh_self} adhesives")}

        # 5. repair time (rule-based estimate)
        R = rules["repair_time"]
        t = R["setup_min"]
        for f in fasteners:
            b = info[f]["bom"]
            t += R["per_fastener_min"].get(b.get("fastener_type") or "screw",
                                           R["default_fastener_min"])
        ride = [info[n]["bom"].get("fastener_type") for s in steps for n in s.get("with", [])]
        t += sum(R["per_fastener_min"].get(x, 0.0) for x in ride if x in ("nut", "washer"))
        t += R["part_lift_min"] * (sum(1 for s in steps if cat(s["part"]) != "fastener") + len(units))
        t += R["adhesive_peel_min"] * n_adh_total
        t += R.get("tool_change_min", 0.0) * max(0, len(tools) - 1)
        t += R.get("unplug_min", 0.0) * len(cables)
        t += R.get("unclip_min", 0.0) * sum(bool(s.get("snap")) for s in steps)
        t += R.get("tilt_min", 0.0) * sum(bool(s.get("tilt")) for s in steps)
        rule_min = t
        corrected = (time_fix or {}).get(name)
        records = (service or {}).get(name.upper())
        if records and records["n_records"] < R.get("min_service_records", 3):
            records = None
        source = ""
        if records:                                    # real repairs beat any estimate
            t = corrected = records["median_min"]
            source = f"median of {records['n_records']} service records"
        elif corrected is not None:
            t = float(corrected)
            source = "learned from timed repairs"
        sc = _clamp(100 * (1 - t / R["target_max_min"]))
        why = f"estimated {t:.1f} min (score hits 0 at {R['target_max_min']} min)"
        if corrected is not None:
            why = (f"rule estimate {rule_min:.1f} min, replaced by {t:.1f} min, {source} "
                   f"(score hits 0 at {R['target_max_min']} min)")
        crit["repair_time"] = {"score": sc, "why": why,
                               "formula": f"100 x (1 - {t:.1f} / {R['target_max_min']} min)"}
        est_minutes = round(rule_min, 2)

        # 6. ergonomics
        R = rules["ergonomics"]
        # how deep the part sits, measured along the way it comes out
        k, sg = "XYZ".index(steps[-1]["direction"][1]), 1 if steps[-1]["direction"][0] == "+" else -1
        edge, own = opening[1 if sg > 0 else 0][k], info[name]["bounds"][1 if sg > 0 else 0][k]
        depth = max(0.0, sg * (edge - own))
        extra_tools = max(0, len(tools) - 1)
        sc = _clamp(100 - R["penalty_per_mm_depth"] * depth
                    - R["penalty_per_extra_tool"] * extra_tools)
        why = (f"part sits {depth:.0f} mm below the housing opening; "
               f"tools: {_names(sorted(tools))}")
        issues = []
        before_clear = sc
        if clearance:
            P = rules["clearance"]["penalties"]
            for f in fasteners:
                c = clearance.get(f)
                if not c:
                    continue
                if c["shaft_status"] == "blocked":
                    sc -= P["per_shaft_blocked"]
                    issues.append(f"{f}: no screwdriver clearance (near {c['shaft_limited_by']})")
                elif c["shaft_status"] == "tight":
                    sc -= P["per_shaft_tight"]
                    issues.append(f"{f}: tight driver gap {c['shaft_gap_mm']} mm (near {c['shaft_limited_by']})")
                if c["hand_status"] == "blocked":
                    sc -= P["per_hand_blocked"]
                    issues.append(f"{f}: no room for the hand (near {c['hand_limited_by']})")
            sc = _clamp(sc)
            why += (f"; clearance problems: {len(issues)}" if issues
                    else "; all screws have driver and hand clearance")
        formula = (f"100 - {R['penalty_per_mm_depth']:g} x {depth:.0f} mm"
                   f" - {R['penalty_per_extra_tool']} x {extra_tools} extra tools")
        if issues:
            formula += f" - {before_clear - sc:.0f} for clearance"
        crit["ergonomics"] = {"score": sc, "why": why, "formula": formula}

        # 7. modularity
        R = rules["modularity"]
        nbrs = {n for n in contacts["adj"].get(name, [])
                if cat(n) != "fastener" and n not in attached}
        # a screw with its washer and nut is one fastener
        direct = {attached.get(n, n) for n in contacts["fastens"] if name in contacts["fastens"][n]}
        sc = _clamp(100 - R["per_extra_interface"] * max(0, len(nbrs) - 1)
                    - R["per_direct_fastener"] * len(direct))
        crit["modularity"] = {"score": sc, "why": (
            f"touches {_n(len(nbrs), 'part')} ({_names(sorted(nbrs))}); "
            f"held directly by {_n(len(direct), 'fastener')}"),
            "formula": (f"100 - {R['per_extra_interface']} x {max(0, len(nbrs) - 1)} extra contacts"
                        f" - {R['per_direct_fastener']} x {len(direct)} fasteners")}

        # 8. safety
        violations = check_safety(name, info, steps, rules)
        crit["safety"] = {"score": 0.0 if violations else 100.0,
                          "why": ("; ".join(v["why"] for v in violations)
                                  if violations else "no safety rule broken"),
                          "formula": "0 if a safety rule is broken, otherwise 100"}
        extra = {"estimated_repair_min": est_minutes, "reach_depth_mm": round(depth, 1),
                 "tools": sorted(tools), "obstructing_parts": obstruct,
                 "n_steps": len(steps), "n_fasteners": len(fasteners),
                 "buried_fasteners": buried, "clearance_issues": issues,
                 "cables_unplugged": cables, "time_source": source or "estimate",
                 "corrected_repair_min": (round(float(corrected), 2) if corrected is not None else None)}

    # weighted contributions
    for c in CRITERIA:
        crit[c]["weight"] = W[c]
        crit[c]["contribution"] = round(W[c] * crit[c]["score"], 2)
        crit[c]["score"] = round(crit[c]["score"], 1)
        crit[c]["formula"] += f" = {crit[c]['score']:g}" if c != "safety" else ""
    weighted = sum(crit[c]["contribution"] for c in CRITERIA)

    # deterministic safety gate
    gate = rules["safety"]["gate"]
    final, gate_hit = round(weighted, 1), False
    if gate["enabled"] and violations:
        final, gate_hit = min(final, gate["cap"]), True

    # recommendations
    recs = []
    if plan["ok"]:
        if extra["obstructing_parts"]:
            comps = [n for n in extra["obstructing_parts"] if cat(n) == "component" and n not in units]
            stay = [n for n in comps if locked_by_row(n, info[n]["bom"], rules)]
            comps = [n for n in comps if n not in stay]
            if stay:
                recs.append(f"{_few(stay)} must stay in place: make it quicker to take off, for example with fewer "
                            f"screws or a plug.")
            if comps:
                recs.append(f"Relocate {_few(comps)} so {name} can be reached without "
                            f"disturbing it.")
            others = [n for n in extra["obstructing_parts"] if cat(n) != "component" and n not in units]
            if others:
                recs.append(f"Check whether {_few(others)} can be made quick-release.")
        if extra["buried_fasteners"]:
            b = extra["buried_fasteners"][0]
            recs.append(f"Add access holes or move the covering parts: {_n(len(extra['buried_fasteners']), 'fastener')} "
                        f"buried, for example {b['fastener']} under {_few(b['covered_by'])}.")
        drivers = [t for t in extra["tools"] if not t.startswith("hands")]
        if len(drivers) > 1:
            recs.append(f"{len(drivers)} different driver bits are needed "
                        f"({_names(drivers)}): standardise the screw size or drive.")
        for msg in extra["clearance_issues"][:3]:
            recs.append(f"Clearance: {msg}. Open up the space around it or use a shorter driver.")
        if extra["n_fasteners"] > 8:
            recs.append(f"{extra['n_fasteners']} fasteners must be removed: use fewer, "
                        f"captive, or shared fasteners.")
        if extra["reach_depth_mm"] > rules["ergonomics"]["deep_reach_flag_mm"]:
            recs.append(f"{name} sits {extra['reach_depth_mm']:.0f} mm deep: consider a "
                        f"service access panel or a shallower position.")
        for v in violations:
            recs.insert(0, f"Fix the safety problem first: {v['why']}.")

    band = next(b["label"] for b in rules["bands"] if final >= b["min"])
    return {
        "status": "scored", "reason": None,
        "justification": justify(name, final, weighted, crit, gate_hit, violations, gate["cap"]),
        "final_score": round(final, 1), "weighted_score": round(weighted, 1),
        "band": band, "gate_triggered": gate_hit, "safety_violations": violations,
        "criteria": crit, "steps": steps, "metrics": extra, "recommendations": recs,
    }


# ------------------------------------------------------------------ whole assembly
def score_assembly(info, plans, contacts_json, rules, fixed, attached, meta=None,
                   service=None, clearance=None, time_fix=None):
    """info: {name: {category, bom, bounds}}, plans: removal.json['plans']."""
    check_rules(rules)
    adj, fastens = {}, {}
    for e in contacts_json["edges"]:
        adj.setdefault(e["a"], []).append(e["b"])
        adj.setdefault(e["b"], []).append(e["a"])
    for n in contacts_json["nodes"]:
        if n.get("category") == "fastener":
            fastens[n["id"]] = n.get("fastens", [])
    contacts = {"adj": adj, "fastens": fastens}

    opening = [[pick(info[f]["bounds"][side][k] for f in fixed) for k in range(3)]
               for side, pick in ((0, min), (1, max))]
    service = service or {}

    parts = {}
    for name, plan in plans.items():
        parts[name] = score_component(name, plan, info, contacts, rules, opening,
                                      attached, service, clearance, time_fix)
        parts[name]["trace"] = {
            "part": name,
            "bom_line": info[name]["bom"].get("bom_line", ""),
            "bom_row": info[name]["bom"],
            "geometry_bounds_mm": [[round(x, 2) for x in row] for row in info[name]["bounds"]],
            "rule_version": rules["version"],
            "service_record": service.get(name.upper()),
            **(meta or {}),
        }

    # roll-ups use only the parts that could be analysed
    ok = {n: p for n, p in parts.items() if p["status"] == "scored"}
    # what is repaired often counts more, in the product score and in the subsystems
    rates = repair_rates({n: info[n]["bom"] for n in parts}, rules, service)
    for n, p in parts.items():
        p["repair"] = rates[n]
    cw = {n: r["weight"] for n, r in rates.items()}

    def mean(names, value):
        tot = sum(cw[n] for n in names)
        return sum(cw[n] * value(ok[n]) for n in names) / tot if tot else sum(value(ok[n]) for n in names) / len(names)
    subsystems = {}
    for name in parts:
        subsystems.setdefault(subsystem_of(name, rules), []).append(name)
    sub_report = {}
    for s, names in subsystems.items():
        good = [n for n in names if n in ok]
        sub_report[s] = {
            "components": names, "not_analysed": [n for n in names if n not in ok],
            "final_score": round(mean(good, lambda p: p["final_score"]), 1) if good else None,
            "criteria": {c: {
                "score": round(mean(good, lambda p: p["criteria"][c]["score"]), 1),
                "contribution": round(mean(good, lambda p: p["criteria"][c]["contribution"]), 2)}
                for c in CRITERIA} if good else {},
        }

    product, band = None, "Not analysed"
    if ok and sum(cw[n] for n in ok) > 0:
        product = round(mean(list(ok), lambda p: p["final_score"]), 1)
        band = next(b["label"] for b in rules["bands"] if product >= b["min"])
        # the parts that are easy to analyse are also the easy ones to reach: an average of a few would flatter
        if len(ok) < rules["confidence"].get("min_coverage", 0.0) * len(parts):
            product, band = None, "Too few components analysed"
    return {
        "meta": {**(meta or {}), "rule_version": rules["version"],
                 "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "product": {"final_score": product, "band": band,
                    "calculation": _calculation(ok, cw, product),
                    "scored": len(ok), "components": len(parts),
                    "not_analysed": [n for n in parts if n not in ok],
                    "gate_triggered_on": [n for n, p in ok.items() if p["gate_triggered"]]},
        "subsystems": sub_report,
        "parts": parts,
    }


def _calculation(ok, cw, product):
    """The product score written out, or None when it is too long to read."""
    if product is None or len(ok) > 12:
        return None
    times = lambda n: f"{cw[n]:g} x {ok[n]['final_score']:g}" if cw[n] != 1 else f"{ok[n]['final_score']:g}"
    return f"({' + '.join(times(n) for n in ok)}) / {sum(cw[n] for n in ok):g} = {product}"


def rate_confidence(rep, rules, preflight_warnings, unsure, n_parts, notes, no_fasteners=False):
    """High / Medium / Low / None with the reasons. Describes this analysis of this file; it does
    not claim that the scoring weights have been validated against real repairs."""
    C = rules["confidence"]
    P = rep["product"]
    if not P["scored"]:
        return {"level": "None", "reasons": ["no component could be analysed"]}
    share = P["scored"] / P["components"]
    reasons = []
    if P["not_analysed"]:
        reasons.append(f"{len(P['not_analysed'])} of {P['components']} components could not be "
                       f"analysed and are left out of the score: {_names(P['not_analysed'])}")
    if unsure:
        reasons.append(f"the type of {len(unsure)} of {n_parts} parts is a guess nobody has confirmed")
    reasons += list(preflight_warnings) + list(notes)
    if no_fasteners or share < C["low_below_coverage"] or len(unsure) / max(n_parts, 1) > C["low_above_unsure"]:
        level = "Low"
    elif reasons or share < C["high_min_coverage"]:
        level = "Medium"
    else:
        level = "High"
    return {"level": level, "reasons": [r[:1].upper() + r[1:] for r in reasons]}


# ------------------------------------------------------------------ printing
def _score(x):
    return "n/a" if x is None else f"{x:.1f}"


def print_report(rep):
    p = rep["product"]
    print(f"\nPRODUCT SERVICEABILITY SCORE: {_score(p['final_score'])} / 100  ({p['band']}), "
          f"from {p['scored']} of {p['components']} components")
    if p.get("calculation"):
        print(f"  {p['calculation']}")
    if p["gate_triggered_on"]:
        print(f"  Safety gate triggered on: {', '.join(p['gate_triggered_on'])}")
    if rep.get("confidence"):
        print(f"  Confidence: {rep['confidence']['level']}")
        for r in rep["confidence"]["reasons"]:
            print(f"    - {r}")

    print("\nSubsystems:")
    for s, d in rep["subsystems"].items():
        print(f"  {s:<12} {_score(d['final_score']):>5}   ({', '.join(d['components'])})")

    for n, d in rep["parts"].items():
        if d["status"] != "scored":
            print(f"\n{n}: NOT ANALYSED. {d['reason']}")
            continue
        m = d["metrics"]
        print(f"\n{n}: {d['final_score']} / 100 ({d['band']}), {m['n_steps']} steps, "
              f"about {m['estimated_repair_min']} min")
        print(f"  {d['justification']['summary']}")
        print(f"  Repaired {d['repair']['level']} ({d['repair']['why']}): counts {d['repair']['weight']:g} x in the product score")
        for c in CRITERIA:
            k = d["criteria"][c]
            print(f"  {c.replace('_', ' '):<20}{k['contribution']:>5.1f} of {k['weight'] * 100:<3.0f} {k['why']}"
                  f"  [{k['formula']}]")
        for r in d["recommendations"]:
            print(f"  Improve: {r}")


# ------------------------------------------------------------------ CLI
def _read_service(path):
    """csv columns: part, minutes [, source, date, ticket]. Several rows per part are summarised."""
    if not path:
        return {}
    from core.loader import read_table
    rows = {}
    for r in read_table(path):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items() if not isinstance(v, list)}
        try:
            m = float(r["minutes"].replace(",", "."))
        except (KeyError, ValueError):
            continue
        if m > 0 and math.isfinite(m):
            rows.setdefault(r.get("part", "").upper(), []).append((m, r))
    out = {}
    for part, lst in rows.items():
        mins = [m for m, _ in lst]
        out[part] = {"n_records": len(mins), "mean_min": round(sum(mins) / len(mins), 2),
                     "median_min": round(statistics.median(mins), 2),
                     "sources": sorted({r.get("source") or Path(path).name for _, r in lst}),
                     "tickets": [r["ticket"] for _, r in lst if r.get("ticket")][:10]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score serviceability")
    ap.add_argument("--step", required=True)
    ap.add_argument("--bom", required=True)
    ap.add_argument("--removal", required=True, help="removal json from core.removal")
    ap.add_argument("--contacts", required=True, help="contacts json from core.contacts")
    ap.add_argument("--rules", default="rules/rules.yaml")
    ap.add_argument("--service", default=None, help="optional csv: part,minutes[,source,date,ticket]")
    ap.add_argument("--clearance", default=None, help="clearance json from core.clearance")
    ap.add_argument("--time-corrections", default=None, help="json from core.timemodel apply")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from core.loader import load_assembly      # needs cadquery, imported only here

    parts, _ = load_assembly(args.step, args.bom)
    info = {p.name: {"category": p.category, "bom": p.bom, "bounds": p.bounds.tolist()}
            for p in parts}
    removal = json.loads(Path(args.removal).read_text(encoding="utf-8"))
    contacts = json.loads(Path(args.contacts).read_text(encoding="utf-8"))
    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))

    clearance = None
    if args.clearance:
        clearance = json.loads(Path(args.clearance).read_text(encoding="utf-8"))["fasteners"]
    time_fix = None
    if args.time_corrections:
        time_fix = json.loads(Path(args.time_corrections).read_text(encoding="utf-8"))["corrected_min"]

    meta = {"step_file": Path(args.step).name, "step_sha256": _sha(args.step),
            "bom_file": Path(args.bom).name, "rules_file": Path(args.rules).name,
            "rules_sha256": _sha(args.rules)}
    rep = score_assembly(info, removal["plans"], contacts, rules, removal["fixed"],
                         removal["attached"], meta, _read_service(args.service),
                         clearance, time_fix)
    print_report(rep)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nScore report written to {args.out}")
