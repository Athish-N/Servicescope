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

from core.clearance import for_component
from core.compare import label
from core.design import LEVELS, locked_by_row, repair_rates
from core import access
from core.edim import TASKS, bundles, by_hand, estimate, glue_joints, part_info, tool_name, weight_range
from core.standards import NOTE, view

CRITERIA = ["access", "step_count", "fastener_complexity", "replaceability",
            "repair_time", "ergonomics", "modularity", "safety"]


NEEDED = ("criteria_weights", "access.per_obstructing_part", "step_count.full_scale_steps", "fastener_complexity.type_weight",
          "fastener_complexity.drive_multiplier", "fastener_complexity.size_multiplier", "fastener_complexity.penalty_per_point",
          "fastener_complexity.penalty_per_extra_tool", "replaceability.per_obstructing_component",
          "replaceability.per_adhesive_on_part", "times", "repair_time.limits_s", "repair_time.product_type", "repair_time.reassembly_factor",
          "repair_time.min_service_records", "repair_time.many_steps", "ergonomics.arm_opening_mm",
          "ergonomics.width_per_depth", "service_depth.warn_steps", "modularity.per_extra_interface", "tools", "safety.gate.enabled",
          "safety.gate.cap", "safety.rules", "damage.product_cap", "repair_time.range.published", "repair_time.range.assumed", "bands", "confidence", "basis")
NUMBERS = ("access", "step_count", "fastener_complexity", "replaceability", "repair_time", "ergonomics", "modularity",
           "clearance", "confidence", "damage", "service_depth")
# Which measurement feeds which criterion. Every fault costs points in one place only; tests/test_honest_score.py checks it.
FEEDS = [
    {"criterion": "access", "measures": "covers and brackets that come off first", "not_here": "their screws: fastener time"},
    {"criterion": "step_count", "measures": "turns of the product, plugs, lids to unclip, parts to tilt",
     "not_here": "parts taken off: access and replaceability; the number of steps: a warning without points"},
    {"criterion": "fastener_complexity", "measures": "kind, drive and size of the hardest fastener, number of tools", "not_here": "how many fasteners: fastener time"},
    {"criterion": "replaceability", "measures": "other components that come off first, items glued to the part", "not_here": "covers: access"},
    {"criterion": "repair_time", "measures": "seconds of work on the fasteners",
     "not_here": "the rest of the removal time (changing tools, looking for screws, turning, unplugging, taking parts away): shown, counted under its own criterion"},
    {"criterion": "ergonomics", "measures": "room for the hand around the part, room for driver and hand at each screw", "not_here": "parts that have come off by then"},
    {"criterion": "modularity", "measures": "parts it touches that stay in place", "not_here": "parts that come off first, cables, glued items, fasteners"},
    {"criterion": "safety", "measures": "a lithium battery that is still connected while other components come off", "not_here": "how many steps it takes"},
]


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
    for path in NEEDED:
        at = rules
        for key in path.split("."):
            if not isinstance(at, dict) or key not in at:
                raise ValueError(f"rules.yaml: {path} is missing")
            at = at[key]

    def walk(at, path):
        """Every single value in these sections is a number of 0 or more."""
        if isinstance(at, dict):
            for k, v in at.items():
                walk(v, f"{path}.{k}")
        elif path == "repair_time.product_type":
            return
        elif not number(at):
            raise ValueError(f"rules.yaml: {path} must be a number of 0 or more, not {at!r}")
    for section in NUMBERS:
        if section in rules:
            walk(rules[section], section)
    T = rules["times"] or {}
    if set(T) != set(TASKS):
        raise ValueError(f"rules.yaml: times must list exactly these tasks: {', '.join(TASKS)}")
    for k, t in T.items():
        if not isinstance(t, dict) or not number(t.get("s")) or not str(t.get("source") or "").strip():
            raise ValueError(f"rules.yaml: times.{k} needs s (seconds, 0 or more) and a source")
    for title, table in (("reassembly_times", rules.get("reassembly_times")), ("second_times", (rules.get("second_times") or {}).get("times"))):
        for k, t in (table or {}).items():
            if k not in TASKS:
                raise ValueError(f"rules.yaml: {title}.{k} is not a known task. Known are: {', '.join(TASKS)}")
            if not isinstance(t, dict) or not number(t.get("s")) or not t["s"] or not str(t.get("source") or "").strip():
                raise ValueError(f"rules.yaml: {title}.{k} needs s (seconds, more than 0) and a source")
    if (rules.get("second_times") or {}).get("times") and not str(rules["second_times"].get("name") or "").strip():
        raise ValueError("rules.yaml: second_times needs a name")
    if any(x >= 1 for x in rules["repair_time"]["range"].values()):
        raise ValueError("rules.yaml: the shares under repair_time.range must be from 0 to below 1")
    if rules["damage"]["product_cap"] > 100:
        raise ValueError("rules.yaml: damage.product_cap must be a number from 0 to 100")
    if not all(isinstance(b, dict) and b.get("path") and b.get("what") and b.get("basis") for b in rules["basis"] or [{}]):
        raise ValueError("rules.yaml: every line under basis needs path, what and basis")
    for path in ("step_count.full_scale_steps", "ergonomics.arm_opening_mm", "ergonomics.width_per_depth", "clearance.shaft_length_mm",
                 "clearance.hand_radius_mm", "clearance.hand_length_mm"):
        group, key = path.split(".")
        if group in rules and rules[group][key] == 0:
            raise ValueError(f"rules.yaml: {path} must be more than 0")
    for path in ("repair_time.min_service_records", "repair_frequency.min_records"):
        group, key = path.split(".")
        n = (rules.get(group) or {}).get(key, 1)
        if not number(n) or n < 1:
            raise ValueError(f"rules.yaml: {path} must be 1 or more")
    limits = rules["repair_time"]["limits_s"]
    if not limits or not all(limits.values()) or rules["repair_time"]["product_type"] not in limits:
        raise ValueError("rules.yaml: repair_time.limits_s needs seconds above 0 for every product type, and product_type must be one of them")
    gate = rules["safety"]["gate"]
    if not isinstance(gate["enabled"], bool):
        raise ValueError("rules.yaml: safety.gate.enabled must be true or false")
    if not number(gate["cap"]) or gate["cap"] > 100:
        raise ValueError("rules.yaml: safety.gate.cap must be a number from 0 to 100")
    for r in rules["safety"]["rules"] or []:
        if r.get("type") != "energy_source_buried":
            raise ValueError(f"rules.yaml: safety rule {r.get('id')} has an unknown type {r.get('type')!r}")
    low = [b.get("min") for b in rules["bands"] or []]
    if not low or not all(number(x) and x <= 100 for x in low) or low != sorted(low, reverse=True) or low[-1] != 0:
        raise ValueError("rules.yaml: bands must run from high to low and end at 0")
    if any(x > 1 for x in rules["confidence"].values()):
        raise ValueError("rules.yaml: the shares under confidence must be from 0 to 1")


def basis(rules):
    """[{path, what, value, basis}]: where every number in rules.yaml comes from."""
    def show(at):
        if isinstance(at, dict):
            return ", ".join(f"{label(str(k))} {show(v)}" for k, v in at.items()
                             if not isinstance(v, (str, bool)) and show(v))
        if isinstance(at, list):
            return ", ".join(f"{v['label']} from {v['min']:g}" if "label" in v else show(v) for v in at
                             if isinstance(v, dict) and ("label" in v or show(v)))
        return f"{at:g}" if isinstance(at, (int, float)) else ""
    out = []
    for b in rules["basis"]:
        at = rules
        for key in b["path"].split("."):
            at = at.get(key) if isinstance(at, dict) else None
        out.append({**b, "value": show(at) or "yes or no"})
    return out + [{"path": f"times.{k}", "what": f"Time: {TASKS[k]}", "value": f"{t['s']:g} s", "basis": t["source"]}
                  for k, t in rules["times"].items()] + [
        {"path": f"{path}.{k}", "what": f"{title}: {TASKS[k]}", "value": f"{t['s']:g} s", "basis": t["source"]}
        for path, title, table in (("reassembly_times", "Reassembly", rules.get("reassembly_times")),
                                   ("second_times.times", (rules.get("second_times") or {}).get("name"), (rules.get("second_times") or {}).get("times")))
        for k, t in (table or {}).items()]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clamp(x):
    return max(0.0, min(100.0, float(x)))


def _names(items):
    return ", ".join(items) if items else "none"


def _n(count, word, many=None):
    return f"{count} {word if count == 1 else many or word + 's'}"


def _few(items, n=3):
    """The first n names, for text that must stay short."""
    return _names(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


# ------------------------------------------------------------------ safety rules
def safety_applies(name, info, rules):
    return any(info[name]["bom"].get("material", "") in r.get("applies_to_material", [info[name]["bom"].get("material", "")])
               for r in rules["safety"]["rules"] or [])


def check_safety(name, info, steps, rules):
    """Return a list of violated rules: [{id, name, why}]."""
    material = info[name]["bom"].get("material", "")
    cat = lambda n: info[n]["category"]
    violations = []
    for r in rules["safety"]["rules"]:
        if material not in r.get("applies_to_material", [material]):
            continue
        if r["type"] == "energy_source_buried":
            # once every plug of the battery that the CAD file shows is pulled, nothing is live any more
            pulled = [i for i, s in enumerate(steps) if name in s.get("plug", [])]
            live = steps[:max(pulled)] if pulled else steps
            before = [s["part"] for s in live if s is not steps[-1] and cat(s["part"]) == "component"]
            # parts that come out in one piece with the battery, or in one module, move while it is live
            joined = {n for s in live for n in [*s.get("unit", []), *s.get("module", [])]}
            joined = sorted(n for n in joined if n != name and n not in before and cat(n) == "component")
            if joined and not before:
                violations.append({"id": r["id"], "name": r["name"],
                                   "why": f"{name} only comes out together with {_few(joined)}, "
                                          f"while the {material} battery is still connected"})
            if before:
                violations.append({"id": r["id"], "name": r["name"],
                                   "why": f"{_few(before)} must be removed before {name}, "
                                          f"while the {material} battery is still connected"})
    return violations


def unconfirmed(info, steps=None, name=None):
    """Parts named by AI that nobody confirmed: in the whole product, or only the component and what its steps touch."""
    near = None if steps is None else {name, *(s["part"] for s in steps),
                                       *(n for s in steps for k in ("with", "unit", "module", "plug", "unplug") for n in s.get(k) or [])}
    return sorted(n for n, p in info.items() if p["bom"].get("source") == "ai" and (near is None or n in near))


FAILED = "FAIL (safety)"                # the rating of a part with a broken safety rule, and of its product

UNRELIABLE = "Not reliable"             # the rating of a product whose score rests on input that is probably wrong


def time_limit(rules, chosen=None):
    """The removal time at which a part gets no points: {seconds, product_type, basis}. chosen: a product type of rules.yaml, or seconds."""
    limits = rules["repair_time"]["limits_s"]
    if chosen is None or chosen in limits:
        kind = chosen or rules["repair_time"]["product_type"]
        return {"seconds": limits[kind], "product_type": kind, "basis": "team assumption in rules.yaml"}
    try:
        s = float(chosen)
    except (TypeError, ValueError):
        s = math.nan
    if not math.isfinite(s) or s <= 0:
        raise ValueError(f"the time limit must be a number of seconds above 0, or one of: {', '.join(limits)}")
    return {"seconds": s, "product_type": None, "basis": "entered by the user"}


def doubt(rep, reasons):
    """Marks the product score as not reliable. The score stays, but every page shows the warning first."""
    p = rep["product"]
    p["unreliable"] = [*p.get("unreliable", []), *reasons]
    if p["unreliable"] and p["final_score"] is not None:
        p["band"] = UNRELIABLE
    return rated(rep)


def rated(rep):
    """A report or summary in which no safety failure carries a rating by points. Also for results saved before this rule."""
    parts = rep.get("parts")
    for p in [rep.get("product") or {}, *rep.get("components", []), *(parts.values() if isinstance(parts, dict) else [])]:
        if p.get("safety") == "FAIL" and p.get("final_score", p.get("score")) is not None:
            p["band"] = FAILED
    return rep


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
            "final_score": None, "weighted_score": None, "band": "Not analysed", "service_depth": None, "safety": None, "time": None, "bundles": [], "damage": None, "standards": None,
            "gate_triggered": False, "safety_violations": [], "criteria": {}, "steps": [],
            "metrics": {}, "recommendations": [], "justification": None}


def justify(name, final, weighted, crit, gate_hit, violations, cap):
    """Where the points went, largest loss first."""
    losses = sorted(({"criterion": c, "lost": round(100 * k["weight"] - k["contribution"], 1),
                      "why": k["why"], "formula": k["formula"]} for c, k in crit.items()),
                    key=lambda x: -x["lost"])
    losses = [x for x in losses if x["lost"] >= 0.1]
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
                    clearance=None, time_fix=None, calibration=None, mass=None, access_fit=None, limit=None, lean=False):
    limit = limit or time_limit(rules)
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
        plugs = [s["part"] for s in steps if cat(s["part"]) == "fastener" and info[s["part"]]["bom"].get("fastener_type") == "plug"]
        fasteners = [s["part"] for s in steps if cat(s["part"]) == "fastener" and s["part"] not in plugs]
        cables = [c for s in steps for c in s.get("unplug", [])] + plugs
        glued = lambda ns: sum(info[n]["bom"].get("fastener_type") == "adhesive" for n in ns)
        n_adh_self = glued(steps[-1]["with"])
        crit = {}
        buried = [{"fastener": s["part"], "covered_by": s["was_blocked_by"]}
                  for s in steps if s["part"] in fasteners
                  and len(s.get("was_blocked_by", [])) >= 2]

        # Each criterion measures something of its own; how much of everything there is counts once, in the time.
        # 1. access: covers and brackets in the way
        R = rules["access"]
        covers = [n for n in obstruct if n not in obstruct_comp]
        sc = _clamp(100 - R["per_obstructing_part"] * len(covers))
        why = (f"{_n(len(covers), 'cover or bracket', 'covers or brackets')} must come off first: {_names(covers)}" if covers
               else "no cover or bracket has to come off first")
        if buried:
            why += f"; {_n(len(buried), 'fastener')} buried under other parts"
        if units:
            why += f"; it comes out as one unit with {_names(units)}, to be separated afterwards"
        modules = [s for s in steps if s.get("module")]
        if modules:
            why += f"; it sits in a module of {len(modules[0]['module'])} parts that is lifted out and opened on the bench"
        crit["access"] = {"score": sc, "why": why,
                          "formula": f"100 - {R['per_obstructing_part']} x {len(covers)} parts"}

        room = for_component(clearance, name) if clearance and "fasteners" in clearance else {}
        time = estimate(steps, info, rules, contacts["adj"], room, mass)
        time["access"] = access.term(access.measure(name, steps, info, room, clearance, opening), access_fit)

        # 2. handling (key: step_count): what is neither a part taken off nor a fastener
        R = rules["step_count"]
        moves = [(time["turns"], "turn of the product", "turns of the product"), (len(cables), "plug", "plugs"),
                 (sum(bool(s.get("snap")) for s in steps), "lid to unclip", "lids to unclip"),
                 (sum(bool(s.get("tilt")) for s in steps), "part to tilt", "parts to tilt")]
        n_moves = sum(m[0] for m in moves)
        sc = _clamp(100 * (1 - n_moves / R["full_scale_steps"]))
        crit["step_count"] = {"score": sc, "why": (
            "extra handling: " + (", ".join(_n(*m) for m in moves if m[0]) or "none")
            + f" (score hits 0 at {R['full_scale_steps']})"),
            "formula": f"100 x (1 - {n_moves} / {R['full_scale_steps']})"}

        # 3. fastener complexity: the hardest one, and how many kinds of tool
        R = rules["fastener_complexity"]
        tools = {tool_name(rules, info[f]["bom"]) for f in fasteners}
        extra_tools = max(0, sum(not by_hand(t) for t in tools) - 1)

        def points(f):
            b = info[f]["bom"]
            return (R["type_weight"].get(b.get("fastener_type") or "screw", 1.0)
                    * R["drive_multiplier"].get(b.get("drive") or "none", 1.0)
                    * R["size_multiplier"].get(b.get("fastener_size") or "", 1.0))
        hardest = max(fasteners, key=points, default=None)
        pts = points(hardest) if hardest else 0.0
        sc = _clamp(100 - R["penalty_per_point"] * pts - R["penalty_per_extra_tool"] * extra_tools)
        crit["fastener_complexity"] = {"score": sc, "why": (
            f"hardest fastener {hardest} = {pts:.1f} points; tools: {_names(sorted(tools))}" if hardest
            else "no fasteners in the way"),
            "formula": (f"100 - {R['penalty_per_point']} x {pts:.1f} points"
                        f" - {R['penalty_per_extra_tool']} x {extra_tools} extra tools")}

        # 4. replaceability: working parts that are disturbed
        R = rules["replaceability"]
        sc = _clamp(100 - R["per_obstructing_component"] * len(obstruct_comp)
                    - R["per_adhesive_on_part"] * n_adh_self)
        crit["replaceability"] = {"score": sc, "why": (
            f"other components to disturb: {_names(obstruct_comp)}"
            + (f"; glued items on the part: {n_adh_self}" if n_adh_self else "")),
            "formula": (f"100 - {R['per_obstructing_component']} x {len(obstruct_comp)} components"
                        f" - {R['per_adhesive_on_part']} x {n_adh_self} adhesives")}

        # 5. fastener time, a part of the removal time, see core/edim.py
        R = rules["repair_time"]
        removal, source, corrected = time["removal_s"], "estimate", None
        if name in (time_fix or {}):
            corrected, source = float(time_fix[name]) * 60, "learned from timed repairs"
        elif calibration:
            corrected, source = removal * calibration["factor"], f"calibrated with {calibration['items_train']} timed parts"
        margin = calibration["error_after"] if calibration and source.startswith("calibrated") else None
        if access_fit and time["access"]["measured"] is not None and name not in (time_fix or {}):
            corrected, margin = removal * access_fit["scale"] + time["access"]["s"], access_fit["error_access"]
            source = f"with limited access, {time['access']['note']}"
        used = removal if corrected is None else corrected
        # trials say how far the times are off; without them the range rests on assumptions
        ends = [used * (1 - margin), used * (1 + margin)] if margin is not None else [
            x * (used / removal if removal else 1) for x in (time["low_s"], time["high_s"])]
        time["range_s"] = [round(max(0.0, x), 2) for x in ends]
        time["range_note"] = ("the average error on parts left out of the trials" if margin is not None else
                              "from assumed errors") + ", not a confidence interval"
        work = time["fastener_s"] * (used / removal if removal else 1)
        sc = _clamp(100 * (1 - work / limit["seconds"]))
        why = (f"{work:.0f} s of work on {_n(len(fasteners), 'fastener')}; taking the part out takes {seconds(time['range_s'])} in all, "
               f"middle {used:.0f} s")
        if corrected is not None:
            why += f" ({source}; standard times give {removal:.0f} s)"
        crit["repair_time"] = {"score": sc, "why": f"{why} (score hits 0 at {limit['seconds']:g} s)",
                               "formula": f"100 x (1 - {work:.0f} / {limit['seconds']:g} s)"}
        # a service record covers the whole visit, not the removal on the bench: shown, not scored
        records = (service or {}).get(name.upper())
        if records and records["n_records"] < R["min_service_records"]:
            records = None

        # 6. ergonomics
        R = rules["ergonomics"]
        # how deep the part sits, measured along the way it comes out
        k, sg = "XYZ".index(steps[-1]["direction"][1]), 1 if steps[-1]["direction"][0] == "+" else -1
        edge, own = opening[1 if sg > 0 else 0][k], info[name]["bounds"][1 if sg > 0 else 0][k]
        depth = max(0.0, sg * (edge - own))
        gap = (clearance or {}).get("opening", {}).get(name)
        if gap is None:                                # without the clearance check: the base as an empty box
            wide, need = min(opening[1][x] - opening[0][x] for x in range(3) if x != k), min(depth * R["width_per_depth"], R["arm_opening_mm"])
            gap = {"share": min(1.0, wide / need) if need else 1.0, "free_mm": wide, "needed_mm": need, "near": "the housing"}
        if steps[-1].get("module") or modules:         # opened on the bench, not inside the product
            depth = 0.0
        sc = _clamp(100 * gap["share"])
        why = (f"part sits {depth:.0f} mm below the housing opening; " + ("the opening is wide enough for the hand" if gap["share"] >= 1 else
               f"only {gap['free_mm']:.0f} mm wide near {gap['near']}, {gap['needed_mm']:.0f} mm needed for a hand that deep"))
        issues = []
        before_clear = sc
        wires, hands = [], []
        if clearance and "fasteners" in clearance:
            P = rules["clearance"]["penalties"]
            skipped = [f for f in fasteners if f in clearance.get("unchecked", ())]
            for f in fasteners:
                c = room.get(f)
                if not c:
                    continue
                if c.get("cable_in_way"):
                    wires.append(f"{c['cable_in_way']} lies in the way of the tool at {f}")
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
                    else "; all checked screws have driver and hand clearance" if skipped or not room
                    else "; all screws have driver and hand clearance")
            if skipped:
                why += f"; not checked: {_few(skipped)}"
            if wires:
                why += f"; {_few(wires, 2)} and has to be pushed aside"
            say = {"grip": "no finger room to grip {0} (near {1})", "clip": "no finger room to press {0} (near {1})",
                   "plug": "no finger room to unplug {0} (near {1})"}
            hands = [say[h["what"]].format(h["part"], h["near"]) for h in clearance.get("reach", {}).get(name, [])]
            if hands:
                why += f"; check by hand, no points lost: {_few(hands, 2)}"
        formula = "100" if gap["share"] >= 1 else f"100 x {gap['free_mm']:.0f} / {gap['needed_mm']:.0f} mm"
        if issues:
            formula += f" - {before_clear - sc:.0f} for clearance"
        crit["ergonomics"] = {"score": sc, "why": why, "formula": formula}

        # 7. modularity
        R = rules["modularity"]
        nbrs = {n for n in contacts["adj"].get(name, [])
                if cat(n) != "fastener" and n not in attached and n not in obstruct and info[n]["bom"].get("fastener_type") != "cable"}
        sc = _clamp(100 - R["per_extra_interface"] * max(0, len(nbrs) - 1))
        crit["modularity"] = {"score": sc, "why": f"touches {_n(len(nbrs), 'part')} that {'stays' if len(nbrs) == 1 else 'stay'} in place ({_names(sorted(nbrs))})",
                              "formula": f"100 - {R['per_extra_interface']} x {max(0, len(nbrs) - 1)} extra contacts"}

        # 8. safety
        guessed = unconfirmed(info, steps, name)
        violations = [] if guessed else check_safety(name, info, steps, rules)
        crit["safety"] = {"score": 0.0 if violations else 100.0,
                          "why": ("; ".join(v["why"] for v in violations)
                                  if violations else f"not checked: {_few(guessed)} was named by AI and nobody has confirmed it" if guessed
                                  else "no safety rule broken"),
                          "formula": "0 if a safety rule is broken, otherwise 100"}
        extra = {"estimated_repair_min": round(removal / 60, 2), "removal_s": removal, "scored_s": round(used, 2), "fastener_s": round(work, 2), "hand_share": gap["share"], "range_s": time["range_s"],
                 "reassembly_s": time["reassembly_s"], "time_warnings": time["warnings"], "reach_depth_mm": round(depth, 1),
                 "tools": sorted(tools), "obstructing_parts": obstruct,
                 "n_steps": len(steps), "n_fasteners": len(fasteners),
                 "buried_fasteners": buried, "clearance_issues": issues,
                 "cables_in_way": wires, "hand_issues": hands,
                 "cables_unplugged": cables, "time_source": source,
                 "recorded_min": records["median_min"] if records else None,
                 "n_records": records["n_records"] if records else 0,
                 "corrected_repair_min": (round(corrected / 60, 2) if corrected is not None else None)}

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
    if plan["ok"] and not lean:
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
        if extra["hand_issues"]:
            recs.append(f"Check by hand: {extra['hand_issues'][0]}.")
        if extra["n_fasteners"] > 8:
            recs.append(f"{extra['n_fasteners']} fasteners must be removed: use fewer, "
                        f"captive, or shared fasteners.")
        if gap["share"] < 1:
            recs.append(f"The opening over {name} is only {gap['free_mm']:.0f} mm wide near {gap['near']}: widen it, "
                        f"or move {name} closer to the opening.")
        for v in violations:
            recs.insert(0, f"Fix the safety problem first: {v['why']}.")

    band = next(b["label"] for b in rules["bands"] if final >= b["min"])
    many = rules["service_depth"]["warn_steps"]
    return {
        "service_depth": f"{len(steps)} steps to take it out, more than {many:g}. This costs no points of its own" if len(steps) > many else None,
        "status": "scored", "reason": None, "safety": "FAIL" if violations else "NOT CHECKED" if guessed else "PASS" if safety_applies(name, info, rules) else None,
        "time": time, "bundles": [] if lean else bundles(steps, info), "damage": _damage(steps, info, contacts["adj"]), "standards": None if lean else view(steps, info, rules, contacts["adj"]),
        "justification": None if lean else justify(name, final, weighted, crit, gate_hit, violations, gate["cap"]),
        "final_score": round(final, 1), "weighted_score": round(weighted, 1),
        "band": band, "gate_triggered": gate_hit, "safety_violations": violations,
        "criteria": crit, "steps": steps, "metrics": extra, "recommendations": recs,
    }


# ------------------------------------------------------------------ whole assembly
def score_assembly(info, plans, contacts_json, rules, fixed, attached, meta=None,
                   service=None, clearance=None, time_fix=None, calibration=None, mass=None, access_fit=None, time_limit=None, lean=False):
    """info: edim.part_info(parts), plans: removal.json['plans'], time_fix: learned minutes per component,
    calibration: {factor, items_train, error_after}, access_fit: see core/access.py, mass: weight of the product in kg, or a range,
    time_limit: a product type of rules.yaml or seconds, lean: scores only, without the texts around them."""
    check_rules(rules)
    limit = limit_for(rules, time_limit)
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
                                      attached, service, clearance, time_fix, calibration, mass, access_fit, limit, lean)
        if safety_applies(name, info, rules) and not parts[name]["safety"]:
            parts[name]["safety"] = "NOT CHECKED"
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
    # a criterion that gives every component the same score says nothing about which one is harder
    same = [c for c in CRITERIA if len(ok) > 1 and len({p["criteria"][c]["score"] for p in ok.values()}) == 1]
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

    checked = {p["safety"] for p in parts.values()}
    safety = next((x for x in ("FAIL", "NOT CHECKED", "PASS") if x in checked), None)
    guessed = unconfirmed(info)
    if guessed and safety != "FAIL":
        safety = "NOT CHECKED"                            # any of them may be a battery
    product, band, capped = None, "Not analysed", None
    if ok and sum(cw[n] for n in ok) > 0:
        product = round(mean(list(ok), lambda p: p["final_score"]), 1)
        band = next(b["label"] for b in rules["bands"] if product >= b["min"])
        # the parts that are easy to analyse are also the easy ones to reach: an average of a few would flatter
        if len(ok) < rules["confidence"].get("min_coverage", 0.0) * len(parts):
            product, band = None, "Too few components analysed"
    # an average hides it when the part that is repaired most cannot come out at all, or only by breaking something
    stuck = {n: p["damage"] if p["status"] == "scored" else "no way out was found in the CAD file"
             for n, p in parts.items() if p["repair"]["level"] == "often" and (p["damage"] or p["status"] != "scored")}
    pads = sorted({x for n, p in parts.items() if p["repair"]["level"] == "often" and p["status"] == "scored"
                   for _, x in glue_joints(p["steps"], info, contacts["adj"]) if not _is_glue(x, info[x])})
    top = rules["damage"]["product_cap"]
    if product is not None and stuck:
        capped = {"cap": top, "from": product, "parts": stuck,
                  "why": f"limited to {top:g} because a part that is repaired often does not come out undamaged: "
                         + "; ".join(f"{n}: {why}" for n, why in stuck.items())}
        product = min(product, float(top))
        band = next(b["label"] for b in rules["bands"] if product >= b["min"])
    outside = []
    if any(p["time"]["too_heavy"] for p in ok.values()):
        outside.append("the product weighs more than 4 kg even if it were all plastic; the published times are for lighter ones")
    n_screws, n_far = (sum(p["time"][k] for p in ok.values()) for k in ("screws", "screws_outside"))
    if n_screws and n_far / n_screws > rules["confidence"]["max_screws_outside"]:
        outside.append(f"{100 * n_far / n_screws:.0f}% of the screws to loosen are thicker or longer than the published times cover")
    if guessed:
        outside.append(f"{_few(guessed)} {'were' if len(guessed) > 1 else 'was'} named by AI and nobody has confirmed it, so safety is not checked")
    return doubt({
        "time_limit": limit, "feeds": [{**r, "criterion": label(r["criterion"])} for r in FEEDS],
        "meta": {**(meta or {}), "rule_version": rules["version"],
                 "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "product": {"final_score": product, "band": band, "safety": safety,
                    "calculation": _calculation(ok, cw, product, capped), "capped": capped,
            "damage_unknown": f"the parts list does not say whether {_few(pads)} can be peeled off undamaged" if pads else None,
                    "scored": len(ok), "components": len(parts), "same_for_all": same, "same_text": same_text(same, rules),
                    "service_depth": [n for n, p in ok.items() if p["service_depth"]],
                    "not_analysed": [n for n in parts if n not in ok],
                    "gate_triggered_on": [n for n, p in ok.items() if p["gate_triggered"]]},
        "subsystems": sub_report,
        "parts": parts,
    }, outside)


limit_for = time_limit                  # score_assembly has an argument of that name


def same_text(same, rules):
    return (f"{', '.join(label(c) for c in same)}: the same score for all components, so {'it does' if len(same) == 1 else 'they do'} "
            f"not help to tell them apart ({sum(rules['criteria_weights'][c] for c in same) * 100:.0f}% of the score)") if same else None


def seconds(ends):
    return f"{ends[0]:.0f} to {ends[1]:.0f} s"


def _is_glue(name, part):
    """Real glue, not a pad, tape, label or foot that may peel off: fastener_type adhesive is used for all of them."""
    b = part["bom"]
    return bool(re.search(r"\b(glued?|epoxy|cement(ed)?|bonded|potting|resin)\b", f"{name} {b.get('description', '')} {b.get('material', '')}".lower().replace("_", " ")))


def _damage(steps, info, adj):
    """What has to be broken to take the component out, or None."""
    rivets = [s["part"] for s in steps if info[s["part"]]["category"] == "fastener" and info[s["part"]]["bom"].get("fastener_type") == "rivet"]
    glued = [n for _, n in glue_joints(steps, info, adj) if _is_glue(n, info[n])]
    out = [f"{word} must be broken ({_few(ns)})" for word, ns in (("rivets", rivets), ("glue", glued)) if ns]
    return " and ".join(out) or None


def _calculation(ok, cw, product, capped=None):
    """The product score written out, or None when it is too long to read."""
    if product is None or len(ok) > 12:
        return None
    times = lambda n: f"{cw[n]:g} x {ok[n]['final_score']:g}" if cw[n] != 1 else f"{ok[n]['final_score']:g}"
    return f"({' + '.join(times(n) for n in ok)}) / {sum(cw[n] for n in ok):g} = {capped['from'] if capped else product}" + (
        f", capped at {capped['cap']:g}" if capped else "")


def rate_confidence(rep, rules, preflight_warnings, unsure, n_parts, notes, no_fasteners=False, info=()):
    """High / Medium / Low / None with the reasons. Describes this analysis of this file; it does
    not claim that the scoring weights have been validated against real repairs.
    info: remarks that do not make the result less certain."""
    C = rules["confidence"]
    P = rep["product"]
    if not P["scored"]:
        return {"level": "None", "reasons": ["no component could be analysed"]}
    share = P["scored"] / P["components"]
    reasons = []
    if P["not_analysed"]:
        reasons.append(f"{len(P['not_analysed'])} of {P['components']} components could not be "
                       f"analysed and are left out of the score: {_few(P['not_analysed'], 6)}")
    if unsure:
        reasons.append(f"the type of {len(unsure)} of {n_parts} parts is a guess nobody has confirmed")
    reasons += list(preflight_warnings) + list(notes)
    if no_fasteners or share < C["low_below_coverage"] or len(unsure) / max(n_parts, 1) > C["low_above_unsure"]:
        level = "Low"
    elif reasons or share < C["high_min_coverage"]:
        level = "Medium"
    else:
        level = "High"
    return {"level": level, "reasons": [r[:1].upper() + r[1:] for r in [*reasons, *info]]}


# ------------------------------------------------------------------ printing
def _score(x):
    return "n/a" if x is None else f"{x:.1f}"


def second_table(x):
    return (f"{x['name']} table: {x['removal_s']:.0f} s, for comparison, not scored" if x["removal_s"] is not None
            else f"{x['name']} table: no value for {', '.join(x['missing'])}")


def access_text(a):
    if a["measured"] is None:
        return a["note"]
    return ", ".join(f"{v:g} {access.FEATURES[k]}" for k, v in a["measured"].items()) + f". Adds {a['s']:g} s ({a['note']})"


def print_report(rep):
    p = rep["product"]
    print(f"\nPRODUCT SERVICEABILITY SCORE: {_score(p['final_score'])} / 100  ({p['band']}), "
          f"from {p['scored']} of {p['components']} components")
    for x in p["unreliable"]:
        print(f"  Not reliable: {x}")
    if p.get("calculation"):
        print(f"  {p['calculation']}")
    t = rep["time_limit"]
    print(f"  Time limit {t['seconds']:g} s" + (f" for a {t['product_type']}" if t["product_type"] else "") + f" ({t['basis']})")
    if p["same_text"]:
        print(f"  {p['same_text'][:1].upper()}{p['same_text'][1:]}")
    if p["final_score"] is None and p.get("why"):
        print(f"  Why: {p['why']}")
    if p.get("capped"):
        print(f"  Product score {p['capped']['why']}")
    if p.get("damage_unknown"):
        print(f"  Not known: {p['damage_unknown']}")
    if p["gate_triggered_on"]:
        print(f"  Safety gate triggered on: {', '.join(p['gate_triggered_on'])}")
    if p["safety"]:
        print(f"  Safety: {p['safety']}")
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
              f"{seconds(m['range_s'])} to take out"
              + (f", safety {d['safety']}" if d["safety"] else ""))
        print(f"  {d['justification']['summary']}")
        if d["service_depth"]:
            print(f"  Service depth: {d['service_depth']}")
        print(f"  Repaired {d['repair']['level']} ({d['repair']['why']}): counts {d['repair']['weight']:g} x in the product score")
        for c in CRITERIA:
            k = d["criteria"][c]
            print(f"  {label(c):<20}{k['contribution']:>5.1f} of {k['weight'] * 100:<3.0f} {k['why']}"
                  f"  [{k['formula']}]")
        t = d["time"]
        print("  Removal time: " + " + ".join(f"{r['count']} x {r['each_s']:g} ({r['what']})" for r in t["rows"])
              + f" = {t['removal_s']:.1f} s")
        print(f"  Range {seconds(t['range_s'])}: {t['range_note']}")
        if t["second"]:
            print(f"  {second_table(t['second'])}")
        print(f"  Access: {access_text(t['access'])}")
        for x in d["bundles"]:
            print(f"  Bundle: {x}")
        print(f"  Reassembly about {t['reassembly_s']:.0f} s ({t['reassembly_note']})")
        if m["recorded_min"]:
            print(f"  Service records: {m['recorded_min']:g} min, median of {m['n_records']} whole repairs, not scored")
        x = d["standards"]
        print("  EU 2023/1669 view: " + "; ".join(f"{k} {x[k]['points']}/5, {x[k]['why']}" for k in ("depth", "fasteners", "tools")))
        for r in d["recommendations"]:
            print(f"  Improve: {r}")
    if rep.get("flexible"):
        print("\nPARTS THAT ARE NOT RIGID")
        for x in rep["flexible"]:
            print(f"  {x[:1].upper()}{x[1:]}")
    if rep.get("bundles"):
        print("\nHOW BUNDLES ARE COUNTED")
        for x in rep["bundles"]:
            print(f"  {x[:1].upper()}{x[1:]}")
    if rep.get("battery_check"):
        from core.battery import LABEL, lines
        print(f"\nBATTERY REMOVABLE BY THE USER? {LABEL}")
        for x in lines(rep["battery_check"]):
            print(f"  {x}")
    print("\nWHICH MEASUREMENT FEEDS WHICH CRITERION")
    for x in rep["feeds"]:
        print(f"  {x['criterion']}: {x['measures']}. Not here: {x['not_here']}")
    x = rep.get("sensitivity")
    if x:
        print(f"\nSENSITIVITY ({x['cases']} cases): {x['what']}")
        if x["low"] is not None:
            print(f"  Product score {x['low']} to {x['high']}")
            for t in x["top"]:
                print(f"    {t['label']}: {t['product']} ({t['change']:+g})")
        print(f"  Two components change places in {x['order_changed']} of {x['cases']} cases")
    if rep.get("basis"):
        print(f"\n{NOTE}")
        print("\nWHERE THE NUMBERS COME FROM")
        for b in rep["basis"]:
            print(f"  {b['what']}: {b['value']}. {b['basis']}")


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
    info = part_info(parts)
    removal = json.loads(Path(args.removal).read_text(encoding="utf-8"))
    contacts = json.loads(Path(args.contacts).read_text(encoding="utf-8"))
    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))

    clearance = None
    if args.clearance:
        clearance = json.loads(Path(args.clearance).read_text(encoding="utf-8"))
    time_fix = None
    if args.time_corrections:
        time_fix = json.loads(Path(args.time_corrections).read_text(encoding="utf-8"))["corrected_min"]

    meta = {"step_file": Path(args.step).name, "step_sha256": _sha(args.step),
            "bom_file": Path(args.bom).name, "rules_file": Path(args.rules).name,
            "rules_sha256": _sha(args.rules)}
    rep = score_assembly(info, removal["plans"], contacts, rules, removal["fixed"],
                         removal["attached"], meta, _read_service(args.service),
                         clearance, time_fix, mass=weight_range(parts))
    rep["basis"] = basis(rules)
    print_report(rep)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nScore report written to {args.out}")
