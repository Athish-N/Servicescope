"""
ServiceScope pipeline - from a STEP file to a serviceability report.

prepare()  loads the file and works out what every part is.
analyse()  finds removal sequences, checks clearance, scores, and writes the reports.
The web page lets the user correct the part list between the two; run_pipeline() runs both.

One file:
  python -m core.pipeline analyze yourfile.step --out runs/yourfile
      [--bom my_bom.csv] [--fixed BASE] [--ai | --ai-response reply.json] [--service records.csv]
Two revisions (also builds the comparison dashboard):
  python -m core.pipeline compare revA.step revB.step --out runs/AB
"""
import argparse
import contextlib
import io
import json
import pickle
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core import access, ai_classify, battery as battery_check, cancel, memory, soft, unfamiliar
from core.clearance import evaluate_clearance, part_data, print_report as print_clearance
from core.classify import facts_of, features, name_rule, nearest_metric, settle_on_boards, settle_plugs
from core.contacts import build_contact_graph, contact_pairs, graph_to_dict
from core.design import LEVELS, has_word
from core.loader import clean_row, load_assembly, names_battery
from core.preflight import preflight, print_result
from core.recognise import recognise
from core.removal import build_blocking_matrix, connected, find_attached, find_locking, find_loose, find_plugged, pick_base, plan_all, soldered_to, stays_with
from core.edim import part_info, remarks, weight_range
from core.compare import label
from core.scoring import (subsystem_of, _read_service, _score, _sha, basis, check_rules, print_report as print_score, rate_confidence,
                          doubt, limit_for, score_assembly)
from core.sensitivity import report as sensitivity
from core.study import code_sha, model_hashes
from core.timemodel import apply_model, usable, usable_factor
from core.units import join_listed, join_units
from core.viewer import build_data, build_html


class PipelineError(Exception):
    def __init__(self, stage, message):
        super().__init__(f"[{stage}] {message}")
        self.stage, self.message = stage, message


def _noop(stage, pct, msg):
    pass


ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "rules" / "rules.yaml"
LIMITS = ROOT / "rules" / "limits.yaml"
TIME_MODEL = ROOT / "models" / "time_model.pkl"      # exists only after core.timemodel train
TIME_FACTOR = ROOT / "models" / "time_factor.json"    # exists only after core.timemodel calibrate


def trial_fits():
    """What was learned from stopwatch trials: (factor for all times, why not), (seconds of limited access, why not)."""
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    return _proven(TIME_FACTOR, read, usable_factor), _proven(access.FILE, read, access.usable)


def bundle_notes(units, carried):
    """How bought-in units and glued-on parts are counted. units: {name: pieces}, carried: {host: number of parts on it}."""
    out = []
    if units:
        out.append(f"counted as one part each and never opened: {_some([f'{n} ({k} pieces)' for n, k in units.items()])}")
    if carried:
        out.append(f"{sum(carried.values())} glued, soldered or pressed parts leave with the part they sit on and are not counted on their own")
    return out


def _proven(path, read, check):
    """(content, None) when the file is there and passed its data checks, else (None, reason or None)."""
    if not path.is_file():
        return None, None
    try:
        data = read(path)
        why = check(data)
    except Exception:                                  # a damaged file must not stop the analysis
        return None, "its file cannot be read"
    return (None, why) if why else (data, None)


@dataclass
class Prepared:
    """A loaded assembly and what we believe each part is."""
    step_path: Path
    parts: list
    rows: list                 # one BOM row per part, in part order
    groups: dict               # {group id: [part names]} of identical parts
    housing: str               # suggested fixed base
    note: str
    source: str                # "bom", "rules" or "rules + AI"
    bom_file: str
    notes: list = field(default_factory=list)      # assumptions to report
    ai_error: str = None
    timing: dict = field(default_factory=dict)
    pairs: list = None         # touching parts, by index
    unreadable: list = field(default_factory=list)       # parts in the file without readable geometry
    missed: bool = False       # one of them is in the BOM or has a clear name, so it is a real part
    turned_deg: float = 0.0    # how far the model was turned to line it up with the axes


def _tick(timing, name, t0):
    timing[name] = round(time.time() - t0, 1)
    return time.time()


def prepare(step_path, out_dir, bom_path=None, use_ai=False, ai_response=None, progress=None, tol=0.1,
            learned=None, hide_names=None):
    """hide_names: True = identify without reading any name (core/identify.py). learned: file with the user's earlier answers (core/memory.py), or None to ignore them."""
    progress = progress or _noop
    step_path, out = Path(step_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timing, t0 = {}, time.time()

    progress("load", 5, "Reading the CAD file")
    try:
        parts, report = load_assembly(str(step_path), bom_path, tol=tol)
    except Exception as e:
        raise PipelineError("load", str(e))
    unreadable = report["unreadable"] + [p.name for p in parts if not len(p.mesh.faces)]
    parts = [p for p in parts if len(p.mesh.faces)]
    if not parts:
        raise PipelineError("load", "no parts found in the file")
    listed = set()
    if bom_path:
        parts, extra = join_listed(parts, bom_path)
        listed = {n for n in unreadable if n in extra}
        extra = [n for n in extra if n not in listed]
        if extra:
            report["bom_notes"].append(f"{len(extra)} rows of your BOM match no part in the CAD file: {_some(extra)}")
    if bom_path and not any(p.bom for p in parts):
        raise PipelineError("load", "none of the names in the BOM match a part in the CAD file. The "
                            f"'instance' column needs names like: {', '.join(p.name for p in parts[:4])}")
    t0 = _tick(timing, "load", t0)

    progress("classify", 15, "Identifying the parts")
    hide_names = _names_useless(parts) if hide_names is None else hide_names
    if not bom_path and not hide_names:
        parts, units = join_units(parts)
        if units:
            report["bom_notes"].append(f"{len(units)} bought-in units are treated as one part each: {_some(list(units))}")
    infos = [{"name": p.name, "verts": p.mesh.vertices, "volume": p.volume,
              "bounds": p.bounds.tolist()} for p in parts]
    feats, housing = ai_classify.analyze_parts(infos)
    groups, group_of = ai_classify.group_parts(infos, feats)
    pairs = contact_pairs(parts, tol)
    touch = {p.name: [] for p in parts}
    for a, b in pairs:
        touch[parts[a].name].append(parts[b].name)
        touch[parts[b].name].append(parts[a].name)
    known = {p.name: p.category for p in parts if p.bom and p.category != "unknown"}
    seen = recognise(facts_of(parts), touch, housing, known)
    guess = lambda ai: ai_classify.merge_rows(infos, feats, housing, groups, group_of, ai, hide_names, seen)
    guessed, source, ai_error = guess({}), "rules", None
    if ai_response or (use_ai and any(r["review"] for r in guessed)):
        try:
            if ai_response:
                raw = Path(ai_response).read_text(encoding="utf-8")
            else:
                progress("classify", 20, "Asking the AI about unclear parts")
                ai_classify.describe_groups(infos, feats, housing, groups, group_of,
                                            touch)
                raw = ai_classify.call_claude(*ai_classify.build_prompt(groups, len(infos), True, not hide_names))
                (out / "ai_reply.json").write_text(raw, encoding="utf-8")
            guessed, source = guess(ai_classify.parse_response(raw)), "rules + AI"
        except (ai_classify.AIError, ValueError) as e:
            ai_error = str(e)

    rows = []
    for p, g in zip(parts, guessed):
        if p.hint:
            g.update(category=p.hint["category"], material=p.hint["material"], ai_label=p.hint["label"],
                     reason=p.hint["reason"], fastener_type="", fastener_size="", drive="", confidence="high",
                     source="assembly", review="")
        if p.bom and p.category != "unknown":
            # a parts list saved by this tool also says what was only a guess: that stays a guess
            suggested = p.bom.get("source") == "ai"
            doubt = (p.bom.get("review") or "").lower() == "yes" or suggested
            row = {**{k: "" for k in ai_classify.OUT_COLUMNS}, **p.bom, "instance": p.name,
                   "bom_line": p.bom.get("bom_line", ""), "confidence": "low" if doubt else "high",
                   "reason": p.bom.get("reason") or "from your BOM", "source": "ai" if suggested else "bom", "review": "yes" if doubt else ""}
            _complete_screw(p, row)
            rows.append(row)
        else:
            if bom_path:
                g = {**g, "review": "yes", "reason": ("your BOM gives no usable category; " if p.bom else
                                                      "missing from your BOM; ") + g["reason"]}
            if g["source"] == "ai":
                g["review"] = "yes"                    # a suggestion until a person confirms it
            rows.append(g)
    if learned:
        n = memory.apply(rows, memory.recall(parts, learned), step_path.name)
        if n:
            report["bom_notes"].append(f"{n} parts were recognised from your earlier corrections")
    settle_on_boards(rows, touch)
    settle_plugs(rows, touch)
    for p, r in zip(parts, rows):
        p.bom = r
    bom_file = f"{step_path.stem}_bom.csv"
    housing = pick_base(parts, touch)
    ai_classify.write_rows(rows, out / bom_file)
    _tick(timing, "classify", t0)
    return Prepared(step_path, parts, rows, {g: v["members"] for g, v in groups.items()}, housing,
                    report["note"], "bom" if bom_path else source, bom_file,
                    list(report["bom_notes"]), ai_error, timing, pairs, unreadable,
                    any(n in listed or name_rule(n) for n in unreadable), report["turned_deg"])


def _complete_screw(part, row):
    """A screw without a drive or size in the part list: the size is measured, the drive assumed and said."""
    if row["category"] != "fastener" or row.get("fastener_type") != "screw":
        return
    if not row.get("fastener_size"):
        row["fastener_size"] = nearest_metric(features(part.mesh.vertices, part.volume)["shank_d"])
    if not row.get("drive"):                           # "none" is an answer: a thumb screw needs no tool
        row.update(drive="Phillips", reason=f"{row.get('reason') or ''}; drive ASSUMED Phillips".lstrip("; "))


def apply_edits(prep, edits, out_dir, learned=None):
    """edits: {part name: {category, fastener_type, material, ...}} confirmed by the user.
    learned: file in which to remember these answers for later uploads."""
    allowed = ("category", "fastener_type", "fastener_size", "drive", "material")
    for p, r in zip(prep.parts, prep.rows):
        e = edits.get(p.name)
        if e is None:
            continue
        new = {k: str(e[k]).strip()[:60] for k in allowed if k in e}
        changed = any(new[k] != (r.get(k) or "") for k in new)
        if new.get("fastener_type", r.get("fastener_type")) != r.get("fastener_type"):
            r.update(drive="", fastener_size="")       # these belonged to the old type
        r.update(new)
        clean, note = clean_row(r)
        r.update(clean)
        prep.notes = [n for n in prep.notes if not n.startswith(f"{p.name}: battery type")]
        if note:
            prep.notes.append(note)
        if r["category"] == "fastener" and not r["fastener_type"]:
            r["fastener_type"] = "screw"
        if r["category"] == "unknown":                 # "Not sure" is an answer too
            r.update(review="yes", confidence="low", source="user", reason="you were not sure what this is")
            continue
        r.update(review="", confidence="high")
        if changed:
            r.update(source="user", reason="set by the user")
        elif r.get("source") == "ai":
            r.update(source="user", reason="suggested by AI, confirmed by the user")
        _complete_screw(p, r)
    if learned:
        memory.learn([(p, r) for p, r in zip(prep.parts, prep.rows) if p.name in edits], prep.step_path.name, learned)
    ai_classify.write_rows(prep.rows, Path(out_dir) / prep.bom_file)


def apply_settings(prep, settings, out_dir):
    """settings: {part: {repair, position, keep_near}} chosen by the user ("" = the tool decides)."""
    names = {p.name for p in prep.parts}
    for r in prep.rows:
        new = settings.get(r["instance"])
        if new:
            r["repair"] = new.get("repair") if new.get("repair") in LEVELS else ""
            r["position"] = new.get("position") if new.get("position") in ("locked", "free") else ""
            r["keep_near"] = "; ".join(n for n in new.get("keep_near") or [] if n in names and n != r["instance"])
    ai_classify.write_rows(prep.rows, Path(out_dir) / prep.bom_file)


def base_problem(prep, fixed, change=None):
    """Why this part cannot be the base, or None. A battery must be scored: the safety rules depend on it.
    change: corrections to this part that are not applied yet."""
    row = {**next((r for r in prep.rows if r["instance"] == fixed), {"category": ""}), **(change or {})}
    if row["category"] == "component" and row.get("material") == "Li-ion":
        return f"{fixed} is a lithium battery. It cannot be the base that stays in place, because then it gets no safety check"
    return None


def analyse(prep, out_dir, fixed=None, service_path=None, rules_path=RULES, limits_path=LIMITS,
            progress=None, tol=0.1, time_limit=None):
    """Returns a summary dict (also written to <out_dir>/summary.json)."""
    progress = progress or _noop
    out, parts = Path(out_dir), prep.parts
    base, step_path = prep.step_path.stem, prep.step_path
    rules = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8"))
    limits = yaml.safe_load(Path(limits_path).read_text(encoding="utf-8"))
    try:
        check_rules(rules)
        limit_for(rules, time_limit)
    except (ValueError, KeyError) as e:
        raise PipelineError("scoring", str(e))
    timing, t0 = dict(prep.timing), time.time()
    unsure = [r["instance"] for r in prep.rows if r.get("review")]
    summary = {"input": step_path.name, "files": {"bom": prep.bom_file}, "timing_s": timing,
               "classification": {"source": prep.source, "review": unsure, "ai_error": prep.ai_error}}

    pre = preflight([{"name": p.name, "bounds": p.bounds.tolist(), "triangles": int(len(p.mesh.faces)),
                      "category": (p.category if p.category != "unknown" else None)} for p in parts],
                    prep.note, limits, step_path.suffix)
    summary["preflight"] = pre
    if pre["verdict"] == "REJECT":
        summary["status"] = "rejected"
        _save(out, summary)
        return summary

    progress("contacts", 30, "Finding which parts touch")
    G = build_contact_graph(parts, tol=tol, pairs=prep.pairs)
    contacts_json = graph_to_dict(G, tol)
    t0 = _tick(timing, "contacts", t0)

    progress("removal", 40, "Working out how each part comes out")
    fixed_set = {fixed or prep.housing}
    if not fixed_set <= {p.name for p in parts}:
        raise PipelineError("removal", f"fixed part {sorted(fixed_set)} was not found in the file")
    if fixed and base_problem(prep, fixed):
        raise PipelineError("removal", base_problem(prep, fixed))
    attached = find_attached(parts, G)
    base_set = stays_with(attached, fixed_set, parts)          # with everything pressed into it
    attached = {a: h for a, h in attached.items() if h not in fixed_set}
    fits, carried, tilted = [], {}, {}
    matrix = build_blocking_matrix(parts, base_set, set(attached), verbose=False, tol=tol, notes=fits,
                                   carried=carried, tilted=tilted, riders=soldered_to(attached, parts))
    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    components = [p.name for p in parts if p.category == "component" and p.name not in base_set]
    plugged = find_plugged(parts, G)
    plans = plan_all(components, parts, matrix, base_set, attached, find_locking(parts, G), centers, carried, plugged)
    loose = find_loose(parts, G, plans, attached, plugged)
    removal_json = {"fixed": sorted(fixed_set), "attached": attached, "matrix": matrix, "plans": plans,
                    "tight_fits": fits, "tilted": tilted}
    t0 = _tick(timing, "removal", t0)

    progress("clearance", 70, "Checking screwdriver and hand room")
    clearance = evaluate_clearance(part_data(parts), removal_json, rules)
    t0 = _tick(timing, "clearance", t0)

    progress("scoring", 80, "Scoring")
    info, mass = part_info(parts), weight_range(parts)
    meta = {"step_file": step_path.name, "step_sha256": _sha(step_path), "bom_file": prep.bom_file,
            "code_sha256": code_sha(), "rules_file": Path(rules_path).name, "rules_sha256": _sha(rules_path), "models_sha256": model_hashes()}
    service = _read_service(service_path)
    (factor, no_factor), (fit, no_fit) = trial_fits()
    score = lambda time_fix=None, rules=rules, room=clearance, limit=time_limit, lean=False: score_assembly(
        info, plans, contacts_json, rules, sorted(fixed_set), attached, meta, service, room, time_fix, factor, mass, fit, limit, lean)
    rep = score()
    assumed = list(prep.notes)                         # a copy: the file can be analysed again after edits
    battery = [r["instance"] for r in prep.rows if r["category"] == "component" and r.get("material") == "Li-ion"
               and (r.get("reason") or "").startswith("name contains")
               and not re.search(r"li[\s_-]?ion|lipo|lithium|18650", r["instance"], re.I)]
    if battery:
        assumed.append(f"{_some(battery)}: battery type not given, assumed lithium so the safety rules apply")
    info_notes = []
    if prep.turned_deg:
        info_notes.append(f"the model is turned by {prep.turned_deg:g} degrees in the file; it was lined up with the axes, "
                          "and all directions refer to the lined-up model")
    asleep = [r["instance"] for r in prep.rows if r["category"] not in ("component", "unknown") and names_battery(r["instance"])
              and r.get("source") in ("bom", "user")]
    if asleep:
        assumed.append(f"{_some(asleep)}: named like a battery but not listed as a component, so no safety rule was checked")
    seat = next(iter(fixed_set))
    if fixed and any(p.name == seat and p.category == "component" for p in parts):
        assumed.append(f"{seat} was chosen as the base that stays in place, so it has no score of its own")
    if not rules["safety"]["gate"]["enabled"]:
        assumed.append("the safety gate is switched off in rules.yaml: a broken safety rule does not cap the score")
    shells = unfamiliar.closed_in(matrix, plans, {p.name for p in parts if p.category == "structure"} - fixed_set)
    for n, shell in shells.items():
        rep["parts"][n]["reason"] = (f"{n} is closed in on all sides by {shell}, which is drawn as one closed solid. In reality it has to open "
                                     "somewhere: draw its halves as separate parts.")
    held = {t: s["held_in"] for t, pl in plans.items() for s in pl["steps"] if s.get("held_in")}
    if held:
        assumed.append(f"{_some([f'{t} in {h}' for t, h in held.items()])}: gripped on all sides, taken as a snap-in holder; the force is not known")
    if shells:
        who = list(dict.fromkeys(shells.values()))
        assumed.append(f"{len(shells)} components sit in {'housings' if len(who) > 1 else 'a housing'} drawn as one closed solid: {_some(who)}. "
                       "Draw the halves as separate parts")
    rep["product"]["why"] = unfamiliar.why_no_score(rep["parts"], shells, prep.unreadable)
    empty = unfamiliar.empty_holes(parts, G)
    if empty:
        pairs = sorted(empty, key=lambda k: (-len(empty[k]), k))
        assumed.append(f"{len(set().union(*empty.values()))} screw holes that line up are empty, for example between {pairs[0][0]} and {pairs[0][1]} "
                       f"({len(empty[pairs[0]])}). Screws are probably missing in the file, so the score is too high")
    flexible = soft.kinds(parts)
    doubts, remarks_ = soft.notes(flexible, plans)
    assumed += doubts
    info_notes += remarks_
    warned = [c for c in pre["checks"] if c["level"] == "warn"]
    # ports and switches are usually pushed in or soldered: worth saying, but no reason for doubt
    pushed = [n for n in loose if has_word(n, rules["design"]["locked"])]
    loose = [n for n in loose if n not in pushed]
    if loose and not any(c["id"] == "fasteners" for c in warned):        # else that is said already
        assumed.append(f"nothing in the CAD file holds {_some(loose)}: no screw, clip or glue. If the real product has them, "
                       "it is harder to service than this score says")
    if pushed:
        info_notes.append(f"{_some(pushed)}: no screw, clip or glue in the CAD file, taken as pushed in")
    powered = [n for n in components if n not in connected(parts, G, attached, plugged)]
    cells = [n for n in powered if any(p.name == n and p.bom.get("material") == "Li-ion" for p in parts)]
    if cells:
        assumed.append(f"the CAD file does not show how {_some(cells)} is connected: unplugging is missing in the plan, the time, "
                       "the handling and the safety check")
    others = [n for n in powered if n not in cells and subsystem_of(n, rules) not in ("other", "wiring")]
    if others:
        info_notes.append(f"no cable or plug is drawn at {_some(others)}; if the real parts have one, unplugging is missing in their "
                          "plan, time and handling")
    if rep["product"]["same_text"]:
        info_notes.append(rep["product"]["same_text"])
    wires = sorted({w for p in rep["parts"].values() for w in p["metrics"].get("cables_in_way", [])})
    if wires:
        assumed.append(f"{'; '.join(wires[:2])}{f' (and {len(wires) - 2} more)' if len(wires) > 2 else ''}. "
                       "Cables are taken to bend out of the way")
    if clearance["unchecked"]:
        assumed.append(f"tool room could not be checked for {_some(clearance['unchecked'])}")
    bundle, no_model = _proven(TIME_MODEL, lambda p: pickle.loads(p.read_bytes()), usable)
    learned_fix = apply_model(rep, bundle) if bundle else None
    if bundle:
        rep = score(learned_fix)
        info_notes.append(f"removal times are corrected with {bundle['report']['items_train']} timed repairs")
    elif fit:
        info_notes.append(f"removal times include limited access, fitted on {fit['items_train']} timed parts of {fit['products']} products")
    elif factor:
        info_notes.append(f"removal times are calibrated: x {factor['factor']:g}, from {factor['items_train']} timed parts")
    info_notes += [f"the {what} was not used: {why}" for what, why in (("learned time correction", no_model), ("access term", no_fit),
                                                                       ("time calibration", no_factor)) if why]
    info_notes += ["times: " + w for w in remarks([p["time"]["outside"] for p in rep["parts"].values() if p["time"]])]
    if service_path and not service:
        assumed.append("the service records were not used: the file needs the columns part and minutes")
    if service:
        used_rec = [n for n, p in rep["parts"].items() if p["metrics"].get("recorded_min")]
        assumed.append(f"the time shown for {_some(used_rec)} comes from service records of whole repairs; it is not scored" if used_rec else
                       "the service records were not used: no component has enough records under its CAD name")
    used = {s["part"] for pl in plans.values() for s in pl["steps"]}
    guessed_drive = sum("ASSUMED" in (p.bom.get("reason") or "") for p in parts if p.name in used)
    if guessed_drive:
        assumed.append(f"the CAD file does not say which screwdriver {guessed_drive} screws need; "
                          "Phillips is assumed")
    counts = [len(pl["steps"]) for pl in plans.values() if pl["ok"]]
    limit = rules["repair_time"]["many_steps"]
    long_way = sum(n > limit for n in counts) > 0.25 * max(len(counts), 1)
    if long_way:
        assumed.append(f"{sum(n > limit for n in counts)} components need more than {limit} steps; "
                       "a technician may know a shorter way")
    snapped = sorted({s["part"] for pl in plans.values() for s in pl["steps"] if s.get("snap")})
    if snapped:
        assumed.append(f"{_some(snapped)} can only come off by unclipping: a lip up to 1 mm wide holds it, "
                       "which is taken to be a snap fit")
    benched = [c for c, pl in plans.items() if any(s.get("module") for s in pl["steps"])]
    if benched:
        assumed.append(f"{len(benched)} components sit in modules that are lifted out whole and opened on the bench")
    tipped = sorted({s["part"] for pl in plans.values() for s in pl["steps"] if s.get("tilt")})
    if tipped:
        assumed.append(f"{_some(tipped)} cannot come out in a straight line; a way out was found by shifting and tilting")
    fit_notes = [n for n in fits if any(n.startswith(u + " and ") for u in used)]
    if len(fit_notes) > 3:                             # the full list is in the removal file
        fit_notes = [f"{len(fit_notes)} pairs of parts overlap by up to 0.5 mm in the CAD file; treated as tight fits"]
    # speed warnings do not matter here
    bare = any(c["id"] == "fasteners" for c in warned)
    gone_ = [*(["screw holes that line up are empty: screws are probably missing in the file"] if empty else []),
             *(["nothing in the file holds the parts together: screws are probably missing"] if bare else []),
             *([f"nothing in the file holds {len(loose)} of {len(plans)} components: screws are probably missing"]
               if not bare and len(loose) >= max(2, 0.3 * len(plans)) else [])]
    doubt(rep, gone_)
    rep["confidence"] = rate_confidence(rep, rules, [c["message"] for c in warned if c["id"] not in ("part_count", "detail")],
                                        unsure, len(parts), assumed + fit_notes,
                                        long_way or bool(prep.unreadable) or bool(rep["product"]["unreliable"]), info_notes)
    if prep.unreadable:
        text = (f"{len(prep.unreadable)} parts in the file have no readable geometry and are missing here: "
                f"{_some(list(dict.fromkeys(prep.unreadable)), 6)}. Export the file again, with these parts visible")
        rep["confidence"]["reasons"].insert(0, text)
        # parts that are not there block nothing: a score without a named part would be too good
        if prep.missed:
            rep["product"].update(final_score=None, band="Parts missing", calculation=None,
                                  withheld="Parts of the product could not be read, so a score would be too high.")
    adj = {}
    for e in contacts_json["edges"]:
        adj.setdefault(e["a"], []).append(e["b"])
        adj.setdefault(e["b"], []).append(e["a"])
    rep["battery_check"] = battery_check.report(battery_check.check(info, plans, adj, {p.name: weight_range([p]) for p in parts if p.name in plans},
                                                                    rep["product"]["unreliable"]))
    on = {}
    for h in attached.values():
        on[h] = on.get(h, 0) + 1
    rep["flexible"] = soft.by_kind(flexible)
    rep["bundles"] = bundle_notes({p.name: len(p.members) for p in parts if p.members}, on)
    progress("sensitivity", 85, "Trying other assumptions")

    def again(other, what):
        cancel.check()
        room = {**clearance, **{k: v for k, v in evaluate_clearance(part_data(parts), removal_json, other, only=what).items()
                                if k in (("opening",) if what == "hands" else ("fasteners", "by_component"))}} if what else clearance
        now = limit_for(rules, time_limit)
        kind = now["product_type"] or rules["repair_time"]["product_type"]           # a limit entered by the user is varied like the one in the rules
        return score(learned_fix, other, room, now["seconds"] * other["repair_time"]["limits_s"][kind] / rules["repair_time"]["limits_s"][kind], True)
    boms = [p.bom for p in parts if p.category == "fastener" and p.name in used]
    rep["sensitivity"] = sensitivity(rep, rules, again, len(parts), {x for b in boms for x in (
        b.get("fastener_type") or "screw", b.get("drive") or "none", b.get("fastener_size") or "")})
    rep["basis"] = basis(rules)
    rep["preflight"], rep["classification"] = pre, summary["classification"]
    t0 = _tick(timing, "scoring", t0)

    progress("viewer", 90, "Building the 3D view")
    plist = [{"name": p.name, "category": p.category, "bom": p.bom, "mesh": p.mesh, "geom": p.geom,
              "matrix": p.matrix} for p in parts]
    html = build_html(build_data(plist, removal_json, rep, clearance))
    (out / f"{base}_viewer.html").write_text(html, encoding="utf-8")
    for name, obj in ((f"{base}_score.json", rep), (f"{base}_removal.json", removal_json),
                      (f"{base}_contacts.json", contacts_json), (f"{base}_clearance.json", clearance)):
        (out / name).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_result(pre)
        print_score(rep)
        print_clearance(clearance)
    (out / f"{base}_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    _tick(timing, "outputs", t0)

    summary.update(
        status="done", parts=len(parts), fixed=sorted(fixed_set), product=rep["product"],
        time_limit=rep["time_limit"], feeds=rep["feeds"], confidence=rep["confidence"], sensitivity=rep["sensitivity"], battery_check=rep["battery_check"], basis=rep["basis"], bundles=rep["bundles"], flexible=rep["flexible"],
        components=[{"name": n, "status": p["status"], "reason": p["reason"], "score": p["final_score"],
                     "band": p["band"], "steps": p["metrics"].get("n_steps"),
                     "minutes": p["metrics"].get("recorded_min") or p["metrics"].get("corrected_repair_min") or p["metrics"].get("estimated_repair_min"),
                     "seconds": p["metrics"].get("scored_s"), "recorded_min": p["metrics"].get("recorded_min"),
                     "time": p["time"], "range_s": p["metrics"].get("range_s"), "service_depth": p["service_depth"], "bundles": p["bundles"], "damage": p["damage"], "safety": p["safety"], "standards": p["standards"], "gate": p["gate_triggered"], "repair": p["repair"],
                     "justification": p["justification"], "recommendations": p["recommendations"][:3],
                     "sequence": [{"part": s["part"], "direction": s["direction"],
                                   **{k: s[k] for k in ("unplug", "snap", "tilt") if s.get(k)},
                                   **({"module": len(s["module"])} if s.get("module") else {})} for s in p["steps"]]}
                    for n, p in rep["parts"].items()],
        clearance=clearance["summary"])
    summary["files"].update(viewer=f"{base}_viewer.html", score=f"{base}_score.json",
                            report=f"{base}_report.txt", clearance=f"{base}_clearance.json")
    progress("done", 100, "Done")
    _save(out, summary)
    return summary


def run_pipeline(step_path, out_dir, bom_path=None, fixed=None, ai_response=None, use_ai=False,
                 service_path=None, progress=None, tol=0.1, learned=None, time_limit=None):
    """Both stages without a review in between (used by the command line)."""
    limits = yaml.safe_load(LIMITS.read_text(encoding="utf-8"))
    ext = Path(step_path).suffix
    if ext.lower() not in limits["file"]["allowed_extensions"]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary = {"input": Path(step_path).name, "files": {}, "status": "rejected",
                   "preflight": preflight([], "", limits, ext)}
        _save(out, summary)
        return summary
    prep = prepare(step_path, out_dir, bom_path, use_ai, ai_response, progress, tol, learned)
    return analyse(prep, out_dir, fixed, service_path, progress=progress, tol=tol, time_limit=time_limit)


def _some(names, n=4):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def _names_useless(parts):
    """True when most part names are generic (Body1 ...), so names must not drive the guess."""
    from core.preflight import is_generic
    return sum(is_generic(p.name) for p in parts) / len(parts) > 0.6


def _save(out, summary):
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")


def print_summary(s):
    if s["status"] == "rejected":
        print_result(s["preflight"])
        return
    p = s["product"]
    print(f"\nPRODUCT SERVICEABILITY: {_score(p['final_score'])} / 100 ({p['band']}), "
          f"{p['scored']} of {p['components']} components scored, confidence {s['confidence']['level']}")
    for r in s["confidence"]["reasons"]:
        print(f"  - {r}")
    for c in s["components"]:
        if c.get("service_depth"):
            print(f"  {c['name']:<14} service depth: {c['service_depth']}")
        if c["status"] != "scored":
            print(f"  {c['name']:<14} not analysed: {c['reason']}")
        else:
            print(f"  {c['name']:<14} {c['score']:>5} {c['band']:<9} {c['steps']} steps {c['minutes']} min"
                  f"{'  SAFETY RULE BROKEN' if c['gate'] else ''}")
    if s["classification"].get("ai_error"):
        print(f"\nAI step skipped: {s['classification']['ai_error']}")
    print("\nFiles:", ", ".join(s["files"].values()))
    print("Time per stage (s):", s["timing_s"])


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")           # part names can hold characters the console lacks
    ap = argparse.ArgumentParser(description="STEP file -> serviceability report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("step")
    a.add_argument("--out", required=True)
    a.add_argument("--bom", default=None)
    a.add_argument("--fixed", default=None)
    a.add_argument("--ai", action="store_true", help="ask Claude about unclear parts")
    a.add_argument("--ai-response", default=None)
    a.add_argument("--service", default=None)
    a.add_argument("--time-limit", default=None, help="seconds of fastener work at which the score is 0, or a product type of rules.yaml")
    a.add_argument("--no-memory", action="store_true", help="ignore the answers given for earlier files (for core.repro)")
    c = sub.add_parser("compare")
    c.add_argument("step_a")
    c.add_argument("step_b")
    c.add_argument("--out", required=True)
    c.add_argument("--bom-a", default=None)
    c.add_argument("--bom-b", default=None)
    c.add_argument("--fixed", default=None)
    c.add_argument("--time-limit", default=None)
    args = ap.parse_args()

    def show(stage, pct, msg):
        print(f"[{pct:>3}%] {msg}")

    if args.cmd == "analyze":
        s = run_pipeline(args.step, args.out, args.bom, args.fixed, args.ai_response, args.ai,
                         service_path=args.service, progress=show, learned=None if args.no_memory else memory.STORE, time_limit=args.time_limit)
        print_summary(s)
    else:
        out = Path(args.out)
        ra = run_pipeline(args.step_a, out / "A", args.bom_a, args.fixed, progress=show, learned=memory.STORE, time_limit=args.time_limit)
        rb = run_pipeline(args.step_b, out / "B", args.bom_b, args.fixed, progress=show, learned=memory.STORE, time_limit=args.time_limit)
        for tag, r in (("A", ra), ("B", rb)):
            print(f"\n===== Revision {tag} =====")
            print_summary(r)
        if ra["status"] == "done" and rb["status"] == "done":
            from core.dashboard import build_dashboard
            sa = json.loads((out / "A" / ra["files"]["score"]).read_text(encoding="utf-8"))
            sb = json.loads((out / "B" / rb["files"]["score"]).read_text(encoding="utf-8"))
            html = build_dashboard(sa, sb, f"A/{ra['files']['viewer']}", f"B/{rb['files']['viewer']}")
            (out / "dashboard.html").write_text(html, encoding="utf-8")
            print(f"\nComparison dashboard: {out / 'dashboard.html'}")
