"""
How much the result depends on the team's own numbers. Every number in rules.yaml that can change a score is taken half
lower and half higher, one at a time, every safety rule and cap is switched off once, and the scoring runs again each
time. The same analysis always gives the same cases.
"""
import copy

from core.compare import label as criterion
from core.edim import TASKS

CHANGE = 0.5
MANY_PARTS = 300                       # above this, the room around tools and hands is not measured again for every case
# numbers in rules.yaml that change no score: words, warnings, things only shown, and suggestions
NOT_SCORED = ("reassembly_times", "second_times", "repair_time.range", "repair_time.reassembly_factor", "repair_time.min_service_records",
              "repair_time.many_steps", "service_depth", "clearance.finger_radius_mm", "clearance.grip_gap_mm", "clearance.grip_depth_mm",
              "repair_frequency.min_records", "design", "fixes", "confidence.high_min_coverage", "confidence.low_below_coverage",
              "confidence.low_above_unsure", "confidence.max_screws_outside")
ROOM = {"shaft_length_mm", "hand_radius_mm", "hand_length_mm", "tight_gap_mm", "default_shaft_mm", "shaft_diameter_mm"}
WHAT = ("Every number that can change a score 50% lower and higher, one at a time; every safety rule and every cap switched off; "
        "all parts repaired equally often")


def _name(path):
    if path[0] == "criteria_weights":
        return f"weight of {criterion(path[1])}"
    if path[0] == "times":
        return f"time to {TASKS[path[1]]}" if path[1] in ("tool_change", "hidden", "turn", "turn_heavy", "position", "plug", "remove", "rivet",
                                                          "nut", "glue", "tilt") else f"time for a {TASKS[path[1]]}"
    if path[:2] == ("repair_time", "limits_s"):
        return f"time limit for a {path[2]}"
    if path[:2] == ("repair_frequency", "weights"):
        return f"weight of parts repaired {path[2]}"
    return f"{criterion(path[0])}: {' '.join(path[1:]).replace('_', ' ')}"


def plan(rules):
    """[{label, paths, factor or off}] without the unchanged case. paths: the numbers in rules.yaml that it changes."""
    one = []

    def walk(at, path):
        if ".".join(path).startswith(NOT_SCORED):
            return
        if path == ("clearance", "shaft_diameter_mm"):                       # one table of driver sizes
            one.append((_name(path), [(*path, k) for k in at]))
        elif isinstance(at, dict):
            for k, v in at.items():
                walk(v, (*path, str(k)))
        elif isinstance(at, (int, float)) and not isinstance(at, bool):
            one.append((_name(path[:-1] if path[0] == "times" else path), [path]))
    for section, at in rules.items():
        if section not in ("bands", "basis"):
            walk(at, (section,))
    one.append(("all times", [("times", k, "s") for k in rules["times"]]))
    out = [{"label": f"{name} 50% {word}", "paths": paths, "factor": 1 + sign * CHANGE}
           for name, paths in one for sign, word in ((-1, "lower"), (1, "higher"))]
    out += [{"label": f"without safety rule {r['id']}", "paths": [], "off": r["id"]} for r in rules["safety"]["rules"] or []]
    return out + [{"label": "without the cap of a broken safety rule", "paths": [], "off": "gate"},
                  {"label": "without the cap for damage", "paths": [], "off": "damage"},
                  {"label": "all parts repaired equally often", "paths": [], "off": "frequency"}]


def changed(rules, case):
    """A copy of the rules with this case in it."""
    r, off = copy.deepcopy(rules), case.get("off")
    for path in case["paths"]:
        at = r
        for k in path[:-1]:
            at = at[k] if k in at else at[float(k)]
        at[path[-1]] *= case["factor"]
    if case["paths"] and case["paths"][0][0] == "criteria_weights":          # the others fill up to 1 again
        whole = sum(r["criteria_weights"].values())
        r["criteria_weights"] = {k: v / whole for k, v in r["criteria_weights"].items()}
    if off == "gate":
        r["safety"]["gate"]["enabled"] = False
    elif off == "damage":
        r["damage"]["product_cap"] = 100
    elif off == "frequency":
        r["repair_frequency"]["weights"] = dict.fromkeys(r["repair_frequency"]["weights"], 1)
        r["component_weights"] = {}
    elif off:
        r["safety"]["rules"] = [x for x in r["safety"]["rules"] if x["id"] != off]
    return r


def report(rep, rules, run, n_parts=0, used=()):
    """rep: the result. run(rules, what): the score report with other rules; what is None, "tools" or "hands" when that room
    has to be measured again. used: fastener types, drives and sizes in the plans; what is not there is not run again."""
    ok = {n: p["final_score"] for n, p in rep["parts"].items() if p["final_score"] is not None}
    if not ok:
        return None
    tasks = {r["task"] for p in rep["parts"].values() if p["time"] for r in p["time"]["rows"]}
    now, seen, skipped = rep["product"]["final_score"], [], []
    for c in plan(rules):
        first = c["paths"][0] if c["paths"] else ("",)
        room = "hands" if first[0] == "ergonomics" else "tools" if first[0] == "clearance" and first[1] in ROOM else None
        idle = ((first[0] == "times" and len(c["paths"]) == 1 and first[1] not in tasks)
                or (first[0] == "fastener_complexity" and len(first) == 3 and first[2] not in used))
        if room and n_parts > MANY_PARTS:
            skipped.append(c["label"])
        if idle or room and n_parts > MANY_PARTS:
            seen.append((c["label"], now, ok))
            continue
        x = run(changed(rules, c), room)
        seen.append((c["label"], x["product"]["final_score"], {n: x["parts"][n]["final_score"] for n in ok}))
    pairs = [(a, b) for a in ok for b in ok if ok[a] < ok[b]]
    scores = [s for _, s, _ in seen if s is not None]
    top = sorted(({"label": k, "product": s, "change": round(s - now, 1)} for k, s, _ in seen if s is not None), key=lambda t: (-abs(t["change"]), t["label"])
                 ) if now is not None else []
    return {"low": min([now, *scores]) if now is not None else None, "high": max([now, *scores]) if now is not None else None,
            "cases": len(seen), "order_changed": sum(any(p[a] > p[b] for a, b in pairs) for _, _, p in seen),
            "largest": top[0]["label"] if top else None, "top": [t for t in top[:5] if t["change"]],
            "what": WHAT + (f". Not changed, because this file has more than {MANY_PARTS} parts: the room needed for tools and hands" if skipped else ""),
            "table": {k: s for k, s, _ in seen},
            "parts": {n: [min(ok[n], *(p[n] for *_, p in seen)), max(ok[n], *(p[n] for *_, p in seen))] for n in ok}}


def winner(a, b):
    """How the difference between two versions holds up, or None when one has no score or was made before the table existed.
    a, b: score reports or summaries."""
    x, y = ((r.get("sensitivity") or {}).get("table") for r in (a, b))
    sa, sb = a["product"]["final_score"], b["product"]["final_score"]
    if not x or not y or sa is None or sb is None:
        return None
    base = round(sb - sa, 1)
    diff = {k: round(y[k] - v, 1) for k, v in x.items() if v is not None and y.get(k) is not None}
    if not diff:
        return None
    far = max(diff, key=lambda k: abs(diff[k] - base))
    return {"cases": len(diff), "b_better": sum(d > 0 for d in diff.values()), "a_better": sum(d < 0 for d in diff.values()),
            "equal": sum(d == 0 for d in diff.values()), "difference": base, "largest": far, "with_it": diff[far],
            "reversed": [k for k, d in diff.items() if d * base <= 0]}


def winner_text(w):
    lead = lambda d: "both score the same" if not d else f"{'B' if d > 0 else 'A'} leads by {abs(d):g}"
    text = (f"As rated, {lead(w['difference'])}. With each assumption changed in turn, B scores higher in {w['b_better']} of {w['cases']} cases, "
            f"A in {w['a_better']}, equal in {w['equal']}. The assumption that changes the difference most: {w['largest']} (then {lead(w['with_it'])}).")
    if w["reversed"] and w["difference"]:
        more = len(w["reversed"]) - 3
        text += f" The lead is lost with: {'; '.join(w['reversed'][:3])}{f' and {more} more' if more > 0 else ''}."
    return text
