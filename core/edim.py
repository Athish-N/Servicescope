"""
Repair times in the way of eDiM (ease of Disassembly Metric): the time to take a part out is the sum of
small standard tasks. Every task time is in rules/rules.yaml under "times", in seconds, with its source.

The published values are for small products on a workbench: up to 4 kg, screws up to 6 mm thick and up to five
times as long as thick, tools within reach, a technician who knows the order. Outside that there is a warning.
"""
import numpy as np

from core.removal import screw_axis

VERSION = "edim-1"           # a calibration or a learned correction belongs to one version of the estimate
TASKS = {                    # key in rules.yaml -> text for the user
    "tool_change": "take another tool", "hidden": "find a hidden screw", "turn": "turn the product over",
    "turn_heavy": "turn the product over with two hands", "position": "put the tool or fingers on a fastener",
    "screw_short": "short screw", "screw_medium": "medium screw", "screw_long": "long screw", "clip": "clip or snap fit",
    "plug": "pull a plug", "remove": "take a part away", "rivet": "drill out a rivet", "nut": "loosen a nut",
    "glue": "peel glued parts apart", "tilt": "shift and tilt a part"}
ONE_HAND_KG, LIMIT_KG, LIMIT_D_MM, LIMIT_RATIO = 2.0, 4.0, 6.0, 5.0      # limits of the published table
HANDS = "hands / pry tool"
_THREADS = {}


# ------------------------------------------------------------------ what the CAD file says
def thread_of(part):
    """(diameter, length below the head) of a screw in mm, or None when the shape does not tell."""
    key = id(part.geom) if part.geom is not None else None
    if key is not None and key in _THREADS and _THREADS[key][0] is part.geom:
        return _THREADS[key][1]
    out = _measure(part)
    if key is not None:
        _THREADS[key] = (part.geom, out)
        while len(_THREADS) > 2000:
            _THREADS.pop(next(iter(_THREADS)))
    return out


def _measure(part):
    v, edges = np.asarray(part.mesh.vertices), np.asarray(part.mesh.edges_unique)
    if len(v) < 4:
        return None
    u, ways = screw_axis(part)
    u = np.asarray(u, float) * ways[0]                       # points out of the head
    e = np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))])
    e /= np.linalg.norm(e)
    flat = np.stack([v @ e, v @ np.cross(u, e)], axis=1)
    flat -= (flat.min(axis=0) + flat.max(axis=0)) / 2
    c = v @ u
    lo, hi = float(c.min()), float(c.max())
    if hi - lo < 0.5:
        return None
    a, b = edges[:, 0], edges[:, 1]
    span = c[b] - c[a]
    radii = []
    for z in lo + (hi - lo) * np.linspace(0.08, 0.4, 9):     # the thread, seen from the tip
        cut = (np.minimum(c[a], c[b]) <= z) & (np.maximum(c[a], c[b]) >= z) & (np.abs(span) > 1e-9)
        if cut.any():
            t = ((z - c[a[cut]]) / span[cut])[:, None]
            radii.append(float(np.linalg.norm(flat[a[cut]] * (1 - t) + flat[b[cut]] * t, axis=1).max()))
    if not radii:
        return None
    r = float(np.median(radii))
    head = c[np.linalg.norm(flat, axis=1) > 1.35 * r]
    length = (float(head.min()) if len(head) and len(ways) == 1 else hi) - lo
    return (round(2 * r, 2), round(length, 2)) if r > 0 and length > 0 else None


def part_info(parts):
    """What scoring needs to know of every part."""
    return {p.name: {"category": p.category, "bom": p.bom, "bounds": p.bounds.tolist(),
                     "thread": thread_of(p) if p.category == "fastener" else None} for p in parts}


def weight_range(parts):
    """(lightest, heaviest) in kg: all plastic (1.0 g/cm3) or all steel (7.85). The CAD file has no weights."""
    litres = sum(abs(float(p.mesh.volume)) for p in parts) / 1e6
    return round(litres * 1.0, 2), round(litres * 7.85, 2)


# ------------------------------------------------------------------ the estimate
def tool_name(rules, bom):
    """Driver name including its size, so M3 and M4 screws count as different bits."""
    if bom.get("fastener_type") == "rivet":
        return "drill"
    drive, size = bom.get("drive") or "none", bom.get("fastener_size") or ""
    code = rules.get("tool_size", {}).get(drive, {}).get(size, "")
    return f"{rules['tools'].get(drive) or drive + ' driver'} {code}".strip()


def by_hand(tool):
    return tool.startswith("hands")


def glue_joints(steps, info, adj):
    """[(step number, glued part)] where glue still holds the leaving part to one that stays."""
    gone, out = set(), []
    for i, s in enumerate(steps):
        leaving = {s["part"], *s.get("with", []), *s.get("unit", []), *s.get("module", [])}
        gone |= leaving
        out += [(i, n) for n in s.get("with", []) if info[n]["bom"].get("fastener_type") == "adhesive"
                and any(o not in gone and info[o]["category"] != "fastener" for o in adj.get(n, []))]
    return out


def remarks(outsides):
    """Plain remarks on what lies outside the published table, for one component or for all together."""
    got = {k: list(dict.fromkeys(x for o in outsides for x in o.get(k, []))) for k in ("heavy", "thick", "long", "unmeasured", "guessed")}
    some = lambda k: ", ".join(got[k][:3]) + (f" and {len(got[k]) - 3} more" if len(got[k]) > 3 else "")
    out = got["heavy"][:1]
    if got["thick"]:
        out.append(f"{some('thick')}: the published times are for screws up to M6")
    if got["long"]:
        out.append(f"{some('long')}: very long, the published times end at five times the thickness")
    if got["unmeasured"]:
        out.append(f"{some('unmeasured')}: length not measurable, taken as long screws")
    if got["guessed"]:
        out.append(f"no published time found for: {', '.join(got['guessed'])}. A team assumption is used")
    return out


def by_table(n, table):
    """(seconds, []) for the counted tasks by another table, or (None, [tasks without a value]). Never mixes two tables."""
    missing = [TASKS[k] for k, c in n.items() if c and k not in table]
    return (None, missing) if missing else (round(sum(c * table[k]["s"] for k, c in n.items() if c), 2), [])


def spread(rows, rules, unmeasured, unknown_weight):
    """(lowest, highest) seconds: every time off by its share in the same direction, and what the CAD file does not tell."""
    T, R = rules["times"], rules["repair_time"].get("range") or {"published": 0, "assumed": 0}
    low = high = 0.0
    for r in rows:
        share = R["assumed" if r["source"].startswith("Team assumption") else "published"]
        least = most = r["total_s"]
        if r["task"] == "screw_long":                        # an unknown length was taken as long
            least -= unmeasured * max(0, T["screw_long"]["s"] - T["screw_short"]["s"])
        if r["task"] == "turn" and unknown_weight:           # one hand or two
            most += r["count"] * max(0, T["turn_heavy"]["s"] - T["turn"]["s"])
        low, high = low + least * (1 - share), high + most * (1 + share)
    return round(low, 2), round(high, 2)


def bundles(steps, info):
    """How parts that come out together were counted, in words. The same rules as in estimate() and the score."""
    out = []
    for s in steps:
        if s.get("module"):
            out.append(f"a module of {len(s['module'])} parts is taken out in one lift and counts as one part ({s['part']}); then only what "
                       "holds this component inside it is counted. Its other parts and the walk to the bench are not")
        elif s.get("unit"):
            n = 1 + sum(info[x]["category"] != "fastener" for x in s["unit"])
            more = len(s["unit"]) - 3
            out.append(f"{s['part']} and {', '.join(s['unit'][:3])}{f' and {more} more' if more > 0 else ''} come out in one step; separating them is counted as taking {n} parts away")
    return list(dict.fromkeys(out))


def estimate(steps, info, rules, adj, room=None, mass=None):
    """dict(removal_s, reassembly_s, reassembly_note, rows, warnings, turns). mass: kg, or a range (from, to)."""
    n = dict.fromkeys(TASKS, 0)
    held = 0                                                 # fasteners a tool or finger is put on, without plugs and lids
    low, high = (mass if isinstance(mass, (tuple, list)) else (mass, mass)) if mass is not None else (0.0, None)
    turn = "turn_heavy" if low >= ONE_HAND_KG else "turn"
    in_hand, way = None, None
    thick, long, unmeasured, clips, screws = [], [], [], 0, 0
    for s in steps:
        bom, category = info[s["part"]]["bom"], info[s["part"]]["category"]
        if way is not None and s["direction"] != way:
            n[turn] += 1
        way = s["direction"]
        n["plug"] += len(s.get("unplug", []))
        n["position"] += len(s.get("unplug", []))
        n["tilt"] += bool(s.get("tilt"))
        if s.get("snap"):
            n["position"] += 1
            n["clip"] += 1
        if category != "fastener":
            n["remove"] += 1 + sum(info[x]["category"] != "fastener" for x in s.get("unit", []))
            continue
        tool, kind = tool_name(rules, bom), bom.get("fastener_type") or "screw"
        if kind == "plug":                                   # stays on its wires: nothing to put aside
            n["position"] += 1
            n["plug"] += 1
            continue
        if not by_hand(tool) and tool != in_hand:
            n["tool_change"] += 1
            in_hand = tool
        n["position"] += 1
        held += 1
        n["hidden"] += (room or {}).get(s["part"], {}).get("shaft_status") == "blocked"
        n["nut"] += sum(info[x]["bom"].get("fastener_type") == "nut" for x in s.get("with", []))
        if kind in ("clip", "snap"):
            n["clip"] += 1
            n["remove"] += 1
            clips += 1
        elif kind == "rivet":
            n["rivet"] += 1
        elif kind == "nut":
            n["nut"] += 1
        else:                                                # the time of a screw includes putting it aside
            screws += 1
            thread = info[s["part"]].get("thread")
            ratio = thread[1] / thread[0] if thread else None
            n["screw_long" if ratio is None or ratio > 3 else "screw_short" if ratio < 2 else "screw_medium"] += 1
            if not thread:
                unmeasured.append(s["part"])
            elif ratio > LIMIT_RATIO:
                long.append(s["part"])
            size = str(bom.get("fastener_size") or "")
            if (float(size[1:]) if size[:1] == "M" and size[1:].replace(".", "", 1).isdigit() else (thread or (0,))[0]) > LIMIT_D_MM:
                thick.append(f"{s['part']} ({size or 'thick'})")
    n["glue"] = len(glue_joints(steps, info, adj))

    # what loosening the fasteners takes, without looking for them, changing tools, and everything that is no fastener
    work = held * rules["times"]["position"]["s"] + clips * (rules["times"]["clip"]["s"] + rules["times"]["remove"]["s"]) + sum(
        n[k] * rules["times"][k]["s"] for k in ("screw_short", "screw_medium", "screw_long", "rivet", "nut"))
    outside = {"thick": thick, "long": long, "unmeasured": unmeasured}
    if low > LIMIT_KG:
        outside["heavy"] = [f"the product weighs more than {LIMIT_KG:g} kg; the published times are for lighter ones"]
    elif high is not None and high > LIMIT_KG and n[turn]:
        outside["heavy"] = [f"the weight is not in the CAD file ({low:g} to {high:g} kg, all plastic or all steel); "
                            "the published times are for products up to 4 kg"]
    T = rules["times"]
    rows = [{"task": k, "what": TASKS[k], "count": c, "each_s": T[k]["s"], "total_s": round(c * T[k]["s"], 2),
             "source": T[k]["source"]} for k, c in n.items() if c]
    outside["guessed"] = [r["what"] for r in rows if r["source"].startswith("Team assumption")]
    total = round(sum(r["total_s"] for r in rows), 2)
    factor, table = rules["repair_time"]["reassembly_factor"], rules.get("reassembly_times") or {}
    back, missing = by_table(n, table) if table else (None, [])
    note = "from the table reassembly_times in rules.yaml, not part of the score"
    if back is None:
        back = round(total * factor, 2)
        note = f"not calibrated: taken as {factor:g} x the removal time, not part of the score"
        if missing:
            note += f"; the reassembly table has no value for: {', '.join(missing)}"
    other, second = rules.get("second_times") or {}, None
    if other.get("times"):
        s, gap = by_table(n, other["times"])
        second = {"name": other["name"], "removal_s": s, "missing": gap}
    low_s, high_s = spread(rows, rules, len(unmeasured), low < ONE_HAND_KG and high is not None and high >= ONE_HAND_KG)
    return {"removal_s": total, "fastener_s": round(work, 2), "screws": screws, "screws_outside": len({x.split(" (")[0] for x in thick} | set(long)),
            "too_heavy": low > LIMIT_KG, "low_s": low_s, "high_s": high_s, "reassembly_s": back, "reassembly_note": note, "second": second, "rows": rows, "outside": outside, "warnings": remarks([outside]), "turns": n["turn"] + n["turn_heavy"]}
