"""
What a designer knows and a CAD file does not say: constraints.yaml, one per model, edited on the web page.

  parts:                              # every key is optional
    PCB:   {position: movable, mounts: [STANDOFF_1, STANDOFF_2]}     # fixed, movable or conditional
    FAN:   {position: conditional, condition: "noise test again"}
    COVER: {min_screws: 4, snap_fit: "yes", opening: "no"}
  cables:   [{cable: HARNESS, ends: [PCB, FAN], max_length_mm: 120, slack_mm: 10, min_bend_mm: 8, route: [[0, 0, 20]]}]
                                     # route: points in between, [] = straight; left out = not known
  thermal:  [{parts: [THERMAL_PAD, PCB]}]                            # must keep touching
  ports:    [{part: USB_PORT, side: "+X"}]                           # must stay in line with its opening
  keep_out: [{name: antenna, min: [0, 0, 0], max: [10, 10, 10]}]     # mm; nothing may be moved in here
  approved: [{fix: move, part: PCB, topics: [heat, cost], by: "name"}]   # what an engineer has confirmed, see core/checks.py
  complete: [cables, thermal, ports, keep_out]                       # these lists name everything there is

What is not stated is unknown, never "no problem": see verdict() in core/fixes.py.
"""
from pathlib import Path

import numpy as np
import yaml

from core import design
from core.checks import TOPICS
from core.sweep import touching

POSITIONS = ("fixed", "movable", "conditional")
PART_KEYS = ("position", "condition", "mounts", "min_screws", "snap_fit", "opening")
LISTS = ("cables", "thermal", "ports", "keep_out")
SIDES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
ITEM_KEYS = {"cables": {"cable", "ends", "max_length_mm", "slack_mm", "min_bend_mm", "route"}, "thermal": {"parts"}, "ports": {"part", "side"},
             "keep_out": {"name", "min", "max"}}
KINDS = ("move", "fewer_screws", "one_screw_type", "snap_fit", "access_hatch", "removal_direction")
NAMES = {"cables": "cables", "thermal": "thermal contacts", "ports": "ports", "keep_out": "keep-out zones"}


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def check(raw, parts):
    """The constraints with every key present. Raises ValueError with a plain reason."""
    raw = raw if raw is not None else {}
    names = {p.name for p in parts}

    def need(ok, text):
        if not ok:
            raise ValueError(f"constraints: {text}")
    need(isinstance(raw, dict), "this is not a constraints file")
    odd = set(raw) - {"parts", "complete", "approved", *LISTS}
    need(not odd, f"{', '.join(map(str, odd))} is not a known section")
    known = lambda n: need(isinstance(n, str) and n in names, f"there is no part named {n}")
    out = {"parts": {}}
    need(isinstance(raw.get("parts") or {}, dict), "parts must be a list of part names with their settings")
    for name, row in (raw.get("parts") or {}).items():
        known(name)
        need(isinstance(row, dict), f"{name} has no settings")
        odd = set(row) - set(PART_KEYS)
        need(not odd, f"{name}: {', '.join(map(str, odd))} is not a known setting")
        r = {k: v for k, v in row.items() if v not in (None, "", [])}
        for k in ("snap_fit", "opening"):              # YAML reads a bare yes as true
            if isinstance(r.get(k), bool):
                r[k] = "yes" if r[k] else "no"
            need(r.get(k, "yes") in ("yes", "no"), f"{name}: {k} must be yes or no, not {r.get(k)}")
        need(r.get("position", "fixed") in POSITIONS, f"{name}: position must be fixed, movable or conditional, not {r.get('position')}")
        if "condition" in r:
            r["condition"] = str(r["condition"])
        need(isinstance(r.get("mounts", []), list), f"{name}: mounts must be a list")
        for m in r.get("mounts", []):
            known(m)
            need(m != name, f"{name} cannot be its own mount")
        n = r.get("min_screws", 1)
        need(isinstance(n, int) and not isinstance(n, bool) and n >= 1, f"{name}: min_screws must be 1 or more")
        if r:
            out["parts"][name] = r
    for section in LISTS:
        items = raw.get(section) or []
        need(isinstance(items, list) and all(isinstance(x, dict) for x in items), f"{section} must be a list")
        for x in items:
            odd = set(x) - ITEM_KEYS[section]
            need(not odd, f"{section}: {', '.join(map(str, odd))} is not a known setting")
            if section == "cables":
                known(x.get("cable"))
                ends = x.get("ends")
                need(isinstance(ends, list) and len(ends) == 2 and ends[0] != ends[1], f"{x['cable']} needs two ends")
                [known(e) for e in ends]
                need(_number(x.get("max_length_mm")) and x["max_length_mm"] > 0, f"{x['cable']} needs a length above 0 mm")
                for k in ("slack_mm", "min_bend_mm"):
                    need(x.get(k) is None or _number(x[k]) and x[k] >= 0, f"{x['cable']}: {k} must be 0 or more")
                way = x.get("route")
                need(way is None or isinstance(way, list) and all(isinstance(q, list) and len(q) == 3 and all(map(_number, q)) for q in way),
                     f"{x['cable']}: the route must be a list of points with x, y and z")
            elif section == "thermal":
                pair = x.get("parts")
                need(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1], "a thermal contact needs two parts")
                [known(e) for e in pair]
            elif section == "ports":
                known(x.get("part"))
                need(x.get("side") in SIDES, f"{x['part']}: the side must be one of {', '.join(SIDES)}, not {x.get('side')}")
            else:
                box = [x.get("min"), x.get("max")]
                need(all(isinstance(b, list) and len(b) == 3 and all(map(_number, b)) for b in box)
                     and all(a < b for a, b in zip(*box)), f"keep-out zone {x.get('name') or '(no name)'} needs min and max, with min below max")
        out[section] = [dict(x) for x in items]
    out["approved"] = []
    for x in raw.get("approved") or []:
        need(isinstance(x, dict) and set(x) == {"fix", "part", "topics", "by"} and x["fix"] in KINDS and isinstance(x["part"], str)
             and isinstance(x["topics"], list) and x["topics"] and set(map(str, x["topics"])) <= set(TOPICS) and str(x["by"] or "").strip(),
             f"approved needs fix ({', '.join(KINDS)}), part, topics ({', '.join(TOPICS)}) and by, the name of the engineer")
        out["approved"].append({**x, "by": str(x["by"]).strip()})
    done = raw.get("complete") or []
    need(isinstance(done, list) and set(map(str, done)) <= set(LISTS), "complete can only name " + ", ".join(LISTS))
    out["complete"] = [k for k in LISTS if k in done]
    return out


def load(path, parts):
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError(f"constraints: {Path(path).name} is not a valid YAML file")
    return check(raw, parts)


def save(cons, path):
    Path(path).write_text("# ServiceScope constraints, see core/constraints.py\n"
                          + yaml.safe_dump(cons, sort_keys=False, allow_unicode=True), encoding="utf-8")


def part(cons, name):
    return (cons or {}).get("parts", {}).get(name, {})


def apply(cons, parts):
    """Hand the declared positions to the rest of the tool as if they were in the parts list."""
    for p in parts:
        pos = part(cons, p.name).get("position")
        if pos:
            p.bom = {**p.bom, "position": "" if pos == "fixed" else "free"}


def locked(cons):
    """{part: reason} for parts that the constraints hold in place."""
    out = {n: "fixed in the constraints" for n, r in (cons or {}).get("parts", {}).items() if r.get("position") == "fixed"}
    for x in (cons or {}).get("ports", []):
        out[x["part"]] = f"port, has to line up with its opening at {x['side']}"
    return out


# ------------------------------------------------------------------ checks after a change
def drawn_length(mesh):
    """Length of a cable as drawn, taken as one round wire: area = pi d L and volume = pi d d L / 4."""
    v, a = abs(float(mesh.volume)), float(mesh.area)
    return a * a / (4 * np.pi * v) if v > 0 else 0.0


def _route(x, a, b):
    """(length, tightest bend that fits, the corner) of a cable from a over its points to b. Bends are rounded evenly."""
    near = lambda box, p: np.clip(p, box[0], box[1])
    pts = [np.array(q, float) for q in x["route"]]
    if pts:
        pts = [near(a, pts[0]), *pts, near(b, pts[-1])]
    else:
        mid = (np.maximum(a[0], b[0]) + np.minimum(a[1], b[1])) / 2
        pts = [near(a, mid), near(b, mid)]
    legs = [q - p for p, q in zip(pts, pts[1:]) if np.linalg.norm(q - p) > 1e-6]
    size = [float(np.linalg.norm(v)) for v in legs]
    tight = np.inf
    for i in range(len(legs) - 1):
        cos = float(np.clip(legs[i] @ legs[i + 1] / (size[i] * size[i + 1]), -1, 1))
        turn = np.arccos(cos)
        if turn > 1e-3:                                # a leg between two bends is shared by both
            room = min(size[i] / (1 if i == 0 else 2), size[i + 1] / (1 if i + 2 == len(legs) else 2))
            tight = min(tight, room / np.tan(min(turn, np.pi - 1e-3) / 2))
    return sum(size), tight


def _cable(x, a, b, say):
    """Length, slack and bends of one cable after a change. a, b: boxes of the parts at its ends."""
    n, has, spare = x["cable"], x["max_length_mm"], x.get("slack_mm") or 0
    straight = design.gap(a, b)
    if straight + spare > has:
        return say("cables", "fail", f"{n} is too short: its ends are {straight:.0f} mm apart, it has {has:g} mm{f' with {spare:g} mm slack' if spare else ''}")
    if x.get("route") is None:
        return say("cables", "unknown", f"the route of {n} is not listed: about {np.abs(a.mean(0) - b.mean(0)).sum():.0f} mm around corners, it has {has:g} mm")
    length, bend = _route(x, a, b)
    if length + spare > has:
        return say("cables", "fail", f"{n} is too short: its route is {length:.0f} mm{f' plus {spare:g} mm slack' if spare else ''}, it has {has:g} mm")
    if x.get("min_bend_mm") is None:
        return say("cables", "unknown", f"the smallest bend that {n} allows is not listed")
    if bend < x["min_bend_mm"]:
        return say("cables", "fail", f"{n} would bend to {bend:.0f} mm, it allows {x['min_bend_mm']:g} mm")


def _inside(zone, p):
    """True if the part reaches into the zone (a box)."""
    import trimesh
    lo, hi = np.array(zone["min"], float), np.array(zone["max"], float)
    b = p.bounds
    if np.any(b[1] <= lo) or np.any(b[0] >= hi):
        return False
    v = p.mesh.vertices
    if np.any(np.all((v > lo) & (v < hi), axis=1)):
        return True
    return len(touching([trimesh.creation.box(bounds=np.array([lo, hi])), p.mesh], 0.0)) > 0


def examine(cons, old, new, changed, sections, touched=None):
    """Checks of the declared lists after a change.
    old, new: parts before and after; changed: parts that moved, are new or were cut; touched(name, name, new)."""
    cons = cons or {k: [] for k in (*LISTS, "complete")}
    was, now = {p.name: p for p in old}, {p.name: p for p in new}
    if touched is None:
        touched = lambda a, b, by: len(touching([by[a].mesh, by[b].mesh], 0.1)) > 0
    out = []
    say = lambda section, result, text: out.append({"check": NAMES[section], "result": result, "text": text})
    for section in sections:
        before = len(out)
        for x in cons[section]:
            if section == "cables":
                a, b = x["ends"]
                if not {a, b} & changed or a not in now or b not in now:
                    continue
                _cable(x, now[a].bounds, now[b].bounds, say)
            elif section == "thermal":
                a, b = x["parts"]
                if not {a, b} & changed:
                    continue
                if not touched(a, b, was):
                    say(section, "unknown", f"{a} and {b} are listed as a thermal contact but do not touch in the CAD file")
                elif a not in now or b not in now or not touched(a, b, now):
                    say(section, "fail", f"{a} and {b} would lose their thermal contact")
            elif section == "ports":
                n, k, sign = x["part"], "XYZ".index(x["side"][1]), 1 if x["side"][0] == "+" else -1
                if n not in now or not np.allclose(was[n].bounds, now[n].bounds, atol=0.1):
                    say(section, "fail", f"{n} would no longer line up with its opening at {x['side']}")
                    continue
                front = now[n].bounds.copy()
                front[(0, 1) if sign > 0 else (1, 0), k] = front[1 if sign > 0 else 0, k], sign * 1e6
                for m in sorted(changed - {n}):
                    if m in now and _overlap(front, now[m].bounds) and not (m in was and _overlap(front, was[m].bounds)):
                        say(section, "fail", f"{m} would stand in front of {n}")
            else:
                for m in sorted(changed):
                    if m in now and _inside(x, now[m]) and not (m in was and _inside(x, was[m])):
                        say(section, "fail", f"{m} would be in the keep-out zone {x.get('name') or ''}".strip())
                        break
        if section not in cons["complete"]:
            say(section, "unknown", f"not stated whether all {NAMES[section]} are listed")
        elif section == "cables":
            listed = {x["cable"] for x in cons["cables"]}
            for p in new:
                if design.is_cable(p) and p.category in ("component", "other") and p.name not in listed:
                    say(section, "unknown", f"{p.name}: its ends and length are not listed")
        if len(out) == before:
            say(section, "ok", f"{NAMES[section]} kept")
    return out


def _overlap(a, b):
    return bool(np.all(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]) > 0.2))
