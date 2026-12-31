"""
What the design needs, apart from being easy to take apart:

  repair_rates()   how often each component is repaired, which decides how much it counts in the product score
  locked_parts()   parts that cannot be moved: ports, switches, parts at an opening, parts the user locked
  keep_together()  parts that must stay next to each other, for example a fan and what it cools
  airflow(), heat_notes()   what a move does to cooling. Distances only: a CAD file holds no temperatures

The words and distances are in rules/rules.yaml. The parts list can overrule them with the columns
repair (often, sometimes, rarely), position (locked, free) and keep_near (part names, separated by ;).
"""
import re

import numpy as np

LEVELS = ("often", "sometimes", "rarely")


def has_word(name, words):
    """The word from the list that the part name contains (FAN_2 contains FAN), or None."""
    own = [re.sub(r"\d+$", "", w) for w in re.split(r"[^A-Z0-9]+", str(name).upper()) if w]
    return next((k for k in (str(w).upper() for w in words or []) if k in own or k + "S" in own), None)


def is_cable(part):
    """Wiring bends and is laid anew after a move, whatever the parts list calls it."""
    return part.bom.get("fastener_type") == "cable" or bool(has_word(part.name, ("HARNESS", "CABLE", "WIRE", "WIRING"))
                                                           and not has_word(part.name, ("CLAMP", "HOLDER", "GLAND", "CARRIER", "CHAIN", "DUCT", "GUIDE", "MOUNT")))


# ------------------------------------------------------------------ how often a part is repaired
def repair_rates(rows, rules, service=None):
    """rows: {component: BOM row}. Returns {component: {level, weight, why}}.
    Order: the user's answer, then service records, then an assumption from the kind of part."""
    F = rules.get("repair_frequency") or {}
    weight = {k: (F.get("weights") or {}).get(k, 1.0) for k in LEVELS}
    fixed = rules.get("component_weights") or {}
    counts = {n: (service or {}).get(n.upper(), {}).get("n_records", 0) for n in rows}
    use_records = sum(counts.values()) >= F.get("min_records", 10)
    out = {}
    for n, row in rows.items():
        said, word = row.get("repair"), has_word(n, F.get("often"))
        if said in LEVELS:
            level, w, why = said, weight[said], "set in the parts list"
        elif use_records:
            share = counts[n] / max(counts.values())
            level = LEVELS[0] if share > 2 / 3 else LEVELS[1] if share > 1 / 3 else LEVELS[2]
            w = round(weight["rarely"] + share * (weight["often"] - weight["rarely"]), 2)
            why = f"{counts[n]} of {sum(counts.values())} service records"
        elif row.get("material") == "Li-ion" or word:
            level, w, why = "often", weight["often"], "assumed: this kind of part wears out"
        elif has_word(n, F.get("sometimes")):
            level, w, why = "sometimes", weight["sometimes"], "assumed: it has moving pieces"
        else:
            level, w, why = "rarely", weight["rarely"], "assumed"
        out[n] = {"level": level, "weight": fixed.get(n, w), "why": "component_weights in rules.yaml" if n in fixed else why}
    return out


# ------------------------------------------------------------------ parts that cannot move
def locked_by_row(name, row, rules):
    """Reason why this part cannot move, from the parts list and its name, or None."""
    if row.get("position") == "locked":
        return "locked in the parts list"
    word = has_word(name, (rules.get("design") or {}).get("locked"))
    if word and row.get("position") != "free" and row.get("category") == "component":
        return f"{word.lower()}: the user has to reach it from outside"
    return None


def locked_parts(parts, rules, fixed):
    """{part: reason} for every part that must stay where it is."""
    out, scene = {}, None
    for p in parts:
        if p.name in fixed or p.category == "fastener":
            continue
        why = locked_by_row(p.name, p.bom, rules)
        if not why and p.category == "component" and p.bom.get("position") != "free" and not is_cable(p):
            scene = scene or _scene(parts)
            if _at_opening(p, scene):
                why = "it sits at an opening in the housing"
        if why:
            out[p.name] = why
    return out


def _scene(parts):
    """All triangles with the number of their part."""
    owner = np.concatenate([np.full(len(p.mesh.faces), i) for i, p in enumerate(parts)])
    return parts, np.concatenate([np.asarray(p.mesh.triangles) for p in parts]), owner


def _hit(scene, points, k, at, sign):
    """The set of parts met by a ray along axis k from each point (given in the other two axes)."""
    _, T, owner = scene
    u, v = [a for a in range(3) if a != k]
    met = []
    for x, y in points:
        near = (T[:, :, u].min(1) <= x) & (T[:, :, u].max(1) >= x) & (T[:, :, v].min(1) <= y) & (T[:, :, v].max(1) >= y)
        t, own = T[near], owner[near]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        area = (b[:, u] - a[:, u]) * (c[:, v] - a[:, v]) - (c[:, u] - a[:, u]) * (b[:, v] - a[:, v])
        ok = np.abs(area) > 1e-12                      # triangles seen edge-on are not hit
        a, b, c, area, own = a[ok], b[ok], c[ok], area[ok], own[ok]
        s = ((x - a[:, u]) * (c[:, v] - a[:, v]) - (c[:, u] - a[:, u]) * (y - a[:, v])) / area
        r = ((b[:, u] - a[:, u]) * (y - a[:, v]) - (x - a[:, u]) * (b[:, v] - a[:, v])) / area
        depth = a[:, k] + s * (b[:, k] - a[:, k]) + r * (c[:, k] - a[:, k])
        met.append(set(own[(s >= 0) & (r >= 0) & (s + r <= 1) & (sign * (depth - at) > 0)].tolist()))
    return met


def _at_opening(part, scene):
    """Seen from one side the part is open to the outside while the housing surrounds it."""
    parts = scene[0]
    outside = np.array([p.bounds for p in parts if p.category == "structure"])
    if not len(outside):
        return False
    outside = outside[:, 0].min(0), outside[:, 1].max(0)
    me = next(i for i, p in enumerate(parts) if p is part)
    housing = {i for i, p in enumerate(parts) if p.category == "structure"}
    lo, hi = part.bounds
    for k in range(3):
        u, v = [a for a in range(3) if a != k]
        # an uneven grid, so that no ray runs exactly along an edge
        f = (np.arange(5) + 0.47) / 5
        gu, gv = (lo[u] + f * (hi[u] - lo[u]), lo[v] + f * (hi[v] - lo[v]))
        inner = [(x, y) for x in gu for y in gv]
        ring = [(x, y) for x in gu for y in (lo[v] - 3, hi[v] + 3)] + [(x, y) for y in gv for x in (lo[u] - 3, hi[u] + 3)]
        for sign in (1, -1):
            front, back = (hi[k], lo[k]) if sign > 0 else (lo[k], hi[k])
            if sign * (outside[sign > 0][k] - front) > 5:
                continue                               # behind a vent, not in an opening
            free = [not (m - {me}) for m in _hit(scene, inner, k, front, sign)]
            if np.mean(free) < 0.5:
                continue
            if np.mean([bool(m & housing) for m in _hit(scene, ring, k, back, sign)]) >= 0.5:
                return True
    return False


# ------------------------------------------------------------------ cooling
def gap(a, b):
    """Distance between two bounding boxes in mm (0 when they touch or overlap)."""
    return float(np.linalg.norm(np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))))


def _axis(part):
    return int(np.argmin(part.size))              # a fan blows along its shortest side


def keep_together(parts, rules):
    """[(part, other part, reason)] that a move must not pull apart."""
    D = rules.get("design") or {}
    by_name, out = {p.name: p for p in parts}, []
    for p in parts:
        for other in re.split(r"\s*;\s*", p.bom.get("keep_near") or ""):
            if other in by_name and other != p.name:
                out.append((p.name, other, "set in the parts list"))
    known = {frozenset(x[:2]) for x in out}
    comps = [p for p in parts if p.category == "component"]
    for c in comps:
        kind = has_word(c.name, D.get("coolers"))
        if not kind:
            continue
        k = _axis(c)
        for h in comps:
            if h is c or not has_word(h.name, D.get("heat_sources")) or frozenset((c.name, h.name)) in known:
                continue
            (lo, hi), (hl, hh) = c.bounds, h.bounds
            side = [a for a in range(3) if a != k]
            over = np.minimum(hi, hh) - np.maximum(lo, hl)
            faces = all(over[a] >= 0.25 * min(hi[a] - lo[a], hh[a] - hl[a]) for a in side) and over[k] <= 0
            if gap(c.bounds, h.bounds) <= (D.get("cooling_distance_mm", 30) if faces else 1.0):
                out.append((c.name, h.name, f"the {kind.lower()} probably cools it"))
    return out


def pulled_apart(was, now, rules):
    """was, now: a pair of parts before and after a move. True when they end up further apart, or
    when a fan no longer faces the part."""
    if gap(now[0].bounds, now[1].bounds) > gap(was[0].bounds, was[1].bounds) + 1:
        return True

    def faced(c, h):
        over = np.minimum(c.bounds[1], h.bounds[1]) - np.maximum(c.bounds[0], h.bounds[0])
        return np.prod([max(0.0, over[a]) for a in range(3) if a != _axis(c)])
    coolers = (rules.get("design") or {}).get("coolers")
    return any(has_word(was[i].name, coolers) and faced(now[i], now[1 - i]) < 0.75 * faced(was[i], was[1 - i]) for i in (0, 1))


def airflow(parts, rules, reach=10.0):
    """{fan: names of the parts in the space directly in front of and behind it}."""
    out = {}
    for c in parts:
        if c.category == "component" and has_word(c.name, (rules.get("design") or {}).get("airflow")):
            k, (lo, hi) = _axis(c), c.bounds.copy()
            lo[k], hi[k] = lo[k] - reach, hi[k] + reach
            out[c.name] = {p.name for p in parts if p is not c and p.category != "fastener"
                           and np.all(np.minimum(hi, p.bounds[1]) - np.maximum(lo, p.bounds[0]) > 0.5)}
    return out


def heat_notes(old, new, moving, rules):
    """Warnings for heat-sensitive parts that end up closer to a part that usually gets warm."""
    D = rules.get("design") or {}
    was, out = {p.name: p for p in old}, []
    for s in new:
        if s.category != "component" or not (s.bom.get("material") == "Li-ion" or has_word(s.name, D.get("heat_sensitive"))):
            continue
        for h in new:
            if h is s or h.category != "component" or (h.name in moving) == (s.name in moving) \
                    or not has_word(h.name, D.get("heat_sources")):
                continue
            a, b = gap(was[s.name].bounds, was[h.name].bounds), gap(s.bounds, h.bounds)
            if b < min(a - 2, D.get("heat_distance_mm", 20)):
                out.append(f"{s.name} gets closer to {h.name}, which usually gets warm ({a:.0f} mm -> {b:.0f} mm): check the cooling")
    return out
