"""
Parts that are not ordinary rigid parts: cables, snap fits, adhesives, springs, rubber and solder.

They are taken from the parts list, from the name, or (coil springs) from the shape. The removal planner treats
springs and rubber as rigid bodies, so a result that depends on one of them says so.
"""
import re

import numpy as np

from core.design import is_cable

DECLARED = {"cable": "cable", "clip": "snap fit", "snap": "snap fit", "adhesive": "adhesive", "soldered": "solder"}
RUBBER = re.compile(r"\b(rubber|silicone|elastomer|epdm|nbr|tpu|tpe|neoprene|viton|fkm|foam)\b", re.I)
NAMES = [("spring", r"\b(coil |leaf |torsion |wave )?springs?\b"),
         ("rubber", r"\b(o ?rings?|gaskets?|seals?|grommets?|bellows?|diaphragms?|membranes?|bumpers?|rubber|(timing |drive )?belts?(?! *(tensioner|roller|pulley|idler|clamp|wheel))|hoses?)\b")]
HOW = {"cable": "bends and never blocks; it is unplugged or taken off first", "snap fit": "is unclipped; the force is not known",
       "adhesive": "leaves with its part; the force is not known", "solder": "stays on its board",
       "spring": "the stored force is not known", "rubber": "it can be squeezed or stretched in reality"}


def is_coil(mesh):
    """True for a coil: seen from every side the same wire passes several times, a bit higher at each angle, round an empty middle."""
    if len(mesh.faces) < 60:
        return False
    P, area = np.asarray(mesh.triangles_center), np.asarray(mesh.area_faces)
    size = np.ptp(np.asarray(mesh.vertices), axis=0)
    for k in range(3):
        a, b = [i for i in range(3) if i != k]
        if abs(size[a] - size[b]) > 0.15 * max(size[a], size[b]) or size[k] <= 0:
            continue
        mid = (mesh.bounds[0] + mesh.bounds[1]) / 2
        x, y = P[:, a] - mid[a], P[:, b] - mid[b]
        r, R = np.hypot(x, y), max(size[a], size[b]) / 2
        if area[r < 0.3 * R].sum() > 0.02 * area.sum():
            continue
        z, slot = P[:, k], np.floor((np.arctan2(y, x) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
        first, count, step = [], [], []
        for s in range(12):
            h = np.sort(z[slot == s])
            cut = np.flatnonzero(np.diff(h) > 0.06 * size[k]) if len(h) else []
            groups = np.split(h, np.asarray(cut, int) + 1) if len(h) else []
            count.append(len(groups))
            if len(groups) >= 3:
                c = np.array([g.mean() for g in groups])
                step.append(np.median(np.diff(c)))
                first.append((s, c[1]))
        if min(count) < 3 or len(step) < 12:
            continue
        pitch = float(np.median(step))
        turn = np.array([c / pitch - sg * s / 12 for sg in (1, -1) for s, c in first]).reshape(2, -1)
        spread = np.abs(np.exp(2j * np.pi * turn).mean(axis=1))              # 1 = the height follows the angle exactly
        if spread.max() > 0.9:
            return True
    return False


def kinds(parts):
    """[{part, kind, how}] for every part that is not an ordinary rigid part."""
    out, memo = [], {}
    for p in parts:
        b, text = p.bom, re.sub(r"[_\W\d]+", " ", f"{p.name} {p.bom.get('description') or ''}")
        kind, how = DECLARED.get(b.get("fastener_type")), "parts list"
        if not kind and is_cable(p):
            kind, how = "cable", "name"
        if not kind and p.category == "fastener":
            continue                                   # a spring washer or a screw with a seal is still a screw
        if not kind:
            kind, how = next((k for k, pat in NAMES if re.search(pat, text, re.I)), None), "name"
        if not kind and RUBBER.search(b.get("material") or ""):
            kind, how = "rubber", "material"
        if not kind and p.category != "component":
            key = id(p.geom) if p.geom else p.name     # the same shape many times is looked at once
            if key not in memo:
                memo[key] = is_coil(p.mesh)
            kind, how = ("spring", "shape") if memo[key] else (None, "")
        if kind:
            out.append({"part": p.name, "kind": kind, "how": how})
    return out


def by_kind(found):
    """One line per kind for the report: which parts, and how the program treats them."""
    out = []
    for kind in HOW:
        mine = [f["part"] + (" (seen from its shape)" if f["how"] == "shape" else "") for f in found if f["kind"] == kind]
        if mine:
            out.append(f"{kind}: {_few(mine, 5)}. {HOW[kind][:1].upper()}{HOW[kind][1:]}" + (". Treated as rigid" if kind in ("spring", "rubber") else ""))
    return out


def _few(names, n=3):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def notes(found, plans):
    """(doubts, remarks). A doubt: a plan takes a spring or rubber part out as if it were rigid."""
    used = {n for p in plans.values() if p["ok"] for s in p["steps"] for n in (s["part"], *s.get("unit", []), *s.get("module", []))}
    doubts, info = [], []
    for kind in ("spring", "rubber"):
        mine = [f["part"] for f in found if f["kind"] == kind]
        moved = [n for n in mine if n in used]
        if moved:
            doubts.append(f"{_few(moved)}: {kind}, taken out as a rigid part; {HOW[kind]}")
        rest = [n for n in mine if n not in used]
        if rest:
            info.append(f"{_few(rest)}: {kind}, treated as rigid; {HOW[kind]}")
    return doubts, info
