"""
Checks of a design change that go beyond "nothing collides": thread, wall, driver, putting it back, and what only an
engineer can answer. Every function returns a note {check, result, text}; see verdict() in core/fixes.py.
"""
import re

import numpy as np

TOPICS = ("strength", "heat", "electrical", "cost", "manufacture")
WORDS = {"manufacture": "manufacturability"}


def note(check, result, text):
    return {"check": check, "result": result, "text": text}


def _crossings(mesh, points, k):
    """For every point: sorted heights at which the line through it along axis k meets the mesh."""
    a, b = [i for i in range(3) if i != k]
    T = np.asarray(mesh.triangles)
    out = []
    for p in points:
        x, y = T[:, :, a] - p[a], T[:, :, b] - p[b]
        w = np.stack([x[:, (i + 1) % 3] * y[:, (i + 2) % 3] - x[:, (i + 2) % 3] * y[:, (i + 1) % 3] for i in range(3)], axis=1)
        s = w.sum(axis=1)
        hit = (np.abs(s) > 1e-12) & (np.all(w >= 0, axis=1) | np.all(w <= 0, axis=1))
        h = np.sort((w[hit] * T[hit][:, :, k]).sum(axis=1) / s[hit])
        if len(h):
            h = h[np.r_[True, np.diff(h) > 1e-4]]
        out.append(h)
    return out


def engagement(screw, host, way, dia):
    """Length in mm over which material of the host surrounds the shank, or None when it cannot be measured."""
    k = "XYZ".index(way[1])
    lo, hi = screw.mesh.bounds[0][k], screw.mesh.bounds[1][k]
    c = screw.mesh.bounds.mean(axis=0)
    a, b = [i for i in range(3) if i != k]
    ring = []
    for t in np.arange(8) * np.pi / 4 + 0.13:
        p = c.copy()
        p[a], p[b] = p[a] + (0.6 * dia + 0.15) * np.cos(t), p[b] + (0.6 * dia + 0.15) * np.sin(t)
        ring.append(p)
    got = [sum(max(0.0, min(hi, z1) - max(lo, z0)) for z0, z1 in h.reshape(-1, 2)) for h in _crossings(host.mesh, ring, k) if len(h) % 2 == 0]
    return float(np.median(got)) if len(got) >= 5 else None


def thickness(part, host):
    """Thickness of the host where the part stands on it, straight on from the contact, or None."""
    a, b = part.mesh.bounds, host.mesh.bounds
    c = (np.maximum(a[0], b[0]) + np.minimum(a[1], b[1])) / 2
    best = None
    for k in range(3):
        mid = part.mesh.bounds.mean(axis=0)
        flat = [i for i in range(3) if i != k]
        spots = []                                     # not on the middle: a screw hole may be there
        for u, v in ((.3, .1), (-.3, -.1), (.1, -.3), (-.1, .3)):
            p = mid.copy()
            p[flat[0]], p[flat[1]] = p[flat[0]] + u * (a[1] - a[0])[flat[0]], p[flat[1]] + v * (a[1] - a[0])[flat[1]]
            spots.append(p)
        for face, sg in ((a[0][k], -1), (a[1][k], 1)):
            found = []
            for h in _crossings(host.mesh, spots, k):
                if len(h) % 2 == 0:
                    found += [z1 - z0 for z0, z1 in h.reshape(-1, 2) if abs((z1 if sg < 0 else z0) - face) < 0.2]
            if len(found) >= 2:
                best = min(found) if best is None else min(best, *found)
    return best


def _dia(part):
    m = re.fullmatch(r"M(\d+(?:\.\d+)?)", part.bom.get("fastener_size") or "")
    return float(m[1]) if m else None


def thread(screws, before, after, way, R):
    """screws: names of new or altered screws. before, after: {name: part}. One note for the weakest thread."""
    worst, blind = None, []
    for n in screws:
        s, d = after[n], _dia(after[n])
        got = [engagement(s, h, way.get(n, "+Z"), d) for h in after.values()
               if h.category != "fastener" and np.all(h.mesh.bounds[0] <= s.mesh.bounds[1]) and np.all(h.mesh.bounds[1] >= s.mesh.bounds[0])] if d else []
        got = [g for g in got if g]
        if not got:
            blind.append(n)
        elif worst is None or max(got) / d < worst[1]:
            worst = n, max(got) / d, max(got)
    if blind:
        return note("thread", "unknown", f"the thread of {', '.join(blind[:3])} could not be measured")
    if worst is None:
        return note("thread", "ok", "no screw or thread is changed")
    n, times, mm = worst
    text = f"{n} has {mm:.1f} mm of thread, {times:.1f} x its diameter"
    return note("thread", "ok", text) if times >= R["thread_per_dia"] else note(
        "thread", "change", f"{text}; at least {R['thread_per_dia']:g} x is wanted: add a boss or an insert")


def wall(pairs, R, extra=()):
    """pairs: [(part, host)] that rest on each other in a new place; extra: [(what, mm)] walls worked out elsewhere."""
    got = [(f"{h.name} under {p.name}", thickness(p, h)) for p, h in pairs] + list(extra)
    if not got:
        return note("wall", "ok", "no wall is changed")
    known = [(w, t) for w, t in got if t is not None]
    if not known:
        return note("wall", "unknown", f"the wall thickness of {got[0][0]} could not be measured")
    what, t = min(known, key=lambda x: x[1])
    return note("wall", "ok", f"thinnest wall concerned: {t:.1f} mm, {what}") if t >= R["wall_min_mm"] else note(
        "wall", "unknown", f"{what} is only {t:.1f} mm thick, at least {R['wall_min_mm']:g} mm is wanted")


def driver(old, now):
    """old, now: {screw: (shaft status, hand status)}. Only what gets worse counts."""
    worse = lambda bad: sorted(n for n, v in now.items() if bad in v and bad not in old.get(n, ()) and "blocked" not in old.get(n, ()))
    stuck, tight = [n for n, v in now.items() if v[0] == "blocked" and old.get(n, ("",))[0] != "blocked"], worse("tight")
    hand = [n for n, v in now.items() if v[1] == "blocked" and old.get(n, ("", ""))[1] != "blocked" and n not in stuck]
    if stuck:
        return note("driver", "fail", f"no screwdriver would reach {', '.join(sorted(stuck)[:3])}")
    if tight or hand:
        return note("driver", "unknown", f"little room for the {'hand' if hand else 'screwdriver'} at {', '.join(sorted(hand or tight)[:3])}")
    return note("driver", "ok", "every screw is reached as well as before")


def reassembly(parts, plans, is_glue):
    """Straight ways out also work backwards. What is broken on the way out does not."""
    by = {p.name: p for p in parts}
    out = {n for p in plans.values() if p["ok"] for s in p["steps"] for n in (s["part"], *s.get("with", [])) if n in by}
    broken = sorted(n for n in out if by[n].bom.get("fastener_type") == "rivet" or is_glue(n, {"bom": by[n].bom}))
    if broken:
        return note("reassembly", "unknown", f"{', '.join(broken[:3])} cannot be used again: say how the product is closed after a repair")
    return note("reassembly", "ok", "the parts go back the way they came out; how they are held meanwhile is not checked")


def engineer(cons, kind, part, done):
    """What no program can answer from the shape. done: topics settled by a declared constraint."""
    said = [x for x in (cons or {}).get("approved", []) if x["fix"] == kind and x["part"] == part]
    left = [WORDS.get(t, t) for t in TOPICS if t not in done and not any(t in x["topics"] for x in said)]
    names = ", ".join(dict.fromkeys(x["by"] for x in said))
    if left:
        return note("engineer", "unknown", f"an engineer has to confirm: {', '.join(left)}")
    return note("engineer", "ok", f"confirmed by {names or 'the constraints'}: {', '.join(WORDS.get(t, t) for t in TOPICS)}")
