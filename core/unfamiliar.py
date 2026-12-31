"""
What is probably missing or drawn too simply in a CAD file the tool has not seen before:

  empty_holes()   screw-size holes that line up in two touching parts, with nothing in them
  closed_in()     components inside a housing that is drawn as one closed solid
  why_no_score()  the reasons for "no score" in a few sentences
"""
import numpy as np

SCREW_RADIUS = (0.6, 6.0)          # mm: holes for M1.6 to M10
OFF_AXIS_MM = 0.35


def _holes(part):
    """[(point on the axis, axis, radius, from, to)] of round holes in the coordinates of the assembly."""
    if part.geom is None:
        return []
    c = part.geom["surf"]["cyl"]
    c = c[(c[:, 9] == 1) & (c[:, 0] >= SCREW_RADIUS[0]) & (c[:, 0] <= SCREW_RADIUS[1]) & (c[:, 8] > 0.5)]
    M, found = part.matrix, []
    lo, hi = part.bounds
    for r, *u, x, y, z, area, length, _ in c:
        u = M[:3, :3] @ np.array(u)
        u /= np.linalg.norm(u)
        if u[np.argmax(np.abs(u))] < 0:
            u = -u
        p = M[:3, :3] @ np.array([x, y, z]) + M[:3, 3]
        p = p - u * ((p - part.bounds.mean(0)) @ u)
        same = next((h for h in found if abs(h[2] - r) < 0.05 and h[1] @ u > 0.9999 and np.linalg.norm(np.cross(p - h[0], u)) < 0.05), None)
        if same:                                       # one hole is often drawn as two half cylinders
            same[3] += area
        else:
            found.append([p, u, r, area, length])
    return [(p, u, r) for p, u, r, area, length in found if area > 0.8 * 2 * np.pi * r * length and np.all(p > lo - 50) and np.all(p < hi + 50)]


def empty_holes(parts, G):
    """{(part, part): the screw holes that line up in both and are empty, one key per axis}. Pairs with one such hole are left out:
    a single one is as often a hole for a wire or a pin."""
    holes = {p.name: _holes(p) for p in parts}
    solid = [p for p in parts if p.category in ("structure", "component")]
    by, out = {p.name: p for p in parts}, {}
    boxes = np.array([p.bounds for p in parts])
    for p in solid:
        for q in sorted(G.neighbors(p.name)):
            if q <= p.name or by[q].category not in ("structure", "component"):
                continue
            n = set()
            for a, u, r in holes[p.name]:
                for b, v, s in holes[q]:
                    if abs(u @ v) < 0.9995 or not 0.5 < r / s < 2 or np.linalg.norm(np.cross(b - a, u)) > OFF_AXIS_MM:
                        continue
                    k = int(np.argmax(np.abs(u)))      # where the two parts meet along the hole
                    A, B = by[p.name].bounds[:, k], by[q].bounds[:, k]
                    z = (max(A[0], B[0]) + min(A[1], B[1])) / 2
                    at = a + u * ((z - a[k]) / u[k])
                    inside = np.flatnonzero(np.all((boxes[:, 0] <= at + 0.1) & (boxes[:, 1] >= at - 0.1), axis=1))
                    mine = [i for i in inside if parts[i].name not in (p.name, q) and np.ptp(boxes[i], axis=0).min() < 6 * max(r, s) + 2]
                    if not mine:
                        n.add((k, *np.round(a - u * (a[k] / u[k])).astype(int).tolist()))
                    break
            if len(n) >= 2:
                out[tuple(sorted((p.name, q)))] = n
    return out


def closed_in(matrix, plans, structure):
    """{component without a plan: the one part that blocks it on all six sides}, also through the parts it is locked to."""
    def shell(n):
        ways = matrix.get(n) or {}
        every = set.intersection(*(set(q) for q in ways.values())) if len(ways) == 6 else set()
        return next(iter(sorted(every & structure)), None)
    out = {}
    for n, plan in plans.items():
        if plan["ok"]:
            continue
        s = shell(n)
        if not s:                                      # a part held by parts that cannot get out either
            found = [x for x in (shell(m) for m in plan.get("group", [])) if x]
            s = max(sorted(set(found)), key=found.count) if found else None
        if s:
            out[n] = s
    return out


def _few(names, n=3):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def why_no_score(parts, shells, unreadable):
    """parts: {component: {status}}, shells: see closed_in(), unreadable: names of parts without geometry."""
    stuck = [n for n, p in parts.items() if p["status"] != "scored"]
    if not stuck and not unreadable:
        return None
    say = []
    if stuck:
        say.append(f"{len(stuck)} of {len(parts)} components have no way out in this file")
        inside = [n for n in stuck if n in shells]
        if inside:
            who = sorted({shells[n] for n in inside}, key=lambda s: -sum(shells[n] == s for n in inside))
            say.append(f"{len(inside)} of them sit in {len(who)} housing{'s' * (len(who) > 1)} drawn as one closed solid ({_few(who)}): draw the halves as separate parts")
        rest = len(stuck) - len(inside)
        if rest:
            say.append(f"{rest} {'is' if rest == 1 else 'are'} locked in by several parts at once: check part types and the base part")
    if unreadable:
        names = list(dict.fromkeys(unreadable))
        say.append(f"{len(unreadable)} parts have no readable shape ({_few(names)}): export the file again with them visible")
    return ". ".join(say)
