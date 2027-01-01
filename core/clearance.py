"""
ServiceScope step 10 - tool and hand clearance.

A screw can be geometrically free and still be impossible to turn: the screwdriver
shaft needs a clear tube above the head, and the hand holding the handle needs room
further out. For every screw in the disassembly plans this module checks:

  SHAFT : a cylinder (the driver shaft, radius from the driver size) starting at the
          screw head and running 75 mm along the removal direction
  HAND  : a wider cylinder (the grip, radius 20 mm) starting where the shaft ends

against every part that is still in place at that moment (parts removed earlier in the
plan are ignored). Result per screw: the free gap in mm and ok / tight / blocked. A cable is
taken to bend out of the way; the result says so ("cable_in_way").
It also looks for finger room to grip a component, press a clip and pull a plug (_reach).

It works on point samples of the surfaces, so the SAME function can also measure the
clearance in a depth-camera point cloud (see core/hardware_validate.py).

Run from the servicescope folder:
  python -m core.clearance --step assemblies/output/appliance_revA.step ^
      --bom assemblies/output/bom_revA.csv --removal assemblies/output/removal_revA.json ^
      --rules rules/rules.yaml --out assemblies/output/clearance_revA.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit, prange

AXIS_NAME = {(0, 1): "+X", (0, -1): "-X", (1, 1): "+Y", (1, -1): "-Y", (2, 1): "+Z", (2, -1): "-Z"}


# ------------------------------------------------------------------ geometry helpers
def sample_surface(vertices, faces, spacing_mm2=1.0, min_n=500, max_n=40000, seed=0):
    """Random points on the triangles (about one per spacing_mm2) plus the vertices."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    if len(f) == 0:
        return v
    tri = v[f]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    total = float(area.sum())
    if total <= 0:
        return v
    n = int(np.clip(total / spacing_mm2, min_n, max_n))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(f), size=n, p=area / total)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = tri[idx, 0] + (s * (1 - r2))[:, None] * e1[idx] + (s * r2)[:, None] * e2[idx]
    return np.vstack([v, pts])


def screw_axis(vertices):
    """Return dict(axis, sign, tip, head_radius) or None when the head side is unclear.
    sign is the removal direction: from the shank towards the head."""
    v = np.asarray(vertices, float)
    size = v.max(axis=0) - v.min(axis=0)
    a = int(np.argmax(size))
    others = [k for k in range(3) if k != a]
    c = v[:, a]
    lo, hi = float(c.min()), float(c.max())
    band = 0.25 * (hi - lo)

    def radial(mask):
        pts = v[mask]
        return max(float(np.ptp(pts[:, k])) for k in others) if len(pts) else 0.0

    r_lo, r_hi = radial(c <= lo + band), radial(c >= hi - band)
    if abs(r_hi - r_lo) < 0.2:
        return None
    sign = 1 if r_hi > r_lo else -1
    end = v[c >= hi - band] if sign > 0 else v[c <= lo + band]
    tip = np.zeros(3)
    tip[a] = hi if sign > 0 else lo
    for k in others:
        tip[k] = (end[:, k].min() + end[:, k].max()) / 2
    return {"axis": a, "sign": sign, "tip": tip, "head_radius": max(r_lo, r_hi) / 2}


def tube_gap(points_by_part, tip, axis, sign, s_from, s_to, radius, ignore=(), search=80.0, kth=1):
    """Smallest free gap between a tube of `radius` around the screw axis (from s_from to
    s_to mm along the removal direction) and the given point sets.
    kth: use the k-th closest point instead of the closest one. 1 is exact (CAD surfaces);
    use about 10 for noisy sensor clouds so a few stray points are not mistaken for a wall.
    Returns (gap_mm or None when nothing is near, name of the closest part)."""
    others = [k for k in range(3) if k != axis]
    best, who = np.inf, None
    for name, P in points_by_part.items():
        if name in ignore or len(P) == 0:
            continue
        s = sign * (P[:, axis] - tip[axis])
        rho = np.hypot(P[:, others[0]] - tip[others[0]], P[:, others[1]] - tip[others[1]])
        m = (s >= s_from) & (s <= s_to) & (rho < search)
        if m.sum() >= kth:
            r = float(np.partition(rho[m], kth - 1)[kth - 1])
            if r < best:
                best, who = r, name
    if who is None:
        return None, None
    return best - radius, who


@njit(cache=True, parallel=True)
def _nearest(P, ptr, lo, hi, tip, u, s_from, s_to, skip, search):
    """For every tube axis: distance to the closest surface point and the part it belongs to.
    P[ptr[k]:ptr[k + 1]] are the points of part k, lo/hi its box, skip[n, k] leaves it out."""
    N, K = len(tip), len(ptr) - 1
    best, who = np.full(N, np.inf), np.full(N, -1, np.int64)
    for n in prange(N):
        near = search
        for k in range(K):
            if skip[n, k]:
                continue
            # box against tube: distance from the box centre to the axis, and along it
            r2, along, reach, dist2 = 0.0, 0.0, 0.0, 0.0
            for d in range(3):
                h = (hi[k, d] - lo[k, d]) / 2
                r2 += h * h
                along += (lo[k, d] + h - tip[n, d]) * u[n, d]
                reach += h * abs(u[n, d])
            if along + reach < s_from[n] or along - reach > s_to[n]:
                continue
            for d in range(3):
                x = (lo[k, d] + hi[k, d]) / 2 - tip[n, d] - along * u[n, d]
                dist2 += x * x
            if np.sqrt(dist2) - np.sqrt(r2) >= near:
                continue
            for i in range(ptr[k], ptr[k + 1]):
                x, y, z = P[i, 0] - tip[n, 0], P[i, 1] - tip[n, 1], P[i, 2] - tip[n, 2]
                s = x * u[n, 0] + y * u[n, 1] + z * u[n, 2]
                if s < s_from[n] or s > s_to[n]:
                    continue
                rho = np.sqrt(max(0.0, x * x + y * y + z * z - s * s))
                if rho < near:
                    near = rho
                    best[n], who[n] = rho, k
    return best, who


@njit(cache=True, parallel=True)
def _open_ways(P, D, off, V, F, ptr, lo, hi):
    """For every point: how many of its straight views D[n] to the outside no part cuts through."""
    out = np.zeros(len(P), np.int64)
    for n in prange(len(P)):
        for w in range(D.shape[1]):
            d0, d1, d2 = D[n, w, 0], D[n, w, 1], D[n, w, 2]
            free = True
            for k in range(len(ptr) - 1):
                if off[n, k]:
                    continue
                near, far = 1e-3, np.inf                 # the box of the part first
                for a in range(3):
                    d, p = D[n, w, a], P[n, a]
                    if abs(d) < 1e-12:
                        if p < lo[k, a] or p > hi[k, a]:
                            far = -1.0
                    else:
                        t0, t1 = (lo[k, a] - p) / d, (hi[k, a] - p) / d
                        near, far = max(near, min(t0, t1)), min(far, max(t0, t1))
                if near > far:
                    continue
                for f in range(ptr[k], ptr[k + 1]):
                    a, b, c = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
                    x0, x1, x2 = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                    y0, y1, y2 = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                    h0, h1, h2 = d1 * y2 - d2 * y1, d2 * y0 - d0 * y2, d0 * y1 - d1 * y0
                    det = x0 * h0 + x1 * h1 + x2 * h2
                    if abs(det) < 1e-12:
                        continue
                    s0, s1, s2 = P[n, 0] - a[0], P[n, 1] - a[1], P[n, 2] - a[2]
                    u = (s0 * h0 + s1 * h1 + s2 * h2) / det
                    if u < 0 or u > 1:
                        continue
                    q0, q1, q2 = s1 * x2 - s2 * x1, s2 * x0 - s0 * x2, s0 * x1 - s1 * x0
                    v = (d0 * q0 + d1 * q1 + d2 * q2) / det
                    if v < 0 or u + v > 1:
                        continue
                    if (y0 * q0 + y1 * q1 + y2 * q2) / det > 1e-3:
                        free = False
                        break
                if not free:
                    break
            out[n] += free
    return out


def _views(u):
    """Straight along u, and 8 ways each at 30 and 45 degrees to it."""
    e = np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))])
    e /= np.linalg.norm(e)
    f = np.cross(u, e)
    return np.array([u] + [np.cos(t) * u + np.sin(t) * (np.cos(a) * e + np.sin(a) * f)
                           for t in (np.pi / 6, np.pi / 4) for a in np.arange(8) * np.pi / 4])


def _out_of_sight(parts, plans, attached, cables):
    """{component: [fasteners in its plan whose head cannot be seen from outside at that moment]}. Cables are pushed aside."""
    names = list(parts)
    at, asks = {n: k for k, n in enumerate(names)}, {}
    for comp, plan in plans.items():
        for st, gone in _order(plan, parts, attached):
            if parts.get(st["part"], {}).get("category") == "fastener":
                asks.setdefault((st["part"], st["direction"], gone), []).append(comp)
    out = {c: [] for c, plan in plans.items() if plan.get("ok", True)}
    if not asks:
        return out
    verts = [np.asarray(parts[n]["verts"], float).reshape(-1, 3) for n in names]
    faces = [np.asarray(parts[n]["faces"], np.int64).reshape(-1, 3) for n in names]
    start = np.cumsum([0] + [len(v) for v in verts])
    ptr = np.cumsum([0] + [len(f) for f in faces])
    F = np.vstack([f + s for f, s in zip(faces, start)])
    lo = np.array([v.min(axis=0) if len(v) else np.full(3, np.inf) for v in verts])
    hi = np.array([v.max(axis=0) if len(v) else np.full(3, -np.inf) for v in verts])
    P, D, off, heads = [], [], np.zeros((len(asks), len(names)), np.bool_), {}
    for i, (n, way, gone) in enumerate(asks):
        if (n, way) not in heads:
            head = head_axis(parts[n], way) if parts[n].get("axis") is not None else None
            if head is None:
                k, sg = "XYZ".index(way[1]), 1.0 if way[0] == "+" else -1.0
                top, u = (lo[at[n]] + hi[at[n]]) / 2, np.eye(3)[k] * sg
                top[k] = hi[at[n], k] if sg > 0 else lo[at[n], k]
                head = top, u
            heads[n, way] = head[0] + 0.05 * head[1], _views(np.asarray(head[1], float))
        P.append(heads[n, way][0])
        D.append(heads[n, way][1])
        off[i, [at[x] for x in {n, *gone, *cables, *(a for a, h in attached.items() if h == n)} if x in at]] = True
    ways = _open_ways(np.array(P), np.array(D), off, np.vstack(verts), F, ptr, lo, hi)
    for (n, _, _), comps, free in zip(asks, asks.values(), ways):
        if not free:
            for c in comps:
                out[c].append(n)
    return {c: sorted(set(ns)) for c, ns in out.items()}


def classify_gap(gap, tight_mm):
    if gap is None:
        return "ok"
    if gap < 0:
        return "blocked"
    if gap < tight_mm:
        return "tight"
    return "ok"


# ------------------------------------------------------------------ settings
def tool_for(rules, bom):
    """Driver name, size code and shaft radius (mm) for one fastener."""
    drive = bom.get("drive") or "none"
    size = bom.get("fastener_size") or ""
    code = rules.get("tool_size", {}).get(drive, {}).get(size, "")
    C = rules["clearance"]
    dia = C["shaft_diameter_mm"].get(code, C["default_shaft_mm"])
    return rules["tools"].get(drive) or f"{drive} driver", code, dia / 2.0


# ------------------------------------------------------------------ main evaluation
_SAMPLES = {}                                          # surface points of shapes seen before


def _points(p):
    """Surface points of a part; copies of the same shape share one sample."""
    if p.get("geom") is None:
        return sample_surface(p["verts"], p["faces"])
    g, M = p["geom"], p["matrix"]
    hit = _SAMPLES.get(id(g))
    if hit is None or hit[0] is not g:
        hit = _SAMPLES[id(g)] = (g, sample_surface(g["verts"], g["faces"]))
        while len(_SAMPLES) > 2000:
            _SAMPLES.pop(next(iter(_SAMPLES)))
    return hit[1] @ M[:3, :3].T + M[:3, 3]


def head_axis(p, direction=None):
    """(centre of the screw head's top, unit vector out of the head) or None without a clear head.
    direction ("+Z"): the way a headless screw leaves; the driver comes from there."""
    if p.get("axis") is None:
        ax = screw_axis(p["verts"])
        if ax is None:
            return None
        u = np.zeros(3)
        u[ax["axis"]] = ax["sign"]
        return ax["tip"], u
    u, ways = p["axis"]
    if len(ways) != 1:
        if not direction:
            return None
        u = np.asarray(u, float)
        ways = [1 if u["XYZ".index(direction[1])] * (1 if direction[0] == "+" else -1) > 0 else -1]
    v, u = np.asarray(p["verts"], float), np.asarray(u, float) * ways[0]
    s = v @ u
    e = np.eye(3)[int(np.argmin(np.abs(u)))]
    a = np.cross(u, e)
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    end = v[s >= s.max() - 0.25 * np.ptp(s)]
    mid = lambda w: float((end @ w).min() + (end @ w).max()) / 2
    return u * float(s.max()) + a * mid(a) + b * mid(b), u


def _tubes(rows, model, cables, C):
    """Checks a straight way in for every row (name, tip, unit vector, parts already off, tool, code, radius)."""
    names, ptr, full, lo, hi = model
    L, rh, hl, n = C["shaft_length_mm"], C["hand_radius_mm"], C["hand_length_mm"], len(rows)
    at = {x: k for k, x in enumerate(names)}
    off = np.zeros((n, len(names)), np.bool_)
    for i, r in enumerate(rows):
        off[i, [at[x] for x in r[3] if x in at]] = True
    off |= np.diff(ptr) == 0
    wire = np.array([x in cables for x in names])
    tip, u = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    look = lambda skip, a, b: _nearest(full, ptr, lo, hi, tip, u, np.full(n, a), np.full(n, b), skip, 80.0)
    # a cable bends out of the way of the tool, but the user is told that it is there
    shaft, hand = look(off | wire, 0.05, float(L)), look(off | wire, float(L), float(L + hl))
    near = look(off | ~wire, 0.05, float(L)) if wire.any() else None
    out = []
    for i, (name, tip_i, u_i, removed, tool, code, r_shaft) in enumerate(rows):
        g_s, w_s = (None, None) if shaft[1][i] < 0 else (float(shaft[0][i]) - r_shaft, names[shaft[1][i]])
        g_h, w_h = (None, None) if hand[1][i] < 0 else (float(hand[0][i]) - rh, names[hand[1][i]])
        k = int(np.argmax(np.abs(u_i)))
        out.append({
            "direction": AXIS_NAME[(k, 1 if u_i[k] > 0 else -1)],
            "axis": [round(float(x), 5) for x in u_i],
            "tip": [round(float(x), 2) for x in tip_i],
            "tool": f"{tool} {code}".strip(), "shaft_radius_mm": round(r_shaft, 2),
            "shaft_gap_mm": None if g_s is None else round(g_s, 2),
            "shaft_status": classify_gap(g_s, C["tight_gap_mm"]), "shaft_limited_by": w_s,
            "hand_gap_mm": None if g_h is None else round(g_h, 2),
            "hand_status": "blocked" if (g_h is not None and g_h < 0) else "ok",
            "hand_limited_by": w_h,
            "removed_before": sorted(removed - {name}),
        })
        if near is not None and near[1][i] >= 0 and near[0][i] < r_shaft:
            out[-1]["cable_in_way"] = names[near[1][i]]
    return out


def _is_ok(r):
    return r["shaft_status"] == "ok" and r["hand_status"] == "ok"


def _order(plan, parts, attached):
    """Yields (step, parts that are off or left behind when the step begins)."""
    gone = set()
    carried = {}
    for a, h in attached.items():
        carried.setdefault(h, set()).add(a)
    for st in plan["steps"] if plan.get("ok", True) else []:
        yield st, frozenset(gone)
        if st.get("module"):                           # opened on the bench: everything else stays behind
            inside = set(st["module"])
            gone |= {n for n in parts if n not in inside and attached.get(n) not in inside}
        else:
            for n in (st["part"], *st.get("with", [])):
                gone |= {n} | carried.get(n, set())


def evaluate_clearance(parts, removal, rules, points=None, only=None):
    """
    parts   : {name: {"verts": array, "faces": array, "category": str, "bom": dict,
                      "geom", "matrix": optional shared shape and its position,
                      "axis": optional (unit vector, [ways out]) from core.removal.screw_axis}}
    removal : the removal json ({"plans":..., "attached":...})
    points  : optional {name: point array}; sampled from the meshes when omitted
    only: "tools" (room at the screws) or "hands" (room around the components), for trying other settings
    Returns {"settings", "fasteners": {name: {...}}, "by_component", "unchecked", "reach", "summary"}.
    A plan has other parts off by the time it reaches a screw than the next plan. "fasteners" holds the
    worst case of all plans, "by_component" what differs from it for one component.
    "opening" is the room for the hand around each component (hand_room).
    "reach" lists where fingers do not fit: {component: [{what, part, near}]}.
    """
    C, attached = rules["clearance"], removal.get("attached", {})
    cables = {n for n, p in parts.items() if (p.get("bom") or {}).get("fastener_type") == "cable"}
    uses = {}                                          # {screw: [(component, parts off, direction)]}
    for comp, plan in removal["plans"].items():
        for st, gone in _order(plan, parts, attached):
            if parts.get(st["part"], {}).get("category") == "fastener":
                uses.setdefault(st["part"], []).append((comp, gone, st["direction"]))

    row, unchecked = {}, []
    for name, seen in sorted(uses.items()):
        bom = parts[name].get("bom", {})
        if bom.get("fastener_type") not in ("screw", None, ""):
            continue                                   # clips are checked in _reach(); rivets are drilled out
        ax = head_axis(parts[name], seen[0][2])
        if ax is None:
            unchecked.append(name)
            continue
        always = set.intersection(*(set(g) for _, g, _ in seen)) | {a for a, h in attached.items() if h == name} | {name}
        row[name] = (name, ax[0], ax[1], always, *tool_for(rules, bom))

    names = list(parts)
    P = [np.asarray(points[n], float) if points else _points(parts[n]) for n in names]
    model = None
    if names and sum(map(len, P)):
        model = (names, np.cumsum([0] + [len(p) for p in P]), np.vstack([p.reshape(-1, 3) for p in P]),
                 np.array([p.min(axis=0) if len(p) else np.full(3, np.inf) for p in P]),
                 np.array([p.max(axis=0) if len(p) else np.full(3, np.inf) for p in P]))
    out, by_component = {}, {}
    if row and only != "hands":
        rows = list(row.values())
        out = {r[0]: res for r, res in zip(rows, _tubes(rows, model, cables, C))}
        # with more parts off there is only more room: look again just where something was in the way
        again = {}
        for n, r in out.items():
            if not _is_ok(r) or r.get("cable_in_way"):
                for comp, gone, _ in uses[n]:
                    more = frozenset(row[n][3] | gone)
                    if more != row[n][3]:
                        again.setdefault((n, more), []).append(comp)
        if again:
            keys = list(again)
            res = _tubes([(*row[n][:3], set(off), *row[n][4:]) for n, off in keys], model, cables, C)
            per = {}
            for (n, off), r in zip(keys, res):
                for comp in again[n, off]:
                    per.setdefault(n, {})[comp] = r
            far = lambda x: np.inf if x is None else x
            bad = lambda r: (("blocked", "tight", "ok").index(r["shaft_status"]), r["hand_status"] != "blocked",
                             far(r["shaft_gap_mm"]), far(r["hand_gap_mm"]))
            for n, found in per.items():
                every = {comp: found.get(comp, out[n]) for comp, _, _ in uses[n]}
                out[n] = min(every.values(), key=bad)
                for comp, r in every.items():
                    if r is not out[n]:
                        by_component.setdefault(comp, {})[n] = r
    summary = {
        "checked": len(out),
        "shaft_blocked": sum(1 for v in out.values() if v["shaft_status"] == "blocked"),
        "shaft_tight": sum(1 for v in out.values() if v["shaft_status"] == "tight"),
        "hand_blocked": sum(1 for v in out.values() if v["hand_status"] == "blocked"),
    }
    return {"settings": C, "fasteners": out, "by_component": by_component, "unchecked": unchecked,
            "reach": _reach(parts, removal["plans"], attached, cables, model, C) if model and not only else {}, "summary": summary,
            "opening": _openings(parts, removal["plans"], attached, cables, model, rules["ergonomics"]) if model and only != "tools" else {},
            "out_of_sight": _out_of_sight(parts, removal["plans"], attached, cables) if points is None and not only else {}}


def for_component(clearance, name):
    """{screw: result} as the plan of this component meets them."""
    return {**clearance["fasteners"], **clearance.get("by_component", {}).get(name, {})}


# ------------------------------------------------------------------ hands
def _reach(parts, plans, attached, cables, model, C):
    """Where fingers do not fit: beside a component that has to be gripped, above a clip that has to be
    pressed, above a plug that has to be pulled. The finger sizes are team assumptions, so these are
    findings to check by hand and cost no points."""
    names, ptr, full, _, _ = model
    P = {n: full[ptr[k]:ptr[k + 1]] for k, n in enumerate(names)}
    lo = {n: p.min(axis=0) for n, p in P.items() if len(p)}
    hi = {n: p.max(axis=0) for n, p in P.items() if len(p)}
    finger, beside, deep, up = C["finger_radius_mm"], C["grip_gap_mm"], C["grip_depth_mm"], C["shaft_length_mm"]
    out, memo = {}, {}

    def inside(a, b, skip):
        """A part with material in the box a..b, or None."""
        for n in lo:
            if n in skip or n in cables or np.any(lo[n] > b) or np.any(hi[n] < a):
                continue
            if np.any(np.all((P[n] > a) & (P[n] < b), axis=1)):
                return n
        return None

    def above(point, k, sg, skip, host=None):
        """A part that keeps a finger from reaching the point along the way out, or None. The finger may
        come down beside the point, as long as it still covers it. host: the part a plug sits in. It is
        over the plug by nature, but a finger that comes down beside the plug does hit it."""
        o = [x for x in range(3) if x != k]
        near = []
        for n in lo:
            if n in skip or n in cables or any(lo[n][x] > point[x] + 2 * finger or hi[n][x] < point[x] - 2 * finger for x in o):
                continue
            s = sg * (P[n][:, k] - point[k])
            q = P[n][(s > 0.5) & (s < up)][:, o] - point[o]
            if len(q):
                near.append((n, q))
        first = None
        for r, turn in [(0, 0), *((0.9 * finger, t) for t in np.arange(8) * np.pi / 4)]:
            at = r * np.array([np.cos(turn), np.sin(turn)])
            hit = next((n for n, q in near if (r or n != host) and np.any(np.hypot(*(q - at).T) < finger)), None)
            if hit is None:
                return None
            first = first or hit
        return first

    def grip(name, k, sg, skip):
        """A part that keeps the fingers from two opposite sides, or None when one pair of sides is free."""
        a, b = lo[name], hi[name]
        top, tall = (b[k] if sg > 0 else a[k]), min(deep, b[k] - a[k])
        near = None
        for o in [x for x in range(3) if x != k]:
            q = 3 - k - o
            wide = min(finger, (b[q] - a[q]) / 2)
            found = None
            for side in (1, -1):
                x, y = np.empty(3), np.empty(3)
                x[k], y[k] = sorted((top - sg * tall, top + sg * up))
                x[q], y[q] = (a[q] + b[q]) / 2 - wide, (a[q] + b[q]) / 2 + wide
                face = b[o] if side > 0 else a[o]
                x[o], y[o] = sorted((face + side * 0.2, face + side * beside))
                found = found or inside(x, y, skip)
            if not found:
                return None
            near = near or found
        return near

    for comp, plan in plans.items():
        steps = list(_order(plan, parts, attached))
        for i, (st, gone) in enumerate(steps):
            n = st["part"]
            if n not in lo or st.get("module"):
                continue
            k, sg = "XYZ".index(st["direction"][1]), 1 if st["direction"][0] == "+" else -1
            own = {n, *st.get("with", [])} | {a for a, h in attached.items() if h == n}
            todo = []
            if parts[n]["bom"].get("fastener_type") in ("clip", "snap") and parts[n]["category"] == "fastener":
                todo.append(("clip", n, own))
            if parts[n]["bom"].get("fastener_type") == "plug" and parts[n]["category"] == "fastener":
                todo.append(("plug", n, own))
            todo += [("plug", c, (own | {c}) - {n}) for c in st.get("unplug", []) if c in lo]
            if i == len(steps) - 1 and n not in cables:
                todo.append(("grip", n, own))
            for what, other, skip in todo:
                key = (what, n, other, gone)
                if key not in memo:
                    skip = skip | gone
                    if what == "grip":
                        memo[key] = grip(n, k, sg, skip)
                    else:                              # a plug sits where the cable meets the part
                        a, b = (lo[n], hi[n]) if other == n else (np.maximum(lo[n], lo[other]), np.minimum(hi[n], hi[other]))
                        point = (a + b) / 2
                        point[k] = max(a[k], b[k]) if sg > 0 else min(a[k], b[k])
                        memo[key] = above(point, k, sg, skip, n)
                if memo[key]:
                    out.setdefault(comp, []).append({"what": what, "part": other, "near": memo[key]})
    return out


@njit(cache=True, parallel=True)
def _narrowest(at, Q, need):
    """For every centre: the point that leaves the smallest share of the width it asks for."""
    share, which = np.full(len(at), np.inf), np.full(len(at), -1, np.int64)
    for i in prange(len(at)):
        for j in range(len(Q)):
            x, y = Q[j, 0] - at[i, 0], Q[j, 1] - at[i, 1]
            s = 4 * (x * x + y * y) / (need[j] * need[j])
            if s < share[i]:
                share[i], which[i] = s, j
    return np.sqrt(share), which


def hand_room(box, k, sign, obstacles, R):
    """Room for a hand that reaches for a part along its way out. An opening should be at least as wide as the reach is
    deep, up to the width that lets an arm through (MIL-STD-1472F, figure 39: two-hand and arm openings).
    box: [low, high] of the part, k and sign: axis and direction out, obstacles: [(name, points)] that stay.
    Returns {share of the needed width that is there, 1 = enough, free_mm, needed_mm, near}. The round opening may be
    centred anywhere over the part; the best place counts."""
    o = [x for x in range(3) if x != k]
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    top, arm = (hi[k] if sign > 0 else lo[k]), R["arm_opening_mm"]
    at = np.stack(np.meshgrid(*(np.linspace(lo[x], hi[x], 11) for x in o)), axis=-1).reshape(-1, 2)
    Q, need, owner = [], [], []
    for name, P in obstacles:
        s = sign * (P[:, k] - top)
        q = P[:, o]
        m = (s > 1.0) & np.all((q > lo[o] - arm / 2) & (q < hi[o] + arm / 2), axis=1)
        if m.any():
            Q.append(q[m])
            need.append(np.minimum(s[m] * R["width_per_depth"], arm))
            owner += [name] * int(m.sum())
    free = {"share": 1.0, "free_mm": None, "needed_mm": None, "near": None}
    if not Q:
        return free
    need = np.concatenate(need)
    share, which = _narrowest(at, np.ascontiguousarray(np.vstack(Q)), need)
    i = int(np.argmax(share))
    if share[i] >= 1:
        return free
    j = which[i]
    return {"share": round(float(share[i]), 3), "free_mm": round(float(share[i] * need[j]), 1), "needed_mm": round(float(need[j]), 1), "near": owner[j]}


def _openings(parts, plans, attached, cables, model, R):
    """{component: hand_room} at the moment it is taken out."""
    names, ptr, full, low, high = model
    P = {n: full[ptr[i]:ptr[i + 1]] for i, n in enumerate(names)}
    out, arm = {}, R["arm_opening_mm"] / 2
    for comp, plan in plans.items():
        steps = list(_order(plan, parts, attached))
        if not steps or not len(P.get(comp, ())):
            continue
        st, gone = steps[-1]
        skip = gone | cables | {comp, *st.get("with", []), *st.get("unit", [])} | {a for a, h in attached.items() if h == comp}
        k, up = "XYZ".index(st["direction"][1]), st["direction"][0] == "+"
        a, b = P[comp].min(axis=0), P[comp].max(axis=0)
        beside = np.all([(high[:, x] > a[x] - arm) & (low[:, x] < b[x] + arm) for x in range(3) if x != k], axis=0)
        rises = high[:, k] > b[k] + 1 if up else low[:, k] < a[k] - 1
        out[comp] = hand_room([a, b], k, 1 if up else -1, [(names[i], P[names[i]]) for i in np.flatnonzero(beside & rises)
                                                          if names[i] not in skip], R)
    return out


def part_data(parts):
    """The first input of evaluate_clearance() from loaded parts."""
    from core.removal import is_screw, screw_axis as true_axis
    return {p.name: {"verts": p.mesh.vertices, "faces": p.mesh.faces, "category": p.category, "bom": p.bom,
                     "geom": p.geom, "matrix": p.matrix,
                     "axis": true_axis(p) if is_screw(p) else None} for p in parts}


def print_report(res):
    s = res["summary"]
    print(f"\nTOOL AND HAND CLEARANCE: {s['checked']} screws checked")
    print(f"  shaft blocked: {s['shaft_blocked']}   shaft tight (< {res['settings']['tight_gap_mm']} mm): "
          f"{s['shaft_tight']}   hand blocked: {s['hand_blocked']}")
    bad = {n: v for n, v in res["fasteners"].items()
           if v["shaft_status"] != "ok" or v["hand_status"] != "ok"}
    if not bad:
        print("  every screw has a clear tube for the driver and room for the hand.")
    for n, v in bad.items():
        print(f"  {n:<18} {v['direction']}  tool {v['tool']}: shaft {v['shaft_status']}"
              f" (gap {v['shaft_gap_mm']} mm, near {v['shaft_limited_by']}),"
              f" hand {v['hand_status']} (gap {v['hand_gap_mm']} mm, near {v['hand_limited_by']})")
    gaps = [v["shaft_gap_mm"] for v in res["fasteners"].values() if v["shaft_gap_mm"] is not None]
    if gaps:
        print(f"  smallest shaft gap anywhere: {min(gaps):.1f} mm")


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    import yaml

    ap = argparse.ArgumentParser(description="Tool and hand clearance for every screw")
    ap.add_argument("--step", required=True)
    ap.add_argument("--bom", required=True)
    ap.add_argument("--removal", required=True)
    ap.add_argument("--rules", default="rules/rules.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from core.loader import load_assembly      # needs cadquery, imported only here

    loaded, _ = load_assembly(args.step, args.bom)
    parts = part_data(loaded)
    removal = json.loads(Path(args.removal).read_text(encoding="utf-8"))
    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    res = evaluate_clearance(parts, removal, rules)
    print_report(res)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nClearance written to {args.out}")
