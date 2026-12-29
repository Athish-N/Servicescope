"""
ServiceScope step 10 - tool and hand clearance.

A screw can be geometrically free and still be impossible to turn: the screwdriver
shaft needs a clear tube above the head, and the hand holding the handle needs room
further out. For every screw in the disassembly plans this module checks:

  SHAFT : a cylinder (the driver shaft, radius from the driver size) starting at the
          screw head and running 75 mm along the removal direction
  HAND  : a wider cylinder (the grip, radius 20 mm) starting where the shaft ends

against every part that is still in place at that moment (parts removed earlier in the
plan are ignored). Result per screw: the free gap in mm and ok / tight / blocked.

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


def head_axis(p):
    """(centre of the screw head's top, unit vector out of the head) or None without a clear head."""
    if p.get("axis") is None:
        ax = screw_axis(p["verts"])
        if ax is None:
            return None
        u = np.zeros(3)
        u[ax["axis"]] = ax["sign"]
        return ax["tip"], u
    u, ways = p["axis"]
    if len(ways) != 1:
        return None
    v, u = np.asarray(p["verts"], float), np.asarray(u, float) * ways[0]
    s = v @ u
    e = np.eye(3)[int(np.argmin(np.abs(u)))]
    a = np.cross(u, e)
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    end = v[s >= s.max() - 0.25 * np.ptp(s)]
    mid = lambda w: float((end @ w).min() + (end @ w).max()) / 2
    return u * float(s.max()) + a * mid(a) + b * mid(b), u


def evaluate_clearance(parts, removal, rules, points=None):
    """
    parts   : {name: {"verts": array, "faces": array, "category": str, "bom": dict,
                      "geom", "matrix": optional shared shape and its position,
                      "axis": optional (unit vector, [ways out]) from core.removal.screw_axis}}
    removal : the removal json ({"plans":..., "attached":...})
    points  : optional {name: point array}; sampled from the meshes when omitted
    Returns {"settings": ..., "fasteners": {name: {...}}, "summary": {...}}
    """
    C = rules["clearance"]
    attached = removal.get("attached", {})

    # blockers of every fastener (effective blockers, identical in every plan)
    blockers = {}
    for plan in removal["plans"].values():
        away = []                                      # parts left behind when a module is on the bench
        for st in plan.get("steps", []):
            if st.get("module"):
                inside = set(st["module"])
                away = [n for n in parts if n not in inside and attached.get(n) not in inside]
            if parts.get(st["part"], {}).get("category") == "fastener":
                blockers.setdefault(st["part"], list(st.get("was_blocked_by", [])) + away)

    rows = []
    for name, blk in sorted(blockers.items()):
        bom = parts[name].get("bom", {})
        ax = head_axis(parts[name])
        if ax is None or (bom.get("fastener_type") not in ("screw", None, "")):
            continue                                   # clips, rivets, headless pins: not checked
        removed = set(blk) | {a for a, h in attached.items() if h in blk} | {name}
        rows.append((name, ax[0], ax[1], removed, *tool_for(rules, bom)))

    out = {}
    if rows:
        L, rh, hl = C["shaft_length_mm"], C["hand_radius_mm"], C["hand_length_mm"]
        names = list(parts)
        at = {n: k for k, n in enumerate(names)}
        P = [np.asarray(points[n], float) if points else _points(parts[n]) for n in names]
        lo = np.array([p.min(axis=0) if len(p) else np.full(3, np.inf) for p in P])
        hi = np.array([p.max(axis=0) if len(p) else np.full(3, np.inf) for p in P])
        ptr = np.cumsum([0] + [len(p) for p in P])
        skip = np.zeros((len(rows), len(names)), np.bool_)
        for n, r in enumerate(rows):
            skip[n, [at[x] for x in r[3] if x in at]] = True
        # a cable bends out of the way of the tool, as it does for parts that are taken out
        skip |= np.array([(parts[n].get("bom") or {}).get("fastener_type") == "cable" for n in names])
        skip |= np.array([len(p) == 0 for p in P])
        tip, u = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        full, n = np.vstack(P), len(rows)
        shaft = _nearest(full, ptr, lo, hi, tip, u, np.full(n, 0.05), np.full(n, float(L)), skip, 80.0)
        hand = _nearest(full, ptr, lo, hi, tip, u, np.full(n, float(L)), np.full(n, float(L + hl)), skip, 80.0)
        for i, (name, tip_i, u_i, removed, tool, code, r_shaft) in enumerate(rows):
            g_s, w_s = (None, None) if shaft[1][i] < 0 else (float(shaft[0][i]) - r_shaft, names[shaft[1][i]])
            g_h, w_h = (None, None) if hand[1][i] < 0 else (float(hand[0][i]) - rh, names[hand[1][i]])
            k = int(np.argmax(np.abs(u_i)))
            out[name] = {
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
            }
    summary = {
        "checked": len(out),
        "shaft_blocked": sum(1 for v in out.values() if v["shaft_status"] == "blocked"),
        "shaft_tight": sum(1 for v in out.values() if v["shaft_status"] == "tight"),
        "hand_blocked": sum(1 for v in out.values() if v["hand_status"] == "blocked"),
    }
    return {"settings": C, "fasteners": out, "summary": summary}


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
