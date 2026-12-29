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
    return rules["tools"].get(drive, "hands / pry tool"), code, dia / 2.0


# ------------------------------------------------------------------ main evaluation
def evaluate_clearance(parts, removal, rules, points=None):
    """
    parts   : {name: {"verts": array, "faces": array, "category": str, "bom": dict}}
    removal : the removal json ({"plans":..., "attached":...})
    points  : optional {name: point array}; sampled from the meshes when omitted
    Returns {"settings": ..., "fasteners": {name: {...}}, "summary": {...}}
    """
    C = rules["clearance"]
    pts = points or {n: sample_surface(p["verts"], p["faces"]) for n, p in parts.items()}
    attached = removal.get("attached", {})

    # blockers of every fastener (effective blockers, identical in every plan)
    blockers = {}
    for plan in removal["plans"].values():
        for st in plan.get("steps", []):
            if parts.get(st["part"], {}).get("category") == "fastener":
                blockers.setdefault(st["part"], list(st.get("was_blocked_by", [])))

    out = {}
    for name, blk in sorted(blockers.items()):
        ax = screw_axis(parts[name]["verts"])
        bom = parts[name].get("bom", {})
        if ax is None or (bom.get("fastener_type") not in ("screw", None, "")):
            continue                                   # clips, rivets, headless pins: not checked
        removed = set(blk) | {a for a, h in attached.items() if h in blk} | {name}
        tool, code, r_shaft = tool_for(rules, bom)
        L, rh, hl = C["shaft_length_mm"], C["hand_radius_mm"], C["hand_length_mm"]
        g_s, w_s = tube_gap(pts, ax["tip"], ax["axis"], ax["sign"], 0.05, L, r_shaft, removed)
        g_h, w_h = tube_gap(pts, ax["tip"], ax["axis"], ax["sign"], L, L + hl, rh, removed)
        out[name] = {
            "direction": AXIS_NAME[(ax["axis"], ax["sign"])],
            "tip": [round(float(x), 2) for x in ax["tip"]],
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
    parts = {p.name: {"verts": p.mesh.vertices, "faces": p.mesh.faces,
                      "category": p.category, "bom": p.bom} for p in loaded}
    removal = json.loads(Path(args.removal).read_text(encoding="utf-8"))
    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    res = evaluate_clearance(parts, removal, rules)
    print_report(res)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nClearance written to {args.out}")
