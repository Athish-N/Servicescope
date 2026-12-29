"""
ServiceScope step 4a - removal directions and disassembly order.

For every movable part and each of the 6 axis directions (+X -X +Y -Y +Z -Z) the
part is slid away in small steps and checked against every other part with FCL.
Parts it would hit are its "blockers" for that direction (the blocking matrix).
core/planner.py then turns the matrix into an ordered list of removal steps.

Run from the servicescope folder:
  python -m core.removal assemblies/output/appliance_revA.step \
         --bom assemblies/output/bom_revA.csv --target BATTERY \
         --truth assemblies/output/ground_truth_revA.json \
         --json assemblies/output/removal_revA.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.collide import Body, inset
from core.loader import load_assembly
from core.contacts import build_contact_graph
from core.planner import Planner, AXES

DIR_NAME = {v: k for k, v in AXES.items()}
MESH_TOL_MM = 0.1           # default tessellation tolerance (see loader.to_mesh)
PRESS_FIT_MM = 0.5          # overlaps up to this are treated as a tight fit, and reported
TRAVELS_WITH_HOST = ("adhesive", "soldered")


def is_screw(part):
    return part.category == "fastener" and part.bom.get("fastener_type") == "screw"


def screw_directions(part):
    """A screw only comes out along its own axis, towards the head (the wider end)."""
    a = int(np.argmax(part.size))
    v = part.mesh.vertices
    c = v[:, a]
    lo, hi = float(c.min()), float(c.max())
    band = 0.25 * (hi - lo)
    others = [k for k in range(3) if k != a]

    def radial(mask):
        pts = v[mask]
        return max(float(np.ptp(pts[:, k])) for k in others) if len(pts) else 0.0

    r_lo, r_hi = radial(c <= lo + band), radial(c >= hi - band)
    if abs(r_hi - r_lo) < 0.2:                       # no visible head: allow both ways
        return [DIR_NAME[(a, 1)], DIR_NAME[(a, -1)]]
    return [DIR_NAME[(a, 1 if r_hi > r_lo else -1)]]


def build_blocking_matrix(parts, fixed, attached, verbose=True, tol=MESH_TOL_MM, notes=None):
    """matrix[part][direction] = sorted list of parts that block that move.

    Curved surfaces are approximated by flat triangles that are off by up to `tol`, so a round
    part in a round hole would seem to collide. The moving part is therefore inset by slightly
    more than that error. notes (a list) receives every tight-fit assumption that was made."""
    solid = {p.name: Body(p.mesh) for p in parts}
    matrix = {}
    movable = [p for p in parts if p.name not in fixed and p.name not in attached]
    for k, p in enumerate(movable, 1):
        if verbose:
            print(f"  [{k}/{len(movable)}] {p.name}", flush=True)
        body = Body(inset(p.mesh, tol + 0.05))
        loose = None                       # built only when a real overlap is found
        use, overlaps = {}, {}             # per other part: which body to move, starts inside it?
        pb = p.bounds
        dirs = screw_directions(p) if is_screw(p) else list(AXES)
        matrix[p.name] = {}
        for dname in dirs:
            ax, sg = AXES[dname]
            others = [i for i in range(3) if i != ax]
            ext_p = float(pb[1][ax] - pb[0][ax])
            blockers = []
            for q in parts:
                if q.name == p.name:
                    continue
                qb = q.bounds
                # must overlap sideways, otherwise it is never in the way
                if any(pb[0][i] >= qb[1][i] - 1e-6 or qb[0][i] >= pb[1][i] - 1e-6
                       for i in others):
                    continue
                if sg > 0:
                    s_lo, s_hi = max(0.0, qb[0][ax] - pb[1][ax]), qb[1][ax] - pb[0][ax]
                else:
                    s_lo, s_hi = max(0.0, pb[0][ax] - qb[1][ax]), pb[1][ax] - qb[0][ax]
                if s_hi <= 1e-6:
                    continue                                   # q is behind the move
                if q.name not in use:
                    use[q.name], overlaps[q.name] = body, body.hits(solid[q.name])
                    if overlaps[q.name] and p.category != "fastener" and q.category != "fastener":
                        loose = loose or Body(inset(p.mesh, PRESS_FIT_MM))
                        if not loose.hits(solid[q.name]):
                            use[q.name], overlaps[q.name] = loose, False
                            if notes is not None:
                                notes.append(f"{p.name} and {q.name} overlap by up to {PRESS_FIT_MM} mm "
                                             "in the CAD file; treated as a tight fit")
                # if the parts really overlap (screw in a wall), ignore the part of the move
                # that is just pulling out of that overlap
                start = max(s_lo, ext_p + 0.05) if overlaps[q.name] else s_lo
                if start > s_hi:
                    continue
                ext_q = float(qb[1][ax] - qb[0][ax])
                step = float(np.clip(0.25 * min(ext_p, ext_q), 0.25, 2.0))
                shift = np.zeros(3)
                for s in np.arange(start, s_hi + 1e-9, step):
                    shift[ax] = sg * s
                    if use[q.name].hits(solid[q.name], shift):
                        blockers.append(q.name)
                        break
            matrix[p.name][dname] = sorted(blockers)
    return matrix


def find_attached(parts, G):
    """Glued parts (labels, pads, feet) and soldered parts travel with what they are fixed to."""
    by_name = {p.name: p for p in parts}
    attached = {}
    for p in parts:
        if p.bom.get("fastener_type") not in TRAVELS_WITH_HOST:
            continue
        cands = [n for n in G.neighbors(p.name)
                 if G.nodes[n]["category"] != "fastener"
                 and by_name[n].bom.get("fastener_type") not in TRAVELS_WITH_HOST]
        if cands:
            attached[p.name] = max(cands, key=lambda n: by_name[n].volume)
    return attached


def find_locking(parts, G):
    """locking[part] = fasteners that hold it."""
    fasteners = [n for n, d in G.nodes(data=True) if d["category"] == "fastener"]
    return {p.name: [f for f in fasteners if p.name in G.nodes[f].get("fastens", [])]
            for p in parts if p.category != "fastener"}


def print_plan(res):
    print(f"\nDisassembly sequence to remove {res['target']}:")
    if not res["ok"]:
        print("  FAILED:", res["error"])
        return
    for s in res["steps"]:
        extra = f"  (takes {', '.join(s['with'])} with it)" if s["with"] else ""
        print(f"  {s['n']:>2}. remove {s['part']:<17} {s['direction']}{extra}")
    print(f"  -> {len(res['steps'])} steps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Blocking matrix and disassembly order")
    ap.add_argument("step")
    ap.add_argument("--bom", default=None)
    ap.add_argument("--target", default=None, help="part to print a full sequence for")
    ap.add_argument("--fixed", default=None, help="fixed base part (default: largest part)")
    ap.add_argument("--truth", default=None, help="ground_truth json to compare with")
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    parts, report = load_assembly(args.step, args.bom)
    by_name = {p.name: p for p in parts}
    G = build_contact_graph(parts, tol=args.tol)

    fixed = {args.fixed} if args.fixed else {max(parts, key=lambda p: p.volume).name}
    attached = find_attached(parts, G)
    # Parts stuck to the fixed housing (feet, labels on the case) are not carried away with it:
    # they are peeled off as their own step when they hide something (e.g. a screw under a foot).
    attached = {a: h for a, h in attached.items() if h not in fixed}
    locking = find_locking(parts, G)
    print(f"\nFixed base: {sorted(fixed)}")
    print(f"Attached (leave with their host): {attached}")
    print("\nBuilding blocking matrix (6 directions per part)...")
    matrix = build_blocking_matrix(parts, fixed, set(attached))

    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    planner = Planner(matrix, fixed, attached, locking, centers)

    components = [p.name for p in parts if p.category == "component"]
    target = args.target or ("BATTERY" if "BATTERY" in by_name else (components[0] if components else None))

    print("\nSteps needed to remove each component:")
    plans = {}
    for name in components:
        res = planner.plan(name)
        plans[name] = res
        n_fast = sum(1 for s in res["steps"] if by_name[s["part"]].category == "fastener")
        status = f"{len(res['steps']):>3} steps ({n_fast} fasteners)" if res["ok"] else f"FAILED: {res['error']}"
        print(f"  {name:<12} {status}")

    if target:
        res = plans.get(target) or planner.plan(target)
        print_plan(res)
        if target in matrix:
            print(f"\nFree directions for {target} with everything in place:")
            for d, bl in matrix[target].items():
                print(f"  {d}: " + ("FREE" if not bl else "blocked by " + ", ".join(bl)))

    if args.truth:
        truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
        t = truth["target"]
        expected = set(truth["direct_blockers_plus_z"])
        found = set(matrix.get(t, {}).get("+Z", []))
        hit = expected & found
        print(f"\nValidation against hand-derived blockers for {t} along +Z:")
        print(f"  expected: {sorted(expected)}")
        print(f"  found   : {sorted(found)}")
        print(f"  recall = {len(hit)}/{len(expected)}   "
              f"missing = {sorted(expected - found)}   extra = {sorted(found - expected)}")

    if args.json:
        out = {"fixed": sorted(fixed), "attached": attached, "matrix": matrix,
               "plans": plans}
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWritten to {args.json}")
