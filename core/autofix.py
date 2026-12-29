"""
Auto-fix: try moving each blocking part, re-run the analysis, rank the moves by score gain.

  python -m core.autofix assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv
"""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh.collision
import yaml

from core import ai_classify
from core.collide import inset
from core.clearance import evaluate_clearance, part_data
from core.contacts import build_contact_graph, graph_to_dict
from core.units import load_for_bom
from core.removal import build_blocking_matrix, find_attached, find_locking, find_plugged, plan_all, soldered_to, stays_with
from core.scoring import _read_service, score_assembly

MAX_TRIES = 60     # full re-analyses; the parts that block most components are tried first
MARGIN_MM = 2.0   # gap left between the moved part and the part it was covering


def analyse(parts, rules, fixed, service=None):
    """Same stages as the pipeline, on parts already in memory."""
    G = build_contact_graph(parts, tol=0.1)
    contacts = graph_to_dict(G, 0.1)
    attached = find_attached(parts, G)
    base = stays_with(attached, fixed, parts)
    attached = {a: h for a, h in attached.items() if h not in fixed}
    locking = find_locking(parts, G)
    carried = {}
    matrix = build_blocking_matrix(parts, base, set(attached), verbose=False, carried=carried,
                                   riders=soldered_to(attached, parts))
    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    plans = plan_all([p.name for p in parts if p.category == "component" and p.name not in base], parts, matrix, base, attached, locking,
                     centers, carried, find_plugged(parts, G))
    removal = {"fixed": sorted(fixed), "attached": attached, "matrix": matrix, "plans": plans}
    clear = evaluate_clearance(part_data(parts), removal, rules)
    info = {p.name: {"category": p.category, "bom": p.bom, "bounds": p.bounds.tolist()}
            for p in parts}
    rep = score_assembly(info, plans, contacts, rules, sorted(fixed), attached, {}, service or {},
                         clear["fasteners"])
    return rep, plans, locking, attached


def overlaps(parts, moving):
    """Which staying parts does each moving part intersect?"""
    mgr = trimesh.collision.CollisionManager()
    for p in parts:
        if p.name not in moving:
            mgr.add_object(p.name, p.mesh)
    out = {}
    for p in parts:
        if p.name in moving:
            _, names = mgr.in_collision_single(inset(p.mesh, 0.15), return_names=True)
            out[p.name] = set(names)
    return out


def shifted(parts, moving, axis, dist):
    new = []
    for p in parts:
        if p.name in moving:
            q = copy.copy(p)
            q.mesh, q.geom = p.mesh.copy(), None          # no longer where the file put it
            move = np.zeros(3)
            move[axis] = dist
            q.mesh.apply_translation(move)
            new.append(q)
        else:
            new.append(p)
    return new


def find_fixes(parts, rules, fixed, service=None):
    base, plans, locking, attached = analyse(parts, rules, fixed, service)
    base_scored = {n for n, r in base["parts"].items() if r["final_score"] is not None}
    if base["product"]["final_score"] is None:
        return base, []
    by_name = {p.name: p for p in parts}
    housing = [by_name[n] for n in fixed]
    lo = np.min([p.bounds[0] for p in housing], axis=0)
    hi = np.max([p.bounds[1] for p in housing], axis=0)

    # (blocker, target) pairs: a non-fastener that must come off before a component
    pairs = []
    for target, plan in plans.items():
        for step in plan["steps"]:
            b = step["part"]
            if b != target and by_name[b].category != "fastener" and b not in fixed:
                pairs.append((b, target, step["direction"][1]))
    often = Counter(b for b, _, _ in pairs)
    pairs.sort(key=lambda p: -often[p[0]])
    tries = 0

    results, tried = [], set()
    for blocker, target, way in pairs:
        moving = {blocker, *locking.get(blocker, [])}
        moving |= {a for a, h in attached.items() if h == blocker}
        before = overlaps(parts, moving)
        b, t = by_name[blocker].bounds, by_name[target].bounds
        for axis in [k for k in range(3) if "XYZ"[k] != way]:         # aside, not along the way out
            for dist in (t[1][axis] - b[0][axis] + MARGIN_MM,     # move to the + side
                         t[0][axis] - b[1][axis] - MARGIN_MM):    # move to the - side
                dist = round(float(dist), 1)
                key = (blocker, axis, dist)
                if key in tried:
                    continue
                tried.add(key)
                if b[0][axis] + dist < lo[axis] or b[1][axis] + dist > hi[axis]:
                    continue                                       # leaves the product
                new = shifted(parts, moving, axis, dist)
                after = overlaps(new, moving)
                if any(after[n] - before[n] for n in moving):
                    continue                                       # hits something new
                tries += 1
                if tries > MAX_TRIES:
                    break
                rep, _, new_locking, _ = analyse(new, rules, fixed, service)
                if len(new_locking.get(blocker, [])) != len(locking.get(blocker, [])):
                    continue                                       # lost a screw
                scored = {n for n, r in rep["parts"].items() if r["final_score"] is not None}
                if scored != base_scored:
                    continue                                       # averages would not be comparable
                gain = rep["product"]["final_score"] - base["product"]["final_score"]
                if gain <= 0:
                    continue
                changes = {}
                for name, r in rep["parts"].items():
                    old = base["parts"][name]
                    if r["final_score"] != old["final_score"]:
                        changes[name] = {
                            "score": [old["final_score"], r["final_score"]],
                            "minutes": [old["metrics"].get("estimated_repair_min"),
                                        r["metrics"].get("estimated_repair_min")]}
                results.append({"move": blocker, "axis": "XYZ"[axis], "mm": dist,
                                "gain": round(gain, 1),
                                "product_score": rep["product"]["final_score"],
                                "changes": changes})
                print(f"  found: {blocker} {'XYZ'[axis]} {dist:+} mm -> +{gain:.1f}", flush=True)
    results.sort(key=lambda r: (-r["gain"], abs(r["mm"])))
    return base, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Suggest and verify design moves")
    ap.add_argument("step")
    ap.add_argument("--bom", required=True)
    ap.add_argument("--fixed", default=None, help="part that stays in place (default: the largest)")
    ap.add_argument("--service", default=None, help="service records, as used for the original score")
    ap.add_argument("--out", default="runs/autofix.json")
    args = ap.parse_args()

    rules = yaml.safe_load(Path("rules/rules.yaml").read_text(encoding="utf-8"))
    parts = load_for_bom(args.step, args.bom)
    infos = [{"name": p.name, "verts": p.mesh.vertices, "volume": p.volume,
              "bounds": p.bounds.tolist()} for p in parts]
    _, housing = ai_classify.analyze_parts(infos)

    print("Trying design moves (this can take a few minutes)...")
    base, results = find_fixes(parts, rules, {args.fixed or housing}, _read_service(args.service))
    print(f"\nCurrent product score: {base['product']['final_score']}")
    if not results:
        print("No move improves the score.")
    for i, r in enumerate(results[:5], 1):
        print(f"{i}. Move {r['move']} {r['mm']:+} mm along {r['axis']}: "
              f"product {base['product']['final_score']} -> {r['product_score']}")
        for name, c in r["changes"].items():
            print(f"     {name}: score {c['score'][0]} -> {c['score'][1]}, "
                  f"time {c['minutes'][0]} -> {c['minutes'][1]} min")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nSaved to {args.out}. These are geometric suggestions: check mounts and wiring.")
