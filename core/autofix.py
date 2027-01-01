"""
Auto-fix: try moving the parts that are in the way, re-run the analysis, keep the moves that help.

It starts with the parts that are repaired often. A move is refused when something would lose its
support, hit another part, leave the housing, block a fan or be pulled away from what it cools, and
when the part is locked (core/design.py) or ruled out by constraints.yaml (core/constraints.py). Other kinds of change,
such as fewer screws or an opening, are in core/fixes.py. Every change gets a verdict.

  python -m core.autofix assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv
"""
import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh.collision
import yaml

from core import ai_classify, constraints, design, fixes
from core.collide import inset
from core.clearance import evaluate_clearance, part_data
from core.contacts import build_contact_graph, graph_to_dict
from core.units import load_for_bom
from core.removal import build_blocking_matrix, connected, declare_plugs, find_attached, find_locking, find_plugged, is_wire, plan_all, plugged_wires, soldered_to, stays_with
from core.edim import part_info, weight_range
from core.scoring import _read_service, limit_for, score_assembly

MAX_TRIES = 60     # full re-analyses; what blocks the most urgent components is tried first
MAX_MOVES = 3      # moves made one after the other
MARGIN_MM = 2.0   # gap left between the moved part and the part it was covering


def analyse(parts, rules, fixed, service=None, keep=None):
    """Same stages as the pipeline, on parts already in memory. keep: a dict that receives what each part hits."""
    G = build_contact_graph(parts, tol=0.1)
    contacts = graph_to_dict(G, 0.1)
    attached = find_attached(parts, G)
    base = stays_with(attached, fixed, parts)
    attached = {a: h for a, h in attached.items() if h not in fixed}
    locking = find_locking(parts, G)
    carried = {}
    matrix = build_blocking_matrix(parts, base, set(attached), verbose=False, carried=carried,
                                   riders=soldered_to(attached, parts))
    if keep is not None:
        keep.update(matrix)
    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    plans = plan_all([p.name for p in parts if p.category == "component" and p.name not in base], parts, matrix, base, attached, locking,
                     centers, carried, find_plugged(parts, G))
    removal = {"fixed": sorted(fixed), "attached": attached, "matrix": matrix, "plans": plans}
    clear = evaluate_clearance(part_data(parts), removal, rules)
    from core.pipeline import trial_fits               # the same times as in the result the user sees
    (factor, _), (fit, _) = trial_fits()
    rep = score_assembly(part_info(parts), plans, contacts, rules, sorted(fixed), attached, {}, service or {},
                         clear, None, factor, weight_range(parts), fit)
    rep["screw_room"] = {n: (v["shaft_status"], v["hand_status"]) for n, v in clear["fasteners"].items()}
    rep["removal_plans"] = plans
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


def _cluster(name, locking, attached):
    """The part with its screws and everything glued or soldered to it."""
    group = {name, *locking.get(name, [])}
    return group | {a for a, h in attached.items() if h in group}


def _lost_contacts(G, H, moving):
    """(moving part, staying part) that touched before the move (G) and no longer do (H)."""
    return [(m, s) for m in sorted(moving) for s in sorted(G.neighbors(m)) if s not in moving and not H.has_edge(m, s)]


class Design:
    """One state of the design, with everything that is needed to judge a move."""

    def __init__(self, parts, rules, fixed, service, cons=None):
        self.parts, self.rules, self.fixed, self.service, self.cons = parts, rules, fixed, service, cons
        constraints.apply(cons, parts)
        self.G = build_contact_graph(parts, tol=0.1)
        declare_plugs(parts, self.G)
        self.matrix = {}
        self.rep, self.plans, self.locking, self.attached = analyse(parts, rules, fixed, service, self.matrix)
        self.by_name = {p.name: p for p in parts}
        self.connected = connected(parts, self.G, self.attached, find_plugged(parts, self.G))
        self.wires = plugged_wires(parts, self.G)
        self.locked = {**design.locked_parts(parts, rules, fixed), **constraints.locked(cons)}
        self.pairs = design.keep_together(parts, rules)
        self.air = design.airflow(parts, rules)
        self.score = self.rep["product"]["final_score"]
        housing = [self.by_name[n].bounds for n in fixed]
        self.lo, self.hi = np.min([b[0] for b in housing], axis=0), np.max([b[1] for b in housing], axis=0)

    def weight(self, name):
        return self.rep["parts"][name]["repair"]["weight"] if name in self.rep["parts"] else 0

    def blockers(self):
        """{blocker: {component it is in the way of: way out}}, the most urgent component first."""
        found = {}
        for target, plan in self.plans.items():
            for step in plan["steps"]:
                b = step["part"]
                if b != target and self.by_name[b].category != "fastener" and b not in self.fixed:
                    found.setdefault(b, {})[target] = step["direction"][1]
        need = lambda t: self.weight(t) * (100 - (self.rep["parts"][t]["final_score"] or 0))
        return dict(sorted(found.items(), key=lambda kv: -max(need(t) for t in kv[1])))

    def with_supports(self, blocker, targets, axis, dist):
        """Move the part, and with it the small parts that only carry it. Returns (new parts, moving, H, reason)."""
        moving = _cluster(blocker, self.locking, self.attached)
        for m in constraints.part(self.cons, blocker).get("mounts", []):
            if m not in self.fixed:
                moving |= _cluster(m, self.locking, self.attached)
        kind = lambda n: self.by_name[n].category
        while True:
            new = shifted(self.parts, moving, axis, dist)
            H = build_contact_graph(new, tol=0.1)
            more = set()
            for m, s in _lost_contacts(self.G, H, moving):
                if design.is_cable(self.by_name[s]):
                    continue                                       # a cable bends: the user is told to check it
                if s in targets and m != blocker and kind(m) == "other":
                    continue                                       # a pad on the moved part: reported in checks()
                if s in targets and kind(m) == "component":
                    continue                                       # getting off the target is the purpose
                if kind(m) == "structure" and kind(s) == "component":
                    return None, moving, H, f"{m} would no longer hold {s}"
                carries_only_this = s not in self.fixed and kind(s) in ("structure", "other") and all(
                    n in moving or n in self.fixed or n in self.locking.get(s, []) or n in self.locking.get(blocker, [])
                    for n in self.G.neighbors(s))
                if not carries_only_this and s in self.fixed:
                    return None, moving, H, f"{m} would lose its mounting on {s}, which has the mounts built in"
                if not carries_only_this:
                    return None, moving, H, f"{m} would come loose from {s}"
                more |= _cluster(s, self.locking, self.attached)
            if not more - moving:
                return new, moving, H, None
            moving |= more

    def judge(self, blocker, targets, axis, dist):
        """(new parts, moving, notes, None) or (None, moving, [], reason why the move is not possible)."""
        new, moving, H, why = self.with_supports(blocker, targets, axis, dist)
        if why:
            return None, moving, [], why
        stuck = sorted(m for m in moving if m in self.locked)
        if stuck:
            return None, moving, [], f"{stuck[0]} is locked in place ({self.locked[stuck[0]]})"
        now = {p.name: p for p in new}
        for m in moving:
            if now[m].bounds[0][axis] < self.lo[axis] - 0.05 or now[m].bounds[1][axis] > self.hi[axis] + 0.05:
                return None, moving, [], "there is no room for it in the housing"
        before, after, holes = overlaps(self.parts, moving), overlaps(new, moving), set()
        for m in moving:
            for hit in sorted(after[m] - before[m]):
                if is_wire(self.by_name[hit]):
                    continue                                       # it bends: reported in checks()
                if self.by_name[m].category == "fastener" and hit in self.G.neighbors(m):
                    holes.add(hit)                                 # its hole has to move as well
                else:
                    return None, moving, [], f"{m} would hit {hit}"
        for a, b, reason in self.pairs:
            if (a in moving) != (b in moving):
                if design.pulled_apart((self.by_name[a], self.by_name[b]), (now[a], now[b]), self.rules):
                    return None, moving, [], f"{a} and {b} must stay together ({reason})"
        for fan, near in design.airflow(new, self.rules).items():
            fresh = sorted(near - self.air.get(fan, set()))
            if fresh:
                return None, moving, [], f"{fresh[0]} would block the air of {fan}"
        notes = self.checks(new, moving, H, holes)
        notes += constraints.examine(self.cons, self.parts, new, moving, constraints.LISTS)
        bad = next((c for c in notes if c["result"] == "fail"), None)
        return (None, moving, [], bad["text"]) if bad else (new, moving, notes, None)

    def checks(self, new, moving, H, holes):
        """What a person has to look at before the move is made in CAD."""
        note = fixes.note
        out = [note("interference", "ok", "no part runs into another"), note("support", "ok", "every part is still held")]
        for m in sorted(moving):
            row, kind = constraints.part(self.cons, m), self.by_name[m].category
            pos = row.get("position") or {"free": "movable"}.get(self.by_name[m].bom.get("position"))
            if pos == "conditional":
                out.append(note("position", "unknown", f"{m} may only move if: {row.get('condition') or 'its condition is met'}"))
            elif kind == "component" and pos != "movable":
                out.append(note("position", "unknown", f"not stated whether {m} may move"))
            if kind == "component" and not row.get("mounts"):
                out.append(note("mounts", "unknown", f"the mounts of {m} are not listed"))
        change = lambda text: note("drawing", "change", text)
        out += [change(f"the screw holes in {h} have to move too") for h in sorted(holes)]
        bolted = sorted({s for m in moving for s in self.G.neighbors(m) if s in self.fixed})
        out += [change(f"the mounting points on {b} have to move too") for b in bolted if b not in holes]
        cables = sorted({s for m in moving for s in self.G.neighbors(m)
                         if s not in moving and design.is_cable(self.by_name[s]) and self.by_name[s].category == "component"})
        cables = cables or sorted(p.name for p in self.parts if design.is_cable(p) and p.category == "component")
        listed = {x["cable"] for x in (self.cons or {}).get("cables", [])}
        pulled = sorted(w for w, plugs in self.wires.items() if set(plugs) & moving)
        if set(pulled) - listed:
            out.append(note("cables", "unknown", f"{', '.join(pulled)} must be laid anew and can still reach"))
        if set(cables) - listed and any(self.by_name[m].category == "component" for m in moving):
            out.append(note("cables", "unknown", f"{', '.join(cables[:3])} can still reach"))
        for m, s in _lost_contacts(self.G, H, moving):
            if self.by_name[m].category == "other":
                out.append(note("contact", "unknown", f"{m} no longer touches {s}"))
        return out + [note("heat", "unknown", t) for t in design.heat_notes(self.parts, new, moving, self.rules)]

    def compare(self, other):
        """(changes per component, reason why the result is not acceptable or None)."""
        old, rep = self.rep["parts"], other["parts"]
        scored = lambda parts: {n for n, r in parts.items() if r["final_score"] is not None}
        if scored(old) != scored(rep):
            return {}, "a component could no longer be taken out"
        changes, gain = {}, {n: rep[n]["final_score"] - old[n]["final_score"] for n in scored(rep)}
        for n, g in gain.items():
            if g:
                changes[n] = {"score": [old[n]["final_score"], rep[n]["final_score"]],
                              "seconds": [old[n]["metrics"].get("removal_s"), rep[n]["metrics"].get("removal_s")]}
        for n in rep:
            if rep[n]["gate_triggered"] and not old[n]["gate_triggered"]:
                return changes, f"{n} would break a safety rule"
        helped = max([self.weight(n) for n, g in gain.items() if g > 1], default=0)
        for n, g in gain.items():
            if g < -1 and self.weight(n) > helped:
                return changes, f"{n} is repaired more often and would become harder to reach"
        return changes, None


def _try_moves(state, budget):
    """All acceptable single moves of this design, best first, and the reasons for the others."""
    results, refused = [], []
    fixed_reason = {}
    for blocker, targets in state.blockers().items():
        part = state.by_name[blocker]
        if blocker in state.locked:
            fixed_reason[blocker] = f"it is locked in place ({state.locked[blocker]})"
        elif part.category == "structure" and np.sum(part.size >= 0.8 * (state.hi - state.lo)) >= 2:
            fixed_reason[blocker] = "it is part of the housing"
        elif design.is_cable(part):
            fixed_reason[blocker] = "it is wiring: lay it another way instead"
        elif part.category == "component" and state.weight(blocker) > max(state.weight(t) for t in targets):
            fixed_reason[blocker] = "it is repaired more often than the parts it covers"
        if blocker in fixed_reason:
            refused.append({"part": blocker, "covers": sorted(targets), "why": fixed_reason[blocker], "type": "move",
                            "verdict": fixes.NO_GAIN if "more often" in fixed_reason[blocker] else fixes.VERDICTS[3]})
            continue
        b, tried, reasons = part.bounds, set(), []
        for target, way in targets.items():
            t = state.by_name[target].bounds
            for axis in [k for k in range(3) if "XYZ"[k] != way]:         # aside, not along the way out
                for dist in (t[1][axis] - b[0][axis] + MARGIN_MM,         # move to the + side
                             t[0][axis] - b[1][axis] - MARGIN_MM):        # move to the - side
                    dist = round(float(dist), 1)
                    if (axis, dist) in tried:
                        continue
                    tried.add((axis, dist))
                    if b[0][axis] + dist < state.lo[axis] or b[1][axis] + dist > state.hi[axis]:
                        reasons.append("there is no room for it in the housing")
                        continue
                    new, moving, notes, why = state.judge(blocker, set(targets), axis, dist)
                    if why:
                        reasons.append(why)
                        continue
                    if budget[0] <= 0:
                        reasons.append("not tried: too many possible moves")
                        continue
                    budget[0] -= 1
                    rep, _, locking, _ = analyse(new, state.rules, state.fixed, state.service)
                    if len(locking.get(blocker, [])) != len(state.locking.get(blocker, [])):
                        reasons.append("a screw would no longer hold it")
                        continue
                    changes, why = state.compare(rep)
                    gain = 0 if why else round(rep["product"]["final_score"] - state.score, 1)
                    if why or gain <= 0:
                        reasons.append(why or "the score would not improve")
                        continue
                    steps = [{"op": "shift", "parts": sorted(moving), "axis": "XYZ"[axis], "mm": dist}]
                    kinds = dict.fromkeys(fixes.kind_of(m) for m in [blocker, *sorted(moving)] if state.by_name[m].category != "fastener")
                    base = sorted({s for m in moving for s in state.G.neighbors(m) if s not in moving and state.by_name[s].category == "structure"})
                    fix, why = fixes.finish(state, new, rep, "move", blocker, steps, notes,
                                          [{"part": k, "change": f"{dist:+g} mm along {'XYZ'[axis]}"} for k in kinds]
                                          + [{"part": b, "change": "move the mounting points"} for b in base], (changes, None))
                    if why:
                        if "screwdriver" in why:
                            reasons.append(why)
                            continue
                        notes = notes + [fixes.K.engineer(state.cons, "move", blocker, [])]
                    said = fix["checks"] if fix else notes
                    results.append({"fix": fix, "verdict": fixes.verdict(said), "move": blocker, "axis": "XYZ"[axis], "mm": dist,
                                    "with": sorted(moving - {blocker}), "frees": sorted(n for n, c in changes.items()
                                                                                       if c["score"][1] > c["score"][0]),
                                    "gain": gain, "product_score": rep["product"]["final_score"],
                                    "changes": changes, "checks": [c["text"] for c in said if c["result"] != "ok"]})
                    print(f"  found: {blocker} {'XYZ'[axis]} {dist:+} mm -> +{gain:.1f}", flush=True)
        if reasons and not any(r["move"] == blocker for r in results):
            refused.append({"part": blocker, "covers": sorted(targets), "why": "; ".join(dict.fromkeys(reasons)), "type": "move",
                            "verdict": fixes.NO_GAIN if any(r.startswith(("the score would", "not tried")) for r in reasons) else fixes.VERDICTS[3]})
    results.sort(key=lambda r: (-r["gain"], abs(r["mm"])))
    return results, refused


def find_fixes(parts, rules, fixed, service=None, cons=None):
    """Returns {score, reachable, moves, options, fixes, refused, locked, together}.
    moves: the best move, then the best one after it, and so on. options: every first move that works.
    fixes: all kinds of single changes with their verdict, best first. cons: see core/constraints.py"""
    state = first = Design([copy.copy(p) for p in parts], rules, fixed, service, cons)
    out = {"score": state.score, "reachable": state.score, "moves": [], "options": [], "fixes": [], "refused": [],
           "locked": state.locked, "together": [list(p) for p in state.pairs]}
    if state.score is None:
        return out
    budget = [MAX_TRIES]
    for turn in range(MAX_MOVES):
        results, refused = _try_moves(state, budget)
        if turn == 0:
            singles, seen = [], set()
            for r in results:                              # the best move of each part
                f = r.pop("fix")
                if f and r["move"] not in seen:
                    seen.add(r["move"])
                    singles.append({**f, "summary": describe(r)})
            more, stay = fixes.Finder(state, analyse, overlaps, build_contact_graph).run()
            out["options"], out["fixes"], out["refused"] = results, fixes.rank(singles + more), refused + stay
        results = [r for r in results if r["move"] not in {m["move"] for m in out["moves"]}]      # not back and forth
        if not results:
            break
        best = results[0]
        out["moves"].append(best)
        out["reachable"] = best["product_score"]
        state = Design(shifted(state.parts, {best["move"], *best["with"]}, "XYZ".index(best["axis"]), best["mm"]),
                       rules, first.fixed, service, cons)
    for m in out["moves"]:
        m.pop("fix", None)
    return out


def describe(move):
    """One move in words."""
    kinds = Counter(re.sub(r"[_\s-]*\d+$", "", n) or n for n in move["with"])
    others = ", together with " + ", ".join(f"{n} x {k}" if n > 1 else k for k, n in kinds.items()) if kinds else ""
    return f"Move {move['move']} {move['mm']:+g} mm along {move['axis']}{others}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Suggest and verify design moves")
    ap.add_argument("step")
    ap.add_argument("--bom", required=True)
    ap.add_argument("--fixed", default=None, help="part that stays in place (default: the largest)")
    ap.add_argument("--service", default=None, help="service records, as used for the original score")
    ap.add_argument("--constraints", default=None, help="constraints.yaml, see core/constraints.py")
    ap.add_argument("--time-limit", default=None, help="as used for the original score")
    ap.add_argument("--out", default="runs/autofix.json")
    args = ap.parse_args()

    rules = yaml.safe_load(Path("rules/rules.yaml").read_text(encoding="utf-8"))
    R = rules["repair_time"]
    R["limits_s"] = {R["product_type"]: limit_for(rules, args.time_limit)["seconds"]}        # the limit of the original score
    parts = load_for_bom(args.step, args.bom, shapes=True)
    cons = constraints.load(args.constraints, parts) if args.constraints else None
    infos = [{"name": p.name, "verts": p.mesh.vertices, "volume": p.volume,
              "bounds": p.bounds.tolist()} for p in parts]
    _, housing = ai_classify.analyze_parts(infos)

    print("Trying design moves (this can take a few minutes)...")
    res = find_fixes(parts, rules, {args.fixed or housing}, _read_service(args.service), cons)
    print(f"\nScore now: {res['score']}. Reachable with the moves found: {res['reachable']}")
    for i, r in enumerate(res["moves"], 1):
        print(f"{i}. {describe(r)}: product score {r['product_score']}")
        for name, c in r["changes"].items():
            print(f"     {name}: score {c['score'][0]} -> {c['score'][1]}, "
                  f"time {c['seconds'][0]:.0f} -> {c['seconds'][1]:.0f} s")
        for c in r["checks"]:
            print(f"     Check: {c}")
    if not res["moves"]:
        print("No safe move improves the score.")
    for f in res["fixes"]:
        print(f"{f['id']} {f['verdict']}: {f['summary']} ({f['saved_s']} s saved, {len(f['change_list'])} drawings to change)")
    for r in res["refused"]:
        print(f"  {fixes.TITLES[r['type']]}, {r['part']}: {r['verdict']}, {r['why']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nSaved to {args.out}. An engineer has to approve every move.")
