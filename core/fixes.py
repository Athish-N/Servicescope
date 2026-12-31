"""
Design changes other than moving a part, and the verdict on every change.

Kinds: move (core/autofix.py), fewer_screws, one_screw_type, snap_fit, access_hatch, removal_direction
A change is a list of steps ("ops") that can be made on the meshes in memory and on the CAD shapes, so
that what is exported is what was judged. After each change the whole analysis runs again.

Verdict: one failed check = Infeasible; one open question = Needs engineering verification;
something has to be altered in CAD = Feasible with modifications; else Feasible.
"""
import copy
import re
from collections import Counter
from itertools import combinations
from math import comb

import cadquery as cq
import numpy as np
import trimesh

from core import constraints as C
from core import checks as K
from core import design
from core.edim import tool_name
from core.loader import Part
from core.removal import AXES, is_plug

TITLES = {"move": "Move a part with its mounts", "fewer_screws": "Fewer screws", "one_screw_type": "One screw type",
          "snap_fit": "Snap fit instead of screws", "access_hatch": "Access hatch", "removal_direction": "Other way out"}
VERDICTS = ("Feasible", "Feasible with modifications", "Needs engineering verification", "Infeasible")
NO_GAIN = "No gain"
MAX_OPENINGS = 12          # openings tried per file: each needs a full analysis
kind_of = lambda n: re.sub(r"[_\s#-]*\d+$", "", n) or n


def verdict(checks):
    found = {c["result"] for c in checks}
    if "fail" in found:
        return VERDICTS[3]
    if "unknown" in found or not found:
        return VERDICTS[2]
    return VERDICTS[1] if "change" in found else VERDICTS[0]


note = K.note


def room(rep):
    """{screw: (shaft, hand)} from the clearance check that belongs to a report."""
    return rep.get("screw_room", {})


def deeper(state, new, rep, kind, part, ops, checks):
    """Thread, wall, driver, putting it back, and what an engineer has to answer."""
    now, R = {p.name: p for p in new}, state.rules["fixes"]
    moved = {n for o in ops if o["op"] == "shift" for n in o["parts"]}
    fresh = {o["name"] for o in ops if o["op"] == "add"} | {o["part"] for o in ops if o["op"] == "widen"}
    way = {s["part"]: s["direction"] for p in rep["removal_plans"].values() if p["ok"] for s in p["steps"]}
    screws = sorted(n for n in moved | fresh if n in now and now[n].bom.get("fastener_type") == "screw")
    rest = [(now[m], now[h]) for m in sorted(moved) if now[m].category != "fastener"
            for h in sorted(state.G.neighbors(m)) if h in now and h not in moved and now[h].category == "structure"]
    extra = [tuple(o["wall"]) for o in ops if o.get("wall")]
    from core.scoring import _is_glue
    done = [c["check"] for c in checks if c["result"] == "ok" and c["check"] in K.TOPICS]
    return [K.thread(screws, state.by_name, now, way, R), K.wall(rest, R, extra), K.driver(room(state.rep), room(rep)),
            K.reassembly(new, rep["removal_plans"], _is_glue), K.engineer(state.cons, kind, part, done)]


# ------------------------------------------------------------------ making a change
def _rotated(shape, R):
    """The shape turned by the rotation matrix R."""
    if np.allclose(R, np.eye(3), atol=1e-9):
        return shape
    x, z = (cq.Vector(*map(float, R[:, i])) for i in (0, 2))
    return shape.moved(cq.Location(cq.Plane(origin=(0, 0, 0), xDir=x, normal=z)))


def solid(prims):
    """One shape from boxes {"box": [low, high]} and cylinders {"cyl": [axis, centre, radius, from, to]}."""
    out = None
    for p in prims:
        if "box" in p:
            lo, hi = p["box"]
            s = cq.Solid.makeBox(*(float(b - a) for a, b in zip(lo, hi)), cq.Vector(*map(float, lo)))
        else:
            k, at, r, a, b = p["cyl"]
            foot, way = [0.0] * 3, [0.0] * 3
            foot[k], way[k] = float(min(a, b)), 1.0
            for i, v in zip([i for i in range(3) if i != k], at):
                foot[i] = float(v)
            s = cq.Solid.makeCylinder(float(r), float(abs(b - a)), cq.Vector(*foot), cq.Vector(*way))
        out = s if out is None else out.fuse(s)
    return out


def _mesh(shape, R):
    v, f = shape.tessellate(0.1, 0.3)
    return trimesh.Trimesh(np.array([p.toTuple() for p in v]) @ R.T, np.array(f), process=False)


def rebuild(parts, ops):
    """New list of parts after the steps in ops. The given parts are not changed.
    The numbers in ops belong to the lined-up model; shapes stay where the file put them (Part.turn)."""
    parts = [copy.copy(p) for p in parts]
    R = next((p.turn for p in parts if p.turn is not None), np.eye(3))
    by = {p.name: p for p in parts}
    for op in ops:
        kind = op["op"]
        if kind == "shift":
            way = np.zeros(3)
            way["XYZ".index(op["axis"])] = op["mm"]
            for n in op["parts"]:
                p = by[n]
                p.mesh, p.geom = p.mesh.copy(), None
                p.mesh.apply_translation(way)
                if p.shape is not None:
                    p.shape = p.shape.moved(cq.Location(cq.Vector(*(R.T @ way).tolist())))
        elif kind == "remove":
            gone = set(op["parts"])
            parts = [p for p in parts if p.name not in gone]
        elif kind == "bom":
            for n in op["parts"]:
                by[n].bom = {**by[n].bom, **op["set"]}
        elif kind == "rename":
            p = by[op["part"]]
            p.name = op["to"]
            p.bom = {**p.bom, "instance": op["to"]}
            by[op["to"]] = p
        elif kind == "widen":                          # another thread size: wider around its own axis
            p, k = by[op["part"]], "XYZ".index(op["axis"])
            c = p.bounds.mean(axis=0)
            A = np.diag([1.0 if i == k else float(op["factor"]) for i in range(3)])
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = A, c - A @ c
            T = np.eye(4)
            T[:3, :3] = R
            p.mesh, p.geom = p.mesh.copy(), None
            p.mesh.apply_transform(M)
            if p.shape is not None:
                p.shape = p.shape.transformGeometry(cq.Matrix((T.T @ M @ T)[:3].tolist()))
        elif kind == "cut":
            p = by[op["part"]]
            p.shape, p.geom = p.shape.cut(_rotated(solid(op["solids"]), R.T)), None
            p.mesh = _mesh(p.shape, R)
        elif kind == "add":
            s = solid(op["solids"])
            if op.get("without"):
                s = s.cut(solid(op["without"]))
            s = _rotated(s, R.T)
            p = Part(len(parts), op["name"], s, _mesh(s, R), {**op["bom"], "instance": op["name"]}, turn=R)
            parts.append(p)
            by[p.name] = p
        else:
            raise ValueError(f"unknown step {kind}")
    return parts


# ------------------------------------------------------------------ judging a change
def finish(state, new, rep, kind, part, ops, checks, change_list, compared, **more):
    """The record of one change that passed the hard checks, or (None, reason) when it is of no use."""
    changes, why = compared
    if why:
        return None, why
    old, now = state.rep["parts"], rep["parts"]
    s = lambda r: r["metrics"].get("scored_s")
    seconds = {n: [s(old[n]), s(now[n])] for n in now if n in old and s(old[n]) is not None and s(now[n]) is not None}
    w = {n: state.weight(n) for n in seconds}
    saved = round(sum(w[n] * (a - b) for n, (a, b) in seconds.items()) / max(sum(w.values()), 1e-9), 1)
    safety = [state.rep["product"]["safety"], rep["product"]["safety"]]
    cleared = safety[0] == "FAIL" and safety[1] == "PASS"
    if saved < 0.1 and not cleared:
        return None, "it would not make repairs quicker"
    unsure = [p.name for p in new if p.category == "unknown" or p.bom.get("review") == "yes"]
    checks = [note("removal plan", "ok", f"every component still comes out ({len(seconds)} plans made again)"),
              note("safety", "ok", f"safety {safety[0]} before, {safety[1]} after" if safety[1] else "no safety rule applies"), *checks]
    if unsure:
        checks.append(note("parts", "unknown", f"{len(unsure)} parts are not identified with certainty, for example {unsure[0]}"))
    checks += deeper(state, new, rep, kind, part, ops, checks)
    bad = next((c for c in checks if c["result"] == "fail"), None)
    if bad:
        return None, bad["text"]
    steps = lambda r: r["metrics"].get("n_steps")
    hit = part if part in now else max(seconds, key=lambda n: w[n] * (seconds[n][0] - seconds[n][1]))
    return {"type": kind, "part": part, "ops": ops, "verdict": verdict(checks), "checks": checks, "change_list": change_list,
            "saved_s": saved, "seconds": {n: v for n, v in seconds.items() if abs(v[0] - v[1]) >= 0.05},
            "score": [state.score, rep["product"]["final_score"]], "safety": safety, "steps": [steps(old[hit]), steps(now[hit])],
            **more}, None


def rank(found):
    """Most time saved per drawing that has to change first."""
    found = sorted(found, key=lambda f: (-f["saved_s"] / len(f["change_list"]), VERDICTS.index(f["verdict"]), f["type"], f["part"]))
    return [{"id": f"F{i}", **f} for i, f in enumerate(found, 1)]


class Finder:
    """Tries the changes on one design (core.autofix.Design)."""

    def __init__(self, state, analyse, overlaps, graph):
        self.s, self.analyse, self.overlaps, self.graph = state, analyse, overlaps, graph
        self.R, self.cons = state.rules["fixes"], state.cons
        self.found, self.refused = [], []
        self.way = {}
        for plan in state.plans.values():
            for step in plan["steps"] if plan["ok"] else []:
                self.way.setdefault(step["part"], step["direction"])
        self.used = [n for n in self.way if state.by_name[n].category == "fastener"]

    def refuse(self, kind, part, why):
        sort = NO_GAIN if why.startswith(("it would not make", "not tried")) or "repaired more often" in why else VERDICTS[3]
        old = next((r for r in self.refused if (r["type"], r["part"]) == (kind, part)), None)
        if not old:
            self.refused.append({"type": kind, "part": part, "covers": [], "why": why, "verdict": sort})
        elif why not in old["why"]:
            old["why"] += "; " + why
            old["verdict"] = NO_GAIN if NO_GAIN in (sort, old["verdict"]) else sort

    def run(self):
        self.one_screw_type()
        holds = [p.name for p in self.s.parts if p.category in ("structure", "component") and p.name not in self.s.fixed
                 and len(self.screws(p.name)) > 1 and p.name in self.way]
        for n in holds:
            self.fewer_screws(n)
            if self.s.by_name[n].category == "structure":
                self.snap_fit(n)
        self.openings()
        done = {(f["type"], f["part"]) for f in self.found}
        return self.found, [r for r in self.refused if (r["type"], r["part"]) not in done]

    def screws(self, name):
        return [f for f in self.s.locking.get(name, []) if self.s.by_name[f].bom.get("fastener_type") == "screw"]

    def attempt(self, kind, part, ops, checks, change_list, sections=(), fresh=(), holes=(), may_part=(), **more):
        """Rebuild, check again and keep the change if it helps. fresh: new or altered solids."""
        s = self.s
        try:
            new = rebuild(s.parts, ops)
        except Exception as e:                         # a CAD operation that fails proves nothing
            return self.refuse(kind, part, f"the CAD shape could not be changed ({type(e).__name__})")
        names = {p.name for p in new}
        if fresh:
            before = self.overlaps(s.parts, set(fresh) & set(s.by_name))
            for m, hits in self.overlaps(new, set(fresh)).items():
                for hit in sorted(hits - before.get(m, set()) - set(holes)):
                    return self.refuse(kind, part, f"{m} would hit {hit}")
        H = self.graph(new, tol=0.1)
        if not all(H.degree(f) for f in fresh):
            return self.refuse(kind, part, "a new part would not be held by anything")
        for a, b in s.G.edges():
            if a in names and b in names and not H.has_edge(a, b) and not {a, b} & set(may_part):
                return self.refuse(kind, part, f"{a} would come loose from {b}")
        checks = [note("interference", "ok", "no part runs into another"), note("support", "ok", "every part is still held"), *checks]
        if sections:
            changed = set(fresh) | {o["part"] for o in ops if o["op"] == "cut"}
            checks += C.examine(self.cons, s.parts, new, changed, sections)
        bad = next((c for c in checks if c["result"] == "fail"), None)
        if bad:
            return self.refuse(kind, part, bad["text"])
        rep, *_ = self.analyse(new, s.rules, s.fixed, s.service)
        fix, why = finish(s, new, rep, kind, part, ops, checks, change_list, s.compare(rep), **more)
        if why:
            return self.refuse(kind, part, why)
        self.found.append(fix)

    # -------------------------------------------------------------- screws
    def with_nuts(self, screws):
        return sorted(set(screws) | {a for a, h in self.s.attached.items() if h in screws})

    def keep(self, part, n):
        """The n screws of a part that surround it best, or None."""
        screws = self.screws(part)
        k = "XYZ".index(self.way.get(screws[0], "+Z")[1])
        flat = [i for i in range(3) if i != k]
        at = [self.s.by_name[f].bounds.mean(0)[flat] for f in screws]
        got = spread(at, n, self.s.by_name[part].bounds.mean(0)[flat])
        return None if got is None else {screws[i] for i in got}

    def closed_holes(self, screws):
        """Parts with a hole that is no longer needed."""
        by, out = self.s.by_name, {}
        for f in screws:
            for q in self.s.G.neighbors(f):
                if by[q].category in ("structure", "component"):
                    out.setdefault(q, 0)
                    out[q] += 1
        return out

    def fewer_screws(self, part):
        kind, screws = "fewer_screws", self.screws(part)
        said = C.part(self.cons, part).get("min_screws")
        n = said or self.R["screws_kept"]
        if n >= len(screws):
            return
        keep = self.keep(part, n) if n > 1 else None
        if keep is None:
            return self.refuse(kind, part, f"{n} of its {len(screws)} screws would not hold it on all sides")
        gone = [f for f in screws if f not in keep]
        for q, held in self.s.locking.items():
            if held and q != part and not set(held) - set(gone):
                return self.refuse(kind, part, f"{q} would be held by nothing")
        holes = self.closed_holes(gone)
        checks = [note("strength", "ok", f"{n} screws are enough according to the constraints") if said else
                  note("strength", "unknown", f"not stated how many screws {part} needs; {n} is an assumption"),
                  note("drawing", "change", f"remove the holes in {', '.join(holes)}")]
        seal = [q for q in self.s.G.neighbors(part) if design.has_word(q, ("GASKET", "SEAL", "ORING"))]
        if seal and not said:
            checks.append(note("seal", "unknown", f"{seal[0]} has to stay pressed evenly"))
        self.attempt(kind, part, [{"op": "remove", "parts": self.with_nuts(gone)}], checks,
                     [{"part": q, "change": f"remove {c} screw hole{'s' * (c > 1)}"} for q, c in holes.items()],
                     summary=f"Hold {part} with {n} screws instead of {len(screws)}: leave out {', '.join(gone)}")

    def snap_fit(self, part):
        kind, screws = "snap_fit", self.screws(part)
        said = C.part(self.cons, part).get("snap_fit")
        if said == "no":
            return self.refuse(kind, part, "the constraints do not allow a snap fit")
        n = min(len(screws), self.R["snap_fits"])
        keep = self.keep(part, n)
        if keep is None:
            return self.refuse(kind, part, "the snap fits would not hold it on all sides")
        gone = [f for f in screws if f not in keep]
        for q, held in self.s.locking.items():
            if held and q != part and not set(held) - set(gone):
                return self.refuse(kind, part, f"{q} would be held by nothing")
        ops, names = [{"op": "remove", "parts": sorted(set(self.with_nuts(screws)) - keep)}] if set(self.with_nuts(screws)) - keep else [], []
        for i, f in enumerate(sorted(keep), 1):
            names.append(self.free("SNAP", i))
            ops += [{"op": "bom", "parts": [f], "set": {"fastener_type": "clip", "fastener_size": "", "drive": "", "material": "",
                                                        "bom_line": "", "description": "Snap fit, drawn as the old screw"}},
                    {"op": "rename", "part": f, "to": names[-1]}]
        holes = self.closed_holes(screws)
        checks = [note("strength", "ok", "a snap fit is allowed by the constraints") if said else
                  note("strength", "unknown", f"not stated whether a snap fit can hold {part}"),
                  note("drawing", "change", "design the snap fits: they are drawn as the old screws"),
                  note("drawing", "change", f"remove the screw holes in {', '.join(holes)}")]
        self.attempt(kind, part, ops, checks,
                     [{"part": q, "change": "snap fits instead of screw holes"} for q in holes],
                     summary=f"Hold {part} with {n} snap fits instead of {len(screws)} screws")

    def one_screw_type(self):
        """Every screw that is undone gets the driver that most of them already have."""
        kind, by = "one_screw_type", self.s.by_name
        spec = {f: (by[f].bom.get("drive") or "", by[f].bom.get("fastener_size") or "") for f in self.used
                if by[f].bom.get("fastener_type") == "screw"}
        tools = {f: tool_name(self.s.rules, by[f].bom) for f in spec}
        if len(set(tools.values())) < 2:
            return
        (drive, size), _ = max(Counter(spec.values()).items(), key=lambda x: (x[1], x[0]))
        best = next(tools[f] for f in spec if spec[f] == (drive, size))
        odd = [f for f in sorted(spec) if tools[f] != best]
        part = ", ".join(dict.fromkeys(kind_of(f) for f in odd))
        ops, checks, lists, wide = [{"op": "bom", "parts": odd, "set": {"drive": drive}}], [], [], {}
        mm = lambda s: float(s[1:]) if re.fullmatch(r"M\d+(\.\d+)?", s) else None
        for f in odd:
            if spec[f][1] == size:
                continue
            if not mm(size) or not mm(spec[f][1]):
                return self.refuse(kind, part, f"the thread size of {f} is not known")
            wide[f] = mm(size) / mm(spec[f][1])
            ops.append({"op": "widen", "part": f, "axis": self.way[f][1], "factor": wide[f]})
        if wide:
            ops.append({"op": "bom", "parts": sorted(wide), "set": {"fastener_size": size}})
            holes = self.closed_holes(wide)
            checks += [note("drawing", "change", f"other screw holes in {', '.join(holes)}"),
                       note("strength", "unknown", f"{size} instead of {', '.join(sorted({spec[f][1] for f in wide}))}: check that it holds")]
            lists = [{"part": q, "change": f"screw holes for {size}"} for q in holes]
        if any("ASSUMED" in (by[f].bom.get("reason") or "") or not spec[f][0] for f in spec):
            checks.append(note("screws", "unknown", "the drive of some screws is an assumption, it is not in the CAD file"))
        lists = [{"part": k, "change": f"order with {drive} drive{', ' + size if size else ''}"}
                 for k in dict.fromkeys(kind_of(f) for f in odd)] + lists
        near = {q for f in wide for q in self.s.G.neighbors(f)}
        self.attempt(kind, part, ops, checks, lists, fresh=sorted(wide), holes=near, may_part=sorted(wide),
                     summary=f"Use the {best} for {part} too, so that no other tool is needed")

    # -------------------------------------------------------------- openings in the housing
    def openings(self):
        s, tried = self.s, 0
        need = lambda t: s.weight(t) * (s.rep["parts"][t]["metrics"].get("scored_s") or 0)
        for target in sorted((t for t, p in s.plans.items() if p["ok"]), key=lambda t: (-need(t), t)):
            part = s.by_name[target]
            if design.is_cable(part) or len(s.plans[target]["steps"]) < 5 or target in self.R.get("never", ()):
                continue
            now, options = s.plans[target]["steps"][-1]["direction"], []
            for d in C.SIDES:
                kind = "access_hatch" if d == now else "removal_direction"
                plan, why = self.opening(target, d)
                if why:
                    self.refuse(kind, target, why)
                elif plan:
                    options.append((kind, d, plan))
            for kind, d, plan in options:
                if tried >= MAX_OPENINGS:
                    self.refuse(kind, target, "not tried: too many possible openings")
                    continue
                tried += 1
                self.attempt(kind, target, direction=d, **plan)

    def opening(self, target, d):
        """(arguments for attempt(), None), (None, reason) or (None, None) when no opening makes sense there."""
        s, R, by = self.s, self.R, self.s.by_name
        (k, sg), flat = AXES[d], [i for i in range(3) if "XYZ"[i] != d[1]]
        blockers = s.matrix.get(target, {}).get(d)
        if not blockers:
            return None, None
        solidones = [b for b in blockers if by[b].category != "fastener"]
        end = lambda b: sg * by[b].bounds[1 if sg > 0 else 0][k]
        walls = [b for b in solidones if by[b].category == "structure"]
        if not walls:
            return None, None
        wall = max(walls, key=lambda b: (end(b), b))
        inner = [b for b in solidones if b != wall]
        if any(by[b].category != "structure" for b in inner) or len(inner) > 2:
            return None, None                          # another component is in between: an opening does not help
        if C.part(self.cons, wall).get("opening") == "no":
            return None, f"the constraints do not allow an opening in {wall}"
        if by[wall].shape is None:
            return None, None
        out = [target, *inner]
        for n in list(out):
            for f in s.locking.get(n, []):
                if is_plug(by[f]):
                    continue                           # pulled inside the housing: the plan made again says when
                if self.way.get(f) != d:
                    return None, f"{f} comes out at {self.way.get(f, 'an unknown side')}, so an opening on another side does not free it"
                out.append(f)
        lo, hi = np.min([by[n].bounds[0] for n in out], axis=0), np.max([by[n].bounds[1] for n in out], axis=0)
        lo, hi = lo - R["opening_play_mm"], hi + R["opening_play_mm"]
        face = by[target].bounds[1 if sg > 0 else 0][k]
        edge = s.by_name[wall].bounds[1 if sg > 0 else 0][k] + sg
        bom = self.usual_screw()
        dia = float(re.sub(r"[^\d.]", "", bom["fastener_size"]) or 3)
        head_r, head_h = R["head_width_per_dia"] * dia / 2, R["head_height_per_dia"] * dia
        why = None
        for tab, side in (flat, flat[::-1]):
            a, b = lo.copy(), hi.copy()
            a[side], b[side] = a[side] - R["lid_rim_mm"], b[side] + R["lid_rim_mm"]
            a[tab], b[tab] = a[tab] - 2 * head_r - 2, b[tab] + 2 * head_r + 2
            a[k], b[k] = min(face, edge), max(face, edge)
            piece = by[wall].shape.intersect(_rotated(solid([{"box": [a.tolist(), b.tolist()]}]),
                                                      (by[wall].turn if by[wall].turn is not None else np.eye(3)).T))
            vol = piece.Volume() if piece.Solids() else 0.0
            if vol <= 0:
                return None, None
            m = _mesh(piece, by[wall].turn if by[wall].turn is not None else np.eye(3)).bounds
            t = m[1][k] - m[0][k]
            area = np.prod([b[i] - a[i] for i in flat])
            if vol < 0.98 * area * t or t > R["wall_max_mm"]:
                why = why or f"{wall} is not flat and free there: no room for a lid"
                continue
            top, low = (m[1][k], m[0][k]) if sg > 0 else (m[0][k], m[1][k])
            through = [f for f in s.G.neighbors(wall) if by[f].category == "fastener" and f not in out
                       and all(by[f].bounds[1][i] > lo[i] and by[f].bounds[0][i] < hi[i] for i in flat)
                       and min(by[f].bounds[1][k], m[1][k]) - max(by[f].bounds[0][k], m[0][k]) > 0.2]
            if through:
                return None, f"{through[0]} is screwed into {wall} there"
            stuck = [n for n in s.G.neighbors(wall) if by[n].category == "other" and s.attached.get(n) == wall
                     and all(by[n].bounds[1][i] > a[i] and by[n].bounds[0][i] < b[i] for i in flat) and end(n) > sg * top]
            if stuck:
                why = f"{stuck[0]} is in the way of a lid"
                continue
            return self.lid(target, d, wall, (lo, hi), (a, b), (top, low, t), (tab, side, k, sg), bom, dia, head_r, head_h), None
        return None, why

    def free(self, stem, i):
        """A part name that is not taken. It does not contain the name of the part it is for: HATCH_BATTERY
        would be taken for a battery."""
        while f"{stem}_{i}" in self.s.by_name:
            i += 10
        return f"{stem}_{i}"

    def usual_screw(self):
        """The screw used most in this product: a hatch must not need another tool."""
        rows = [tuple(self.s.by_name[f].bom.get(x) or "" for x in ("fastener_size", "drive")) for f in self.used
                if self.s.by_name[f].bom.get("fastener_type") == "screw"]
        size, drive = max(Counter(rows).items(), key=lambda x: (x[1], x[0]))[0] if rows else ("M3", "Phillips")
        return {"category": "fastener", "fastener_type": "screw", "fastener_size": size or "M3", "drive": drive or "Phillips",
                "material": "Steel", "description": "Hatch screw"}

    def lid(self, target, d, wall, hole, rim, slab, axes, bom, dia, head_r, head_h):
        s, R = self.s, self.R
        (lo, hi), (a, b), (top, low, t), (tab, side, k, sg) = hole, rim, slab, axes
        plate = min(max(t, R["lid_min_mm"]), R["lid_max_mm"])
        flat = [i for i in range(3) if i != k]

        def block(x, y, z0, z1):
            p, q = np.array(x, float), np.array(y, float)
            p[k], q[k] = min(z0, z1), max(z0, z1)
            return {"box": [p.round(4).tolist(), q.round(4).tolist()]}
        spots = []
        for edge in (a[tab] + head_r + 1, b[tab] - head_r - 1):
            c = (lo + hi) / 2
            c[tab] = edge
            spots.append([round(float(c[i]), 4) for i in flat])
        cyl = lambda at, r, z0, z1: {"cyl": [k, at, round(float(r), 4), round(float(z0), 4), round(float(z1), 4)]}
        high, play = top + sg * plate, R["lid_play_mm"]
        bores = [cyl(at, dia / 2, low, high) for at in spots]
        lid, names = self.free("HATCH", 1), [self.free("HATCH_SCREW", i) for i in (1, 2)]
        left = head_r + 1 - dia / 2                    # material between the screw hole and the opening
        ops = [{"op": "cut", "part": wall, "solids": [block(lo, hi, low - sg, top + sg)], "wall": [f"{wall} between the opening and its screws", round(left, 2)]},
               {"op": "cut", "part": wall, "solids": [cyl(at, dia / 2, low - sg, top + sg) for at in spots]},
               {"op": "add", "name": lid, "solids": [block(a, b, top, high), block(lo + play, hi - play, low, top)], "without": bores,
                "bom": {"category": "structure", "material": s.by_name[wall].bom.get("material") or "", "description": "Hatch"}}]
        ops += [{"op": "add", "name": n, "solids": [cyl(at, dia / 2, low, high), cyl(at, head_r, high, high + sg * head_h)], "bom": bom}
                for n, at in zip(names, spots)]
        said = C.part(self.cons, wall).get("opening")
        checks = [note("strength", "ok", f"an opening in {wall} is allowed by the constraints") if said else
                  note("strength", "unknown", f"not stated whether {wall} may get an opening"),
                  note("drawing", "change", f"{wall} gets an opening of {hi[tab] - lo[tab]:.0f} x {hi[side] - lo[side]:.0f} mm; design the lid and its screw threads")]
        whole = max(sg * p.bounds[1 if sg > 0 else 0][k] for p in s.parts)
        more = sg * (high + sg * head_h) - whole
        if more > 0.05:
            checks.append(note("size", "change", f"the product gets {more:.1f} mm deeper at {d}" + (": longer feet are needed" if d == "-Z" else "")))
        plugs = [f for f in s.locking.get(target, []) if is_plug(s.by_name[f])]
        if plugs:
            checks.append(note("cables", "unknown", f"{', '.join(plugs)} and its wires have to pass through the opening as well"))
        elif target not in s.connected:
            checks.append(note("cables", "unknown", f"the CAD file does not show how {target} is connected, so it is not known whether it "
                                                    "can be unplugged through the opening"))
        else:
            checks.append(note("cables", "unknown", f"no plug is drawn for {target}: check that it can be unplugged through the opening"))
        near = [f for f in s.G.neighbors(wall) if s.by_name[f].category == "fastener"
                and all(s.by_name[f].bounds[1][i] > lo[i] - 1 and s.by_name[f].bounds[0][i] < hi[i] + 1 for i in flat)]
        if near:
            checks.append(note("drawing", "change", f"next to the opening: {', '.join(near[:3])}. Keep enough material there"))
        return {"ops": ops, "checks": checks, "sections": ("thermal", "ports", "keep_out"), "fresh": [lid, *names], "holes": [wall, *names, lid],
                "may_part": [target], "change_list": [{"part": wall, "change": "opening with two screw holes"}, {"part": lid, "change": "new part"},
                                                      {"part": kind_of(names[0]), "change": f"2 new screws {bom['fastener_size']}"}],
                "summary": f"Take {target} out at {d} through a hatch in {wall}, held by 2 screws"}


def spread(at, n, centre):
    """Indices of the n points that span the widest area around the centre, or None if none surrounds it."""
    at, centre = np.asarray(at, float), np.asarray(centre, float)
    size = np.ptp(at, axis=0).max() or 1.0

    def value(pick):
        P = at[list(pick)]
        if n == 2:
            v = P[1] - P[0]
            length = np.hypot(*v)
            off = abs(v[0] * (centre - P[0])[1] - v[1] * (centre - P[0])[0]) / max(length, 1e-9)
            along = float((centre - P[0]) @ v) / max(length, 1e-9)
            return length if off <= 0.1 * size and 0 < along < length else 0.0
        order = np.argsort(np.arctan2(*(P - P.mean(0)).T[::-1]))
        Q = P[order]
        E = np.roll(Q, -1, axis=0) - Q
        side = E[:, 0] * (centre - Q)[:, 1] - E[:, 1] * (centre - Q)[:, 0]
        area = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1)))
        return area if np.all(side > 1e-6) or (np.all(side > -1e-6) and area > 1e-6) else 0.0
    if n < 2 or n > len(at) or comb(len(at), n) > 5000:
        return None
    best = max(combinations(range(len(at)), n), key=lambda p: (round(value(p), 6), [-i for i in p]))
    return best if value(best) > 0 else None
