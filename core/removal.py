"""
ServiceScope step 4a - removal directions and disassembly order.

For every movable part and each of the 6 axis directions (+X -X +Y -Y +Z -Z) the
part is slid away and every part it would hit is a "blocker" for that direction (the blocking
matrix). Height maps answer this in one comparison per pair, see core/sweep.py.
core/planner.py then turns the matrix into an ordered list of removal steps.

Run from the servicescope folder:
  python -m core.removal assemblies/output/appliance_revA.step \
         --bom assemblies/output/bom_revA.csv --target BATTERY \
         --truth assemblies/output/ground_truth_revA.json \
         --json assemblies/output/removal_revA.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt

from core import cancel
from core.collide import inset
from core.sweep import Maps, _draw, box_pairs, pixel_size, touching
from core.loader import load_assembly
from core.contacts import build_contact_graph
from core.planner import Planner, AXES
from core.tilt import way_out

DIR_NAME = {v: k for k, v in AXES.items()}
MESH_TOL_MM = 0.1           # default tessellation tolerance (see loader.to_mesh)
SNAP_LIP_MM, SNAP_TRAVEL_MM = 1.0, 3.0
                            # ^ a housing lip no wider than this, passed within this travel, is a snap fit
MAX_TILT_TRIES = 20         # parts tried per file in core/tilt.py
PRESS_FIT_MM = 0.5          # overlaps up to this are treated as a tight fit, and reported
TRAVELS_WITH_SCREW = ("nut", "washer")    # come away together with the screw they sit on
TRAVELS_WITH_HOST = ("adhesive", "soldered", "pressed")
THREADED = ("screw", "nut", "washer")     # these leave along their own axis


def is_screw(part):
    return part.category == "fastener" and part.bom.get("fastener_type") in THREADED


def _perpendicular(u):
    """Two unit vectors square to u."""
    a = np.eye(3)[int(np.argmin(np.abs(u)))]
    e = np.cross(u, a)
    e /= np.linalg.norm(e)
    return e, np.cross(u, e)


def screw_axis(part):
    """(unit vector along the screw, [ways out]). It leaves towards its head, the wider end;
    without a visible head both ways are possible (+1 along the vector, -1 against it)."""
    v, u = np.asarray(part.mesh.vertices), None
    cyl = part.geom["surf"]["cyl"] if part.geom else np.empty((0, 10))
    if len(cyl):                                       # the axis that carries most round surface
        A = cyl[:, 1:4] @ part.matrix[:3, :3].T
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        weight = (np.abs(A @ A.T) > 0.9998) @ cyl[:, 7]
        u = A[int(np.argmax(weight))]
        k = int(np.argmax(np.abs(u)))
        u = np.eye(3)[k] if abs(u[k]) > 0.9998 else u * np.sign(u[k])
    if u is None:
        u = np.eye(3)[int(np.argmax(part.size))]
    c = v @ u
    lo, hi = float(c.min()), float(c.max())
    band = 0.25 * (hi - lo)
    e, f = _perpendicular(u)
    wide = lambda m: max(float(np.ptp(v[m] @ e)), float(np.ptp(v[m] @ f))) if m.any() else 0.0
    w_lo, w_hi = wide(c <= lo + band), wide(c >= hi - band)
    if abs(w_hi - w_lo) < 0.2:
        return u, [1, -1]
    return u, [1 if w_hi > w_lo else -1]


def _shrunk(parts, e):
    """inset() of every part; copies of one part are computed once."""
    memo, out = {}, []
    for p in parts:
        if p.geom is None:
            out.append(inset(p.mesh, e))
            continue
        key = id(p.geom)
        if key not in memo:
            memo[key] = inset(trimesh.Trimesh(p.geom["verts"], p.geom["faces"], process=False), e)
        m = trimesh.Trimesh(memo[key].vertices @ p.matrix[:3, :3].T + p.matrix[:3, 3], p.mesh.faces, process=False)
        out.append(m)
    return out


def build_blocking_matrix(parts, fixed, attached, verbose=True, tol=MESH_TOL_MM, notes=None, carried=None,
                          tilted=None, riders=None):
    """matrix[part][direction] = sorted list of parts that block that move.

    Curved surfaces are approximated by flat triangles that are off by up to `tol`, so a round
    part in a round hole would seem to collide. The moving part is therefore inset by slightly
    more than that error. notes (a list) receives every tight-fit assumption that was made.
    carried (a dict) receives all six directions for every part, screws included.
    tilted (a dict) receives the true direction of screws that are not parallel to X, Y or Z;
    in the matrix they are listed under the nearest axis.
    riders: {soldered part: its board}. What a rider hits on the way blocks the board."""
    riders = {a: h for a, h in (riders or {}).items() if h not in fixed and h not in attached}
    names, bounds = [p.name for p in parts], np.array([p.bounds for p in parts])
    movable = [i for i, p in enumerate(parts) if p.name not in fixed and (p.name not in attached or p.name in riders)]
    if not movable:
        return {}
    metal = np.array([p.category == "fastener" for p in parts])
    raw = [p.mesh for p in parts]
    small = _shrunk([parts[i] for i in movable], tol + 0.05)

    # parts that really overlap: ignore the part of the move that only pulls them apart
    near = box_pairs(bounds, 0.0)
    pos = np.full(len(parts), -1)
    pos[movable] = np.arange(len(movable))
    near = np.concatenate([near, near[:, ::-1]])
    near = near[pos[near[:, 0]] >= 0]
    hit = touching(small, 0.0, np.stack([pos[near[:, 0]], near[:, 1]], axis=1), raw)
    overlap = {(movable[a], int(b)) for a, b in hit}
    tight = [(a, b) for a, b in sorted(overlap) if not metal[a] and not metal[b]]
    loose, slack = {}, []
    if tight:                                          # small overlaps are tight fits, not collisions
        used = sorted({a for a, _ in tight})
        loose = {a: k for k, a in enumerate(used)}
        slack = _shrunk([parts[a] for a in used], PRESS_FIT_MM)
        still = {(used[a], int(b)) for a, b in touching(slack, 0.0, [(loose[a], b) for a, b in tight], raw)}
        tight = [x for x in tight if x not in still]
        overlap -= set(tight)
        if notes is not None:
            notes += [f"{names[a]} and {names[b]} overlap by up to {PRESS_FIT_MM} mm in the CAD file; "
                      "treated as a tight fit" for a, b in tight]
    tight = set(tight)

    full = {names[i]: {d: [] for d in AXES} for i in movable}
    px = pixel_size(bounds)
    M = np.array(movable)
    for ax in range(3):
        cancel.check()
        o = [k for k in range(3) if k != ax] + [ax]
        flat = lambda ms: [(np.asarray(m.vertices)[:, o], np.asarray(m.faces)) for m in ms]
        still_map, small_map = Maps(flat(raw), px), Maps(flat(small), px)
        slack_map = Maps(flat(slack), px) if slack else None
        for sg in (1, -1):
            d = DIR_NAME[(ax, sg)]
            a, b = bounds[M][:, None], bounds[None]
            ahead = b[..., 1, ax] > a[..., 0, ax] + 1e-6 if sg > 0 else b[..., 0, ax] < a[..., 1, ax] - 1e-6
            for k in o[:2]:                            # not beside the path
                ahead = ahead & (a[..., 0, k] < b[..., 1, k] - 1e-6) & (b[..., 0, k] < a[..., 1, k] - 1e-6)
            ahead[np.arange(len(M)), M] = False
            I, J = np.nonzero(ahead)
            for table, want in ((small_map, False), (slack_map, True)):
                if table is None:
                    continue
                sel = np.array([((movable[i], j) in tight) == want for i, j in zip(I.tolist(), J.tolist())], bool)
                if not sel.any():
                    continue
                i, j = I[sel], J[sel]
                long = bounds[M[i], 1, ax] - bounds[M[i], 0, ax] + 0.05
                start = np.where([(movable[x], y) in overlap for x, y in zip(i.tolist(), j.tolist())], long, 0.0)
                rows = np.array([loose[movable[x]] for x in i.tolist()]) if want else i
                for n in np.flatnonzero(table.blocked_by(still_map, np.stack([rows, j], axis=1), start,
                                                         np.full(len(i), sg))):
                    full[names[movable[i[n]]]][d].append(names[j[n]])
    for a, h in riders.items():
        for d, hits in full.pop(a, {}).items():
            full[h][d] = list(set(full[h][d]) | (set(hits) - {h}))
    matrix = {}
    for i in movable:
        p = parts[i]
        if p.name in riders:
            continue
        dirs = {d: sorted(b) for d, b in full[p.name].items()}
        matrix[p.name] = dirs
        if is_screw(p):
            u, ways = screw_axis(p)
            ax = int(np.argmax(np.abs(u)))
            if abs(u[ax]) == 1:
                matrix[p.name] = {DIR_NAME[(ax, s)]: dirs[DIR_NAME[(ax, s)]] for s in ways}
            else:
                matrix[p.name] = {DIR_NAME[(ax, s)]: _blockers_along(i, parts, small[pos[i]], bounds, u * s, px,
                                                                     overlap) for s in ways}
                if tilted is not None:
                    tilted[p.name] = {DIR_NAME[(ax, s)]: (u * s).round(5).tolist() for s in ways}
        if carried is not None:
            carried[p.name] = dirs
    return matrix


def _blockers_along(i, parts, body, bounds, u, px, overlap, only=None, lips=None):
    """Blockers of one part that moves along any unit vector u (only: check just these parts).
    lips (a dict) receives {blocker: (width of the strip that catches, travel until it is passed)}."""
    R = np.array([*_perpendicular(u), u])
    v = np.asarray(body.vertices) @ R.T
    me = Maps([(v, np.asarray(body.faces))], px)
    lo, hi = v.min(axis=0), v.max(axis=0)
    mid, half = bounds.mean(axis=1) @ R.T, (bounds[:, 1] - bounds[:, 0]) / 2 @ np.abs(R).T
    maybe = np.all(mid[:, :2] - half[:, :2] < hi[:2], axis=1) & np.all(mid[:, :2] + half[:, :2] > lo[:2], axis=1)
    out, (i0, j0, ni, nj) = [], me.win[0]
    for j in np.flatnonzero(maybe & (mid[:, 2] + half[:, 2] > lo[2])).tolist():
        if j == i or (only is not None and j not in only):
            continue
        a, b = np.full(ni * nj, np.inf, np.float32), np.full(ni * nj, -np.inf, np.float32)
        q = parts[j].mesh
        _draw(np.ascontiguousarray(np.asarray(q.vertices) @ R.T), np.asarray(q.faces, np.int64), px, i0, j0, ni, nj, a, b)
        start = hi[2] - lo[2] + 0.35 if (i, j) in overlap else 0.0
        hit = b > me.lo + start
        if np.any(hit):
            out.append(parts[j].name)
            if lips is not None:
                wide = distance_transform_edt(np.pad(hit.reshape(ni, nj), 1)).max()
                lips[parts[j].name] = (float(2 * wide - 1) * px, float((b[hit] - me.lo[hit]).max()))
    return sorted(out)


def find_snaps(parts, matrix, tilted=()):
    """{part: {direction: [housing parts it snaps past]}}. Two housing parts that touch and catch each
    other only on a strip up to SNAP_LIP_MM wide, over within SNAP_TRAVEL_MM: the lip of a snapped-on
    lid, which bends out of the way."""
    P = {p.name: (i, p) for i, p in enumerate(parts) if p.category == "structure"}
    names = [n for n in matrix if n in P and n not in tilted]
    pairs = {(a, b) for a in names for bs in matrix[a].values() for b in bs if b in P}
    if not pairs:
        return {}
    bounds = np.array([p.bounds for p in parts])
    near = lambda a, b: np.all(P[a][1].bounds[0] <= P[b][1].bounds[1] + 0.1) and np.all(P[b][1].bounds[0] <= P[a][1].bounds[1] + 0.1)
    px, out = pixel_size(bounds), {}
    for a in sorted({a for a, b in pairs if near(a, b)}):
        i, p = P[a]
        body = inset(p.mesh, MESH_TOL_MM + 0.05)
        for d, blockers in matrix[a].items():
            catch = [b for b in blockers if b in P and near(a, b)]
            if not catch:
                continue
            ax, sg = AXES[d]
            lips = {}
            _blockers_along(i, parts, body, bounds, np.eye(3)[ax] * sg, px, (), [P[b][0] for b in catch], lips)
            free = [b for b in catch if b in lips and lips[b][0] <= SNAP_LIP_MM and lips[b][1] <= SNAP_TRAVEL_MM]
            if free:
                out.setdefault(a, {})[d] = free
    return out


def plan_all(targets, parts, matrix, fixed, attached, locking, centers, carried, plugged):
    """See _plan_all. A step that pulls a plug also says under "plug" what it disconnects."""
    plans = _plan_all(targets, parts, matrix, fixed, attached, locking, centers, carried, plugged)
    plugs = {p.name for p in parts if is_plug(p)}
    for plan in plans.values() if plugs else []:
        for s in plan["steps"]:
            if s["part"] in plugs:
                s["plug"] = sorted(n for n, fs in locking.items() if s["part"] in fs)
    by, memo = {p.name: p for p in parts}, {}
    for t, plan in plans.items():                      # a group is separated by hand: not possible out of a closed shell
        for s in plan["steps"] if plan["ok"] else []:
            if t not in (s["part"], *s.get("unit", [])) or not s.get("unit"):
                continue
            for shell in _gripped(matrix, t) & {s["part"], *s["unit"]}:
                if by[shell].category == "fastener":
                    continue
                if (t, shell) not in memo:
                    memo[t, shell] = is_sealed(by[t], by[shell])
                if memo[t, shell]:
                    plans[t] = {"target": t, "ok": False, "steps": [], "group": [shell],
                                "error": f"{t} is sealed inside {shell}: nothing of it can be seen from outside"}
                else:
                    s["held_in"] = shell
    return plans


def _gripped(matrix, name):
    """Parts that block this one on all six sides."""
    ways = matrix.get(name) or {}
    return set.intersection(*(set(q) for q in ways.values())) if len(ways) == 6 else set()


SEALED_SHARE = 0.01          # of all straight views from its surface; less than that is a hole for a wire, not an opening


def is_sealed(part, shell):
    """True if practically no straight line leads from the surface of the part out of the shell."""
    from core.clearance import _open_ways
    T = np.asarray(part.mesh.triangles)
    order = np.argsort(-np.asarray(part.mesh.area_faces), kind="stable")[:60]
    P = T[order].mean(axis=1)
    D = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    m = shell.mesh
    ways = _open_ways(P, np.repeat(D[None], len(P), axis=0), np.zeros((len(P), 1), np.bool_), np.asarray(m.vertices, float),
                      np.asarray(m.faces, np.int64), np.array([0, len(m.faces)]), m.bounds[:1].copy(), m.bounds[1:].copy())
    return float(ways.sum()) / (len(P) * len(D)) < SEALED_SHARE


def _plan_all(targets, parts, matrix, fixed, attached, locking, centers, carried, plugged):
    """A removal plan for every target. Only targets that cannot come out otherwise get a second
    try in which snap-fit lids may be unclipped, and a third in which parts may be tilted on their
    way out; those steps say so under "snap" and "tilt"."""
    planner = Planner(matrix, fixed, attached, locking, centers, carried, plugged)
    plans = {}
    for t in targets:
        cancel.check()
        plans[t] = planner.plan(t)
    failed = [t for t in targets if not plans[t]["ok"]]
    if not failed:
        return plans
    snaps, tilts = find_snaps(parts, matrix), {}
    loosen = lambda table: {n: ({d: [b for b in bs if b not in snaps[n].get(d, ())] for d, bs in ds.items()}
                                if n in snaps else ds) for n, ds in table.items()}
    free, ride = loosen(matrix), loosen(carried or matrix)
    if snaps:
        planner = Planner(free, fixed, attached, locking, centers, ride, plugged)

    def take():
        """Use the current planner for every target that has no plan yet."""
        for t in [t for t in failed if not plans[t]["ok"]]:
            plan, gone = planner.plan(t), set()
            for s in plan["steps"]:
                moving = [s["part"], *s.get("unit", [])]
                gone |= set(moving)
                way = tilts.get(s["part"])
                if way and way["direction"] == s["direction"] and len(moving) == 1:
                    s["tilt"] = {k: way[k] for k in ("axis", "angle", "shift")}
                    continue
                snap = sorted({b for m in moving for b in snaps.get(m, {}).get(s["direction"], []) if b not in gone})
                if snap:
                    s["snap"] = snap
            if plan["ok"]:
                plans[t] = plan

    take()
    tried, left = set(), MAX_TILT_TRIES
    by_name = {p.name: p for p in parts}
    cables = {c for cs in (plugged or {}).values() for c in cs}
    stay = lambda: {n for n in free if n not in planner.choice}
    while left > 0 and any(not plans[t]["ok"] for t in failed):
        shut = stay()
        want = _in_the_way([t for t in failed if not plans[t]["ok"]], free, shut, attached)
        # a part is worth another try only when something around it has become removable
        todo = [n for n in want if by_name[n].category != "fastener" and n not in tilts and (n, len(shut)) not in tried][:left]
        found = False
        for n in todo:
            cancel.check()
            tried.add((n, len(shut)))
            left -= 1
            crew = [by_name[n]] + [by_name[a] for a, h in attached.items() if h == n
                                   and by_name[a].bom.get("fastener_type") in ("soldered", "pressed")]
            mine = {p.name for p in crew}
            rest = [p for p in parts if p.name not in mine and p.name not in cables]
            solid = [p for p in rest if p.name in fixed or attached.get(p.name, p.name) in shut or attached.get(p.name) in fixed]
            names = {p.name for p in solid}
            way = way_out(crew, solid, [p for p in rest if p.name not in names])
            if way:
                tilts[n], found = way, True
                free = {**free, n: {**free[n], way["direction"]: way["blockers"]}}
        if not found:
            break
        planner = Planner(free, fixed, attached, locking, centers, ride, plugged)
        take()
    return plans


def _in_the_way(targets, matrix, shut, attached):
    """The targets and the parts without a way out that hold them, nearest first."""
    seen, queue = {}, [t for t in targets if t in shut]
    while queue:
        n = queue.pop(0)
        if n in seen:
            continue
        seen[n] = True
        queue += [q for bs in matrix[n].values() for q in sorted({attached.get(b, b) for b in bs}) if q in shut and q not in seen]
    return list(seen)


def is_plug(part):
    return part.category == "fastener" and part.bom.get("fastener_type") == "plug"


def is_wire(part):
    return part.bom.get("fastener_type") == "cable"


def _declared(plug, by_name):
    """Parts named in the parts list under "connects"."""
    return [n for n in re.split(r"\s*;\s*", plug.bom.get("connects") or "") if n in by_name]


def plugged_wires(parts, G):
    """{cable: [its plugs]} for cables whose plug is a part of its own in the CAD file."""
    by_name, out = {p.name: p for p in parts}, {}
    for p in filter(is_plug, parts):
        for n in {*G.neighbors(p.name), *_declared(p, by_name)}:
            if is_wire(by_name[n]):
                out.setdefault(n, []).append(p.name)
    return out


def find_plugs(parts, G, attached):
    """{plug: [parts it connects]}: what the parts list says, else what the plug and its cable touch."""
    by_name = {p.name: p for p in parts}
    out = {}
    for p in filter(is_plug, parts):
        ends = _declared(p, by_name) or [n for n in G.neighbors(p.name) if by_name[n].category != "fastener"]
        out[p.name] = sorted({attached.get(n, n) for n in ends})
    return out


def declare_plugs(parts, G):
    """Write into the parts list what every plug connects, so that it stays known when parts are moved."""
    ends = find_plugs(parts, G, find_attached(parts, G))
    wires = plugged_wires(parts, G)
    for p in filter(is_plug, parts):
        if not p.bom.get("connects"):
            p.bom = {**p.bom, "connects": "; ".join(dict.fromkeys(ends[p.name] + sorted(w for w in wires if p.name in wires[w])))}


def find_attached(parts, G):
    """Glued parts (labels, pads, feet) and soldered parts travel with what they are fixed to."""
    by_name = {p.name: p for p in parts}
    attached, wires = {}, plugged_wires(parts, G)
    for p in parts:
        if is_wire(p) and p.category == "other" and p.name in wires:      # the wires of a battery leave with it
            ends = [n for n in G.neighbors(p.name) if by_name[n].category == "component"]
            if len(ends) == 1:
                attached[p.name] = ends[0]
            continue
        if p.bom.get("fastener_type") in TRAVELS_WITH_SCREW:
            screws = [n for n in G.neighbors(p.name) if by_name[n].bom.get("fastener_type") == "screw"]
            if screws:
                attached[p.name] = max(screws, key=lambda n: (by_name[n].volume, n))
            continue
        if p.bom.get("fastener_type") not in TRAVELS_WITH_HOST:
            continue
        cands = [n for n in G.neighbors(p.name)
                 if G.nodes[n]["category"] != "fastener"
                 and by_name[n].bom.get("fastener_type") not in TRAVELS_WITH_HOST]
        if cands:
            attached[p.name] = max(cands, key=lambda n: by_name[n].volume)
    # a chip drawn as several bodies: a piece that touches only other pieces goes where they go
    loose = [p.name for p in parts if p.name not in attached and p.bom.get("fastener_type") == "soldered"]
    while loose:
        found = {n: next((attached[q] for q in sorted(G.neighbors(n)) if q in attached), None) for n in loose}
        attached.update({n: h for n, h in found.items() if h})
        if not any(found.values()):
            break
        loose = [n for n in loose if not found[n]]
    return attached


def pick_base(parts, touching):
    """The part that stays in place: the biggest one, unless that is a cable, a component or a
    thin loop that nothing is mounted on; then the structure part with the most parts on it."""
    box = lambda p: float(np.prod(np.maximum(p.size, 1e-9)))
    big = max(parts, key=box)
    if big.category in ("structure", "unknown") and big.volume > 0.02 * box(big) and len(touching[big.name]) >= 3:
        return big.name
    frame = [p for p in parts if p.category == "structure" and p.volume > 0.02 * box(p)] or [big]
    return max(frame, key=lambda p: (len(touching[p.name]), p.volume)).name


def stays_with(attached, fixed, parts):
    """Pressed-in and soldered parts of the fixed base are part of the base."""
    kind = {p.name: p.bom.get("fastener_type") for p in parts}
    return set(fixed) | {a for a, h in attached.items() if h in fixed and kind[a] in ("pressed", "soldered")}


def soldered_to(attached, parts):
    """The attached parts that stick out of a board and can catch: {part: board}."""
    kind = {p.name: p.bom.get("fastener_type") for p in parts}
    return {a: h for a, h in attached.items() if kind[a] == "soldered"}


def find_locking(parts, G):
    """locking[part] = fasteners that hold it. A nut or washer on a screw counts as that screw."""
    attached = find_attached(parts, G)
    rides = {a: h for a, h in attached.items() if G.nodes[a]["category"] == "fastener"}
    plugs = find_plugs(parts, G, attached)
    fasteners = [n for n, d in G.nodes(data=True) if d["category"] == "fastener" and n not in rides and n not in plugs]
    holds = {}
    for f, ends in plugs.items():                      # first in the list: disconnect before anything else is undone
        for q in ends:
            holds.setdefault(q, []).append(f)
    for f in fasteners:
        for q in G.nodes[f].get("fastens", []):
            holds.setdefault(q, []).append(f)
    for a, screw in rides.items():
        for q in G.nodes[a].get("fastens", []):
            if screw not in holds.setdefault(q, []) and G.nodes[screw]["category"] == "fastener":
                holds[q].append(screw)
    return {p.name: holds.get(p.name, []) for p in parts if p.category != "fastener"}


LIFT_MM = 2.0               # a part that can be lifted this far without undoing anything is held by nothing


def find_loose(parts, G, plans, attached, plugged):
    """Parts that could be lifted out right away: no fastener, glue, clip or other part holds them.
    Only parts that a plan takes out by themselves are judged, in the direction in which they leave."""
    at = {p.name: i for i, p in enumerate(parts)}
    way = {}
    for plan in plans.values():
        for s in plan["steps"] if plan["ok"] else []:
            if not (s.get("unit") or s.get("module") or s.get("snap") or s.get("tilt")):
                way.setdefault(s["part"], s["direction"])
    # a label or pad that touches nothing else holds nothing
    glue = lambda q: parts[at[q]].bom.get("fastener_type") == "adhesive" and len(G[q]) > 1
    held = lambda n: any(G.nodes[q]["category"] == "fastener" or glue(q) for q in G[n])
    names = [n for n in way if parts[at[n]].category in ("component", "structure") and not held(n)
             and parts[at[n]].bom.get("fastener_type") != "cable"]
    if not names:
        return []
    here = _shrunk([parts[at[n]] for n in names], MESH_TOL_MM + 0.05)
    lifted = []
    for n, m in zip(names, here):
        ax, sg = AXES[way[n]]
        q = m.copy()
        q.apply_translation(np.eye(3)[ax] * sg * LIFT_MM)
        lifted.append(q)
    cables = {c for cs in (plugged or {}).values() for c in cs}
    pairs = [(i, j) for i, n in enumerate(names) for j, p in enumerate(parts)
             if p.name != n and attached.get(p.name) != n and p.name not in cables]
    raw = [p.mesh for p in parts]
    hits = lambda ms: {(int(a), int(b)) for a, b in touching(ms, 0.0, pairs, raw)} if pairs else set()
    caught = {a for a, _ in hits(lifted) - hits(here)}
    return [n for i, n in enumerate(names) if i not in caught]


def find_plugged(parts, G):
    """{part: [cables that touch it]}, fasteners left out. A cable with a plug of its own is not unplugged where
    it touches something: it is listed under its own name only, so that the planner knows that it bends."""
    cables = {p.name for p in parts if is_wire(p)}
    own = set(plugged_wires(parts, G))
    out = {p.name: sorted(c for c in G.neighbors(p.name) if c in cables - own)
           for p in parts if cables and p.category != "fastener" and p.name not in cables}
    return {**out, **{c: [c] for c in own}}


def connected(parts, G, attached, plugged):
    """Components for which the CAD file shows how they are connected: a plug or a cable that touches them."""
    return {n for ends in find_plugs(parts, G, attached).values() for n in ends} | {n for n, cs in plugged.items() if cs}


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
    carried = {}
    matrix = build_blocking_matrix(parts, fixed, set(attached), carried=carried, riders=soldered_to(attached, parts))

    centers = {p.name: p.mesh.bounds.mean(axis=0).tolist() for p in parts}
    planner = Planner(matrix, fixed, attached, locking, centers, carried)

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
