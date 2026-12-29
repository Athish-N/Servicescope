"""
Finds a way out for a part that cannot leave in a straight line: shift it, tilt it, then pull.

Typical cases are a cover with tabs on one side, or a battery held under a lip at one end. The
part is moved in one upright plane (two shifts and one rotation) in small steps. Every step is
checked for collisions with the parts that cannot be taken away. Once a straight pull is free
the search stops. Everything else the part meets on that path has to come off first.

This is only tried when a component has no other way out, and the step says what was done.
"""
import heapq
import itertools

import fcl
import numpy as np
import trimesh

from core.collide import Body, inset

MAX_SHIFT_MM = 12.0         # how far the part is shifted before it is pulled out
MAX_TILT_DEG = 45.0
MAX_STATES = 2500           # positions tried per part and plane (a count, not a time limit: same file, same result)
AXES6 = {"+X": (0, 1), "-X": (0, -1), "+Y": (1, 1), "-Y": (1, -1), "+Z": (2, 1), "-Z": (2, -1)}


def _turn(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[a, a] = R[b, b] = c
    R[a, b], R[b, a] = -s, s
    return R


class _Mover:
    def __init__(self, mesh, centre):
        m = mesh.copy()
        m.vertices = m.vertices - centre
        self.body, self.centre, self.v = Body(m), centre, np.asarray(m.vertices)

    def place(self, R, shift):
        self.body.obj.setTransform(fcl.Transform(R, self.centre + shift))

    def hits(self, other):
        res = fcl.CollisionResult()
        fcl.collide(self.body.obj, other.obj, _ONE, res)
        return bool(res.is_collision)


_ONE = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)


def way_out(moving, solid, others, inset_mm=0.15):
    """moving: the part to free and whatever is soldered to it. solid: parts that stay whatever happens. others: parts that could be
    taken away first. Returns {"direction", "axis", "angle", "shift", "blockers"} or None."""
    whole = np.array([p.mesh.bounds for p in moving])
    low, high = whole[:, 0].min(axis=0), whole[:, 1].max(axis=0)
    centre, size = (low + high) / 2, np.maximum(high - low, 1e-6)
    bodies = {p.name: Body(p.mesh) for p in solid}
    bounds = {p.name: p.mesh.bounds for p in solid}
    me = None
    for e in (inset_mm, 0.5):                          # a tight fit may overlap a little in the CAD file
        me = _Mover(trimesh.util.concatenate([inset(p.mesh, e) for p in moving]), centre)
        me.place(np.eye(3), np.zeros(3))
        if not any(me.hits(b) for b in bodies.values()):
            break
    else:
        return None

    def free(R, shift, among=None):
        w = me.v @ R.T + centre + shift
        lo, hi = w.min(axis=0), w.max(axis=0)
        me.place(R, shift)
        return not any(np.all(lo < bounds[n][1]) and np.all(hi > bounds[n][0]) and me.hits(bodies[n])
                       for n in (among or bodies))

    everything = np.array([p.mesh.bounds for p in solid])
    low, high = everything[:, 0].min(axis=0), everything[:, 1].max(axis=0)

    def pull(R, shift, d):
        """True if the part can be pulled straight out along d from here."""
        k, sg = AXES6[d]
        w = me.v @ R.T + centre + shift
        far = (high[k] - w[:, k].min()) if sg > 0 else (w[:, k].max() - low[k])
        step = np.zeros(3)
        for t in np.arange(1.0, far + 1.0, 1.0):
            step[k] = sg * t
            if not free(R, shift + step):
                return False
        return True

    best = None
    # tilt about the longest side first: that needs the smallest angle
    for axis in np.argsort(size):
        a, b = [k for k in range(3) if k != axis]
        reach = 0.5 * float(np.hypot(size[a], size[b]))
        turn = max(1.0, float(np.degrees(1.0 / max(reach, 1.0))))          # the edge moves about 1 mm
        grid = lambda s: (np.array([s[0] if k == a else s[1] if k == b else 0.0 for k in range(3)], float), s[2] * turn)
        start = (0, 0, 0)
        seen, heap, count = {start: None}, [(0.0, 0, start)], itertools.count(1)
        tried = 0
        while heap and tried < MAX_STATES:
            cost, _, s = heapq.heappop(heap)
            shift, deg = grid(s)
            R = _turn(axis, deg)
            tried += 1
            # the pull is the slow check: do it on a coarse part of the grid
            if s != start and (s[0] + s[1] + 2 * s[2]) % 3 == 0:
                for d in [d for d in AXES6 if AXES6[d][0] != axis]:
                    if pull(R, shift, d):
                        path = []
                        while s is not None:
                            path.append(s)
                            s = seen[s]
                        best = (cost, axis, d, [grid(q) for q in reversed(path)])
                        break
                if best:
                    break
            for move in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = tuple(x + y for x, y in zip(s, move))
                if q in seen or max(abs(q[0]), abs(q[1])) > MAX_SHIFT_MM or abs(q[2]) * turn > MAX_TILT_DEG:
                    continue
                shift2, deg2 = grid(q)
                # halfway as well, so that thin walls are not jumped over
                if free(_turn(axis, (deg + deg2) / 2), (shift + shift2) / 2) and free(_turn(axis, deg2), shift2):
                    seen[q] = s
                    heapq.heappush(heap, (cost + 1, next(count), q))
        if best:
            break
    if not best:
        return None

    _, axis, d, path = best
    k, sg = AXES6[d]
    shift, deg = path[-1]
    R = _turn(axis, deg)
    w = me.v @ R.T + centre + shift
    lo, hi = np.minimum(low, w.min(axis=0)), np.maximum(high, w.max(axis=0))
    if others:
        ob = np.array([p.mesh.bounds for p in others])
        lo, hi = np.minimum(lo, ob[:, 0].min(axis=0)), np.maximum(hi, ob[:, 1].max(axis=0))
    far = (hi[k] - w[:, k].min()) if sg > 0 else (w[:, k].max() - lo[k])
    way = [(_turn(axis, g), s) for s, g in path]
    for t in np.arange(1.0, far + 1.0, 1.0):
        step = np.zeros(3)
        step[k] = sg * t
        way.append((R, shift + step))
    blockers = set()
    cand = {p.name: (Body(p.mesh), p.mesh.bounds) for p in others}
    for Rq, sq in way:
        w = me.v @ Rq.T + centre + sq
        lo, hi = w.min(axis=0), w.max(axis=0)
        me.place(Rq, sq)
        for n, (body, bb) in cand.items():
            if n not in blockers and np.all(lo < bb[1]) and np.all(hi > bb[0]) and me.hits(body):
                blockers.add(n)
    return {"direction": d, "axis": "XYZ"[axis], "angle": round(abs(deg), 1),
            "shift": round(float(np.linalg.norm(shift)), 1), "blockers": sorted(blockers)}
