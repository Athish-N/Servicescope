"""
Compiled geometry checks for whole assemblies.

touching()      which pairs of parts are closer than a tolerance (exact triangle distances)
Projection()    what is in the way when a part slides in a straight line

A part sliding along +Z hits another part exactly when, on some line parallel to Z, the other
part has material above the lowest material of the sliding part. So every part is drawn once
into a height map (lowest and highest material per pixel) and each question is one comparison
of two maps. That replaces moving the part in small steps.
Limit: features thinner than about 0.3 mm (pins of connectors, foil) can be missed, because the
moving part is shrunk by 0.15 mm on every side to allow for mesh errors.
"""
import numba as nb
import numpy as np

FINEST_MM = 0.1                  # pixel size of the height maps ...
MAX_PIXELS = 20_000_000          # ... made coarser when an assembly would need more than this


# ---------------------------------------------------------------- triangle distances
@nb.njit(cache=True, inline="always")
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@nb.njit(cache=True)
def _seg_seg(p, q, r, s):
    """Squared distance between segments pq and rs."""
    d1, d2, w = q - p, s - r, p - r
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, w)
    if a <= 1e-14 and e <= 1e-14:
        return _dot(w, w)
    if a <= 1e-14:
        u, v = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = _dot(d1, w)
        if e <= 1e-14:
            v, u = 0.0, min(1.0, max(0.0, -c / a))
        else:
            b = _dot(d1, d2)
            den = a * e - b * b
            u = min(1.0, max(0.0, (b * f - c * e) / den)) if den > 1e-14 * a * e else 0.0
            v = (b * u + f) / e
            if v < 0:
                v, u = 0.0, min(1.0, max(0.0, -c / a))
            elif v > 1:
                v, u = 1.0, min(1.0, max(0.0, (b - c) / a))
    g = w + d1 * u - d2 * v
    return _dot(g, g)


@nb.njit(cache=True)
def _point_plane(p, t):
    """Squared distance from p to triangle t if p projects inside it, else infinity."""
    n = np.cross(t[1] - t[0], t[2] - t[0])
    nn = _dot(n, n)
    if nn < 1e-20:
        return np.inf
    for k in range(3):
        if _dot(np.cross(t[(k + 1) % 3] - t[k], p - t[k]), n) < 0:
            return np.inf
    h = _dot(p - t[0], n)
    return h * h / nn


@nb.njit(cache=True)
def _pierces(p, q, t):
    """True if segment pq passes through triangle t."""
    n = np.cross(t[1] - t[0], t[2] - t[0])
    a, b = _dot(p - t[0], n), _dot(q - t[0], n)
    if a * b >= 0:
        return False
    x = p + (q - p) * (a / (a - b))
    for k in range(3):
        if _dot(np.cross(t[(k + 1) % 3] - t[k], x - t[k]), n) < 0:
            return False
    return True


@nb.njit(cache=True)
def _close(s, t, tol2):
    for k in range(3):
        if _pierces(s[k], s[(k + 1) % 3], t) or _pierces(t[k], t[(k + 1) % 3], s):
            return True
    if tol2 <= 0:
        return False
    for k in range(3):
        if _point_plane(s[k], t) <= tol2 or _point_plane(t[k], s) <= tol2:
            return True
        for m in range(3):
            if _seg_seg(s[k], s[(k + 1) % 3], t[m], t[(m + 1) % 3]) <= tol2:
                return True
    return False


@nb.njit(cache=True)
def _near(T, a, b, lo, hi):
    """Triangles a..b whose box reaches into lo..hi."""
    out = np.empty(b - a, np.int64)
    n = 0
    for i in range(a, b):
        ok = True
        for k in range(3):
            x, y, z = T[i, 0, k], T[i, 1, k], T[i, 2, k]
            if min(x, y, z) > hi[k] or max(x, y, z) < lo[k]:
                ok = False
                break
        if ok:
            out[n] = i
            n += 1
    return out[:n]


@nb.njit(cache=True)
def _pair_touches(T, a0, a1, b0, b1, lo, hi, tol):
    A, B = _near(T, a0, a1, lo, hi), _near(T, b0, b1, lo, hi)
    if len(A) == 0 or len(B) == 0:
        return False
    if len(A) > len(B):
        A, B = B, A
    # sort B into a grid so that only neighbouring triangles are compared
    side = np.maximum(hi - lo, 1e-6)
    per = max(1.0, len(B)) ** (1 / 3)
    ref = (side[0] * side[1] * side[2]) ** (1 / 3)
    dim = np.empty(3, np.int64)
    for k in range(3):
        dim[k] = min(48, max(1, int(per * side[k] / ref)))
    cell = side / dim

    def rng(i, k, grow):
        x, y, z = T[i, 0, k], T[i, 1, k], T[i, 2, k]
        p = int((min(x, y, z) - grow - lo[k]) / cell[k])
        q = int((max(x, y, z) + grow - lo[k]) / cell[k])
        return min(dim[k] - 1, max(0, p)), min(dim[k] - 1, max(0, q))

    count = np.zeros(dim[0] * dim[1] * dim[2] + 1, np.int64)
    items, fill = np.empty(0, np.int64), count
    for turn in range(2):
        for i in B:
            x0, x1 = rng(i, 0, 0.0)
            y0, y1 = rng(i, 1, 0.0)
            z0, z1 = rng(i, 2, 0.0)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    for z in range(z0, z1 + 1):
                        c = (x * dim[1] + y) * dim[2] + z
                        if turn == 0:
                            count[c + 1] += 1
                        else:
                            items[fill[c]] = i
                            fill[c] += 1
        if turn == 0:
            count = np.cumsum(count)
            items = np.empty(count[-1], np.int64)
            fill = count.copy()
    tol2 = tol * tol
    for i in A:
        x0, x1 = rng(i, 0, tol)
        y0, y1 = rng(i, 1, tol)
        z0, z1 = rng(i, 2, tol)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    c = (x * dim[1] + y) * dim[2] + z
                    for q in range(count[c], count[c + 1]):
                        j = items[q]
                        apart = False
                        for k in range(3):
                            if (min(T[i, 0, k], T[i, 1, k], T[i, 2, k]) - tol > max(T[j, 0, k], T[j, 1, k], T[j, 2, k])
                                    or min(T[j, 0, k], T[j, 1, k], T[j, 2, k]) - tol > max(T[i, 0, k], T[i, 1, k], T[i, 2, k])):
                                apart = True
                                break
                        if not apart and _close(T[i], T[j], tol2):
                            return True
    return False


@nb.njit(cache=True, parallel=True)
def _pairs_touch(T, at, bounds, P, tol):
    out = np.zeros(len(P), np.bool_)
    for n in nb.prange(len(P)):
        a, b = P[n]
        lo = np.maximum(bounds[a, 0], bounds[b, 0]) - tol
        hi = np.minimum(bounds[a, 1], bounds[b, 1]) + tol
        out[n] = _pair_touches(T, at[a], at[a + 1], at[b], at[b + 1], lo, hi, tol)
    return out


def _stack(meshes):
    tri = [np.asarray(m.vertices)[np.asarray(m.faces)] for m in meshes]
    at = np.cumsum([0] + [len(t) for t in tri])
    T = np.ascontiguousarray(np.concatenate(tri)) if tri else np.empty((0, 3, 3))
    return T, at, np.array([m.bounds for m in meshes])


def box_pairs(bounds, tol):
    """Index pairs a < b whose bounding boxes are within tol of each other."""
    out = []
    for a in range(len(bounds)):
        r = bounds[a + 1:]
        ok = np.all((r[:, 0] <= bounds[a, 1] + tol) & (bounds[a, 0] - tol <= r[:, 1]), axis=1)
        out.append(np.stack([np.full(ok.sum(), a), np.flatnonzero(ok) + a + 1], axis=1))
    return np.concatenate(out).astype(np.int64) if out else np.empty((0, 2), np.int64)


def touching(meshes, tol, pairs=None, others=None):
    """Pairs of meshes with a gap of at most tol (0 = surfaces cross). With `others`, pairs are
    (index in meshes, index in others)."""
    T, at, bounds = _stack(list(meshes) + list(others or []))
    if pairs is None:
        pairs = box_pairs(bounds, tol)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if not len(pairs):
        return pairs
    look = pairs + np.array([0, len(meshes)]) if others is not None else pairs
    return pairs[_pairs_touch(T, at, bounds, look, float(tol))]


# ---------------------------------------------------------------- height maps
@nb.njit(cache=True, nogil=True)
def _draw(V, F, px, i0, j0, ni, nj, lo, hi):
    """Lowest and highest material per pixel. V columns: across, across, along the move."""
    for f in F:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(den) < 1e-12:
            continue                                   # seen edge-on: its neighbours cover it
        p0 = max(i0, int(np.ceil(min(a[0], b[0], c[0]) / px - 0.5)))
        p1 = min(i0 + ni - 1, int(np.floor(max(a[0], b[0], c[0]) / px - 0.5)))
        q0 = max(j0, int(np.ceil(min(a[1], b[1], c[1]) / px - 0.5)))
        q1 = min(j0 + nj - 1, int(np.floor(max(a[1], b[1], c[1]) / px - 0.5)))
        for i in range(p0, p1 + 1):
            x = (i + 0.5) * px - a[0]
            for j in range(q0, q1 + 1):
                y = (j + 0.5) * px - a[1]
                u = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / den
                v = (y * (b[0] - a[0]) - x * (b[1] - a[1])) / den
                if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
                    continue
                h = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                k = (i - i0) * nj + (j - j0)
                if h < lo[k]:
                    lo[k] = h
                if h > hi[k]:
                    hi[k] = h


@nb.njit(cache=True, parallel=True)
def _draw_all(V, vat, F, fat, px, win, at, lo, hi):
    for p in nb.prange(len(win)):
        s = slice(at[p], at[p + 1])
        _draw(V[vat[p]:vat[p + 1]], F[fat[p]:fat[p + 1]], px, win[p, 0], win[p, 1], win[p, 2], win[p, 3], lo[s], hi[s])


@nb.njit(cache=True, parallel=True)
def _blocked(Q, start, sign, wa, aa, la, ha, wb, ab, lb, hb):
    out = np.zeros(len(Q), np.bool_)
    for n in nb.prange(len(Q)):
        p, q = Q[n]
        i0, i1 = max(wa[p, 0], wb[q, 0]), min(wa[p, 0] + wa[p, 2], wb[q, 0] + wb[q, 2])
        j0, j1 = max(wa[p, 1], wb[q, 1]), min(wa[p, 1] + wa[p, 3], wb[q, 1] + wb[q, 3])
        for i in range(i0, i1):
            x = aa[p] + (i - wa[p, 0]) * wa[p, 3] - wa[p, 1]
            y = ab[q] + (i - wb[q, 0]) * wb[q, 3] - wb[q, 1]
            for j in range(j0, j1):
                if (hb[y + j] > la[x + j] + start[n]) if sign[n] > 0 else (lb[y + j] < ha[x + j] - start[n]):
                    out[n] = True
                    break
            if out[n]:
                break
    return out


class Maps:
    """Height maps of a list of (vertices, faces), looking along the third column."""
    def __init__(self, shapes, px):
        self.px = px
        lo = np.array([v[:, :2].min(axis=0) if len(v) else [0, 0] for v, _ in shapes]).reshape(-1, 2)
        hi = np.array([v[:, :2].max(axis=0) if len(v) else [0, 0] for v, _ in shapes]).reshape(-1, 2)
        a, b = np.floor(lo / px).astype(np.int64), np.ceil(hi / px).astype(np.int64)
        self.win = np.hstack([a, np.maximum(b - a, 1)])
        self.at = np.concatenate([[0], np.cumsum(self.win[:, 2] * self.win[:, 3])]).astype(np.int64)
        self.lo = np.full(self.at[-1], np.inf, np.float32)
        self.hi = np.full(self.at[-1], -np.inf, np.float32)
        vat = np.cumsum([0] + [len(v) for v, _ in shapes])
        fat = np.cumsum([0] + [len(f) for _, f in shapes])
        V = np.ascontiguousarray(np.concatenate([v for v, _ in shapes]), dtype=float)
        F = np.ascontiguousarray(np.concatenate([f for _, f in shapes]), dtype=np.int64)
        _draw_all(V, vat, F, fat, px, self.win, self.at, self.lo, self.hi)

    def blocked_by(self, other, pairs, start, sign):
        """For each (i here, j there): does i, moving by at least `start` in `sign`, hit j?"""
        return _blocked(np.asarray(pairs, np.int64).reshape(-1, 2), np.asarray(start, float),
                        np.asarray(sign, np.int64), self.win, self.at, self.lo, self.hi,
                        other.win, other.at, other.lo, other.hi)


def pixel_size(bounds):
    """One size for the whole assembly: fine, unless that needs too much memory."""
    d = np.maximum(bounds[:, 1] - bounds[:, 0], 0.01)
    area = max(float((d[:, i] * d[:, j]).sum()) for i, j in ((1, 2), (0, 2), (0, 1)))
    return max(FINEST_MM, float(np.sqrt(area / MAX_PIXELS)))
