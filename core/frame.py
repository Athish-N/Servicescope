"""
Lines a model up with the X, Y and Z axes.

Removal directions, sizes and depths are measured along the axes. A model that is turned in its file
would get other answers, so its main flat faces are found first and the model is turned to match them.
"""
import itertools

import numpy as np

ALONG = np.cos(np.radians(0.2))       # a face this close to an axis counts as lined up
MIN_SHARE, MIN_GAIN = 0.5, 0.1        # flat area that must fit the new axes, and gain over the old ones
MIN_WALLS = 0.25                      # the same for the walls alone, which must also fit twice as well as before


def _share(N, area, R):
    return float(area[(np.abs(N @ R.T) > ALONG).any(axis=1)].sum() / area.sum())


def find_turn(leaves):
    """leaves: [{geom, matrix}]. The rotation that lines the model up, or None when it already is (or no
    main directions can be found)."""
    rows = [(x["geom"]["surf"]["plane"], x["matrix"][:3, :3]) for x in leaves if len(x["geom"]["surf"]["plane"])]
    if not rows:
        return None
    N = np.vstack([p[:, :3] @ M.T for p, M in rows])
    area = np.concatenate([p[:, 3] for p, _ in rows])
    size = np.linalg.norm(N, axis=1)
    ok = (size > 1e-9) & (area > 0)
    N, area = N[ok] / size[ok, None], area[ok]
    if not len(N):
        return None

    def main(allowed):
        """The direction that carries most flat area, averaged over the faces that share it."""
        best, found = 0.0, None
        for i in np.flatnonzero(allowed)[np.argsort(-area[allowed], kind="stable")][:60]:
            dot = N @ N[i]
            same = (np.abs(dot) > ALONG) & allowed
            total = float(area[same].sum())
            if total > best * (1 + 1e-6):
                best, found = total, ((N[same] * np.sign(dot[same])[:, None]) * area[same, None]).sum(axis=0)
        return None if found is None else found / np.linalg.norm(found)
    a = main(np.ones(len(N), bool))
    b = main(np.abs(N @ a) < np.sin(np.radians(0.2)))
    if b is None:
        return None
    b = b - a * (a @ b)
    b /= np.linalg.norm(b)
    axes = np.array([a, b, np.cross(a, b)])
    # of all ways to name these axes X, Y and Z, the one that turns the model least
    ways = [np.array(s)[:, None] * axes[list(o)] for o in itertools.permutations(range(3))
            for s in itertools.product((1, -1), repeat=3)]
    R = max((w for w in ways if np.linalg.det(w) > 0), key=lambda w: (round(float(np.trace(w)), 6), *w.round(6).ravel()))
    # judged on all flat faces, and on the walls alone: a model that is only turned on its base has a
    # top and bottom that look fine already
    walls = np.abs(N @ a) < np.sin(np.radians(0.2))
    new, old = _share(N, area, R), _share(N, area, np.eye(3))
    if new >= MIN_SHARE and new >= old + MIN_GAIN:
        return R
    new, old = _share(N[walls], area[walls], R), _share(N[walls], area[walls], np.eye(3))
    return R if new >= MIN_WALLS and new >= max(2 * old, old + MIN_GAIN) else None


def degrees(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
