"""
Collision helpers shared by contacts.py and removal.py.

Each part's collision model is built once and then only moved, which is much faster than
rebuilding it for every step of every removal check.
"""
import numpy as np

try:
    import fcl
    from trimesh.collision import mesh_to_BVH
except Exception as e:  # python-fcl missing
    raise RuntimeError("FCL collision engine not available. Install it with: "
                       "pip install python-fcl") from e

_HIT = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)
_NO_TURN = np.eye(3)


class Body:
    """A mesh that can be slid around and tested against other bodies."""

    def __init__(self, mesh):
        self.obj = fcl.CollisionObject(mesh_to_BVH(mesh), fcl.Transform())

    def hits(self, other, shift=None):
        self.obj.setTransform(fcl.Transform(_NO_TURN, np.zeros(3) if shift is None else shift))
        res = fcl.CollisionResult()
        fcl.collide(self.obj, other.obj, _HIT, res)
        return bool(res.is_collision)

    def distance(self, other):
        self.obj.setTransform(fcl.Transform())
        res = fcl.DistanceResult()
        return float(fcl.distance(self.obj, other.obj, fcl.DistanceRequest(), res))


def inset(mesh, e):
    """Copy of the mesh with every face moved e mm into the material.

    Outer surfaces shrink and holes grow, so parts that only touch no longer collide. Scaling
    the part towards its centre would be wrong for rings: it makes the hole smaller."""
    e = min(e, 0.2 * float(np.min(np.maximum(mesh.extents, 1e-6))))
    n_v = len(mesh.vertices)
    N = np.asarray(mesh.face_normals)
    A, b = np.zeros((n_v, 3, 3)), np.zeros((n_v, 3))
    area = np.asarray(mesh.area_faces)
    top = np.zeros(n_v)
    np.maximum.at(top, mesh.faces.ravel(), np.repeat(area, 3))
    for k in range(3):
        idx = mesh.faces[:, k]
        # weights are relative to the largest face at the same vertex: the narrow facets of a small
        # hole must still count next to a large flat face, or the hole would not grow
        w = np.maximum(area / np.maximum(top[idx], 1e-12), 0.05)
        np.add.at(A, idx, w[:, None, None] * N[:, :, None] * N[:, None, :])
        np.add.at(b, idx, -e * w[:, None] * N)
    # smallest move that shifts all faces around the vertex by e (least squares)
    d = np.einsum("nij,nj->ni", np.linalg.pinv(A, rcond=1e-3, hermitian=True), b)
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d *= np.minimum(1.0, 3 * e / np.maximum(length, 1e-12))
    out = mesh.copy()
    out.vertices = mesh.vertices + d
    return out
