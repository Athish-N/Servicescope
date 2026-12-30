"""
Join the pieces of a bought-in unit into one part.

CAD libraries draw a servo as a case, gears, a motor and a board, and a circuit board as dozens
of chips. A technician replaces the whole thing, so it must count as one part. The STEP product
tree shows what belongs together. An assembly is joined when
  - it is a circuit board: it holds a board and chips, or many chips
  - its own name says it is a bought-in unit (servo, stepper, fan, power supply ...)
and it does not contain brackets or housings of its own. Screws and spacers stay separate,
because they have to be undone, unless they are inside the unit.
"""
import re

import numpy as np
import trimesh

from core.classify import name_rule
from core.loader import Part

UNIT = re.compile(r"\b(servo|stepper|nema ?\d+|motor|fan|blower|pump|psu|power supply|ssr|relay|battery|switch|"
                  r"camera|sensor|display|lcd|screen|keyboard|raspberry( pi)?|arduino|speaker|bearing|solenoid|"
                  r"linear rail|carriage|encoder|connector|socket|inlet|usb|filter|compressor|valve)s?\b", re.I)
MAX_SHARE = 0.6             # a "unit" that spans most of the product is the product


def _placed(leaf, inv):
    """Geometry of a leaf in the frame of the first leaf."""
    M = inv @ leaf.matrix
    R, t, s = M[:3, :3], M[:3, 3], leaf.geom["surf"]
    cyl, plane = s["cyl"].copy(), s["plane"].copy()
    cyl[:, 1:4] = cyl[:, 1:4] @ R.T
    cyl[:, 4:7] = cyl[:, 4:7] @ R.T + t
    plane[:, :3] = plane[:, :3] @ R.T
    faces = leaf.geom["faces"]
    return {"verts": leaf.geom["verts"] @ R.T + t, "faces": faces if np.linalg.det(R) > 0 else faces[:, ::-1],
            "surf": {"cyl": cyl, "plane": plane, "n_faces": s["n_faces"]}}


def _join(leaves, name, memo):
    inv = np.linalg.inv(leaves[0].matrix)
    key = tuple((id(x.geom), tuple((inv @ x.matrix).round(3).ravel())) for x in leaves)
    if key not in memo:
        g = [_placed(x, inv) for x in leaves]
        off = np.cumsum([0] + [len(x["verts"]) for x in g[:-1]])
        memo[key] = {"verts": np.vstack([x["verts"] for x in g]),
                     "faces": np.vstack([x["faces"] + o for x, o in zip(g, off)]),
                     "surf": {"cyl": np.vstack([x["surf"]["cyl"] for x in g]),
                              "plane": np.vstack([x["surf"]["plane"] for x in g]),
                              "n_faces": sum(x["surf"]["n_faces"] for x in g)}}
    g, M = memo[key], leaves[0].matrix
    faces = g["faces"] if np.linalg.det(M[:3, :3]) > 0 else g["faces"][:, ::-1]
    mesh = trimesh.Trimesh(g["verts"] @ M[:3, :3].T + M[:3, 3], faces, process=False)
    shape = None
    if all(x.shape is not None for x in leaves):
        import cadquery as cq
        shape = cq.Compound.makeCompound([x.shape for x in leaves])
    return Part(0, name, shape, mesh, {}, leaves[0].path, "", g, M, members=[x.name for x in leaves],
                turn=leaves[0].turn)


def join_units(parts):
    """Returns (new part list, {unit name: number of pieces}). Parts with a BOM row are left alone."""
    rule = {id(p): name_rule(p.name) for p in parts}
    nodes = {}
    for p in parts:
        for depth, (node, name) in enumerate(zip(p.nodes, p.path)):
            nodes.setdefault(node, (depth, name, []))[2].append(p)
    lo, hi = np.min([p.bounds[0] for p in parts], axis=0), np.max([p.bounds[1] for p in parts], axis=0)
    whole = float(np.max(hi - lo))
    taken, joined, memo = set(), [], {}
    for depth, name, leaves in sorted(nodes.values(), key=lambda x: x[0]):
        if len(leaves) < 2 or any(id(p) in taken or p.bom for p in leaves):
            continue
        low, high = np.min([p.bounds[0] for p in leaves], axis=0), np.max([p.bounds[1] for p in leaves], axis=0)
        if float(np.max(high - low)) > MAX_SHARE * whole:
            continue
        kinds = [rule[id(p)] for p in leaves]
        what = lambda k: "" if k is None else (k["fastener_type"] or k["category"])
        loose = [p for p, k in zip(leaves, kinds) if what(k) in ("screw", "nut", "washer", "clip", "rivet")
                 or (k and k["word"] in ("spacer", "spacers", "standoff", "standoffs"))]
        loose = [p for p in loose if not (np.all(p.bounds[0] > low + 0.2) and np.all(p.bounds[1] < high - 0.2))]
        kept = {id(p) for p in loose}
        body = [p for p in leaves if id(p) not in kept]
        inner = [what(rule[id(p)]) for p in body]
        chips = inner.count("soldered")
        board = any(rule[id(p)] and rule[id(p)]["material"] == "FR4" for p in body)
        own = name_rule(name)
        is_board = chips >= 3 and (board or chips >= 0.5 * len(body)) and "structure" not in inner
        is_unit = own and own["category"] == "component" and UNIT.search(own["word"]) and "structure" not in inner
        if len(body) >= 2 and (is_board or is_unit):
            unit = _join(body, name, memo)
            if is_board and not is_unit:
                unit.hint = {"category": "component", "material": "FR4", "label": "Circuit board",
                             "reason": f"assembly of {len(body)} electronic parts on one board"}
            else:
                unit.hint = {"category": "component", "material": own["material"], "label": own["word"].title(),
                             "reason": f"assembly named '{own['word']}', {len(body)} pieces"}
            taken |= {id(p) for p in body}
            joined.append((parts.index(body[0]), unit))
    if not joined:
        return parts, {}
    at = dict(joined)
    out, used, sizes = [], {p.name for p in parts if id(p) not in taken}, {}
    for i, p in enumerate(parts):
        p = at.get(i) or (None if id(p) in taken else p)
        if p is None:
            continue
        if p.members:
            stem, k = p.name, 1
            while p.name in used:
                k += 1
                p.name = f"{stem}#{k}"
            used.add(p.name)
            sizes[p.name] = len(p.members)
        p.idx = len(out)
        out.append(p)
    return out, sizes


def load_for_bom(step, bom, tol=0.1, shapes=False):
    """Load an assembly for a parts list written by an earlier run, which may list joined units."""
    from core.loader import load_assembly
    parts, _ = load_assembly(step, bom, tol=tol, shapes=shapes)
    return join_listed(parts, bom)[0]


def join_listed(parts, bom):
    """Join bought-in units when the parts list names them. Returns (parts, rows that match no part)."""
    from core.loader import _match_bom, read_bom
    rows = read_bom(bom)
    unused = lambda ps: set(rows) - {_match_bom(p.name, rows) for p in ps}
    left = unused(parts)
    if left:
        kept, order = [p.bom for p in parts], [p.idx for p in parts]
        for p in parts:
            p.bom = {}
        joined, units = join_units(parts)
        if units and len(unused(joined)) < len(left):
            for p in joined:
                p.bom = rows.get(_match_bom(p.name, rows), {})
            return joined, sorted(unused(joined))
        for p, b, i in zip(parts, kept, order):
            p.bom, p.idx = b, i
    return parts, sorted(left)
