"""
Fast STEP reader for large assemblies.

OpenCascade builds shapes on one CPU core, which takes minutes for big files. Here the file is
split instead:
  - a small "skeleton" file keeps the product tree, names and positions, with a tiny numbered
    ball in place of every solid; it is read normally, so all STEP dialects keep working
  - the real solids go into several small files that worker processes read, mesh and measure
Repeated parts are meshed once. Geometry this cannot split stays in the skeleton and is read
the normal way. A part without readable geometry is returned with geom None, so that it can be reported.
"""
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numba as nb
import numpy as np

from core import cancel

ANGLE = 0.5                       # rad between facets; the distance error is limited by tol anyway
SPLIT_FROM_BYTES = 8_000_000      # smaller files are faster without worker processes
SOLIDS = rb"MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP|SHELL_BASED_SURFACE_MODEL"
TREE = (rb"NEXT_ASSEMBLY_USAGE_OCCURRENCE|SHAPE_DEFINITION_REPRESENTATION|"
        rb"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION|SHAPE_REPRESENTATION_RELATIONSHIP|"
        rb"PRODUCT_RELATED_PRODUCT_CATEGORY|APPLICATION_PROTOCOL_DEFINITION")
BALL_Y, BALL_Z = 7.0, 3.0         # position that marks a ball as one of ours


# ---------------------------------------------------------------- text level
@nb.njit(cache=True)
def _scan(d, start):
    """Positions of all entities and references. Skips strings and comments."""
    n = len(d)
    cap = d[start:].size // 12 + 16
    ids, beg, end = np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap, np.int64)
    ptr = np.empty(cap + 1, np.int64)
    refs = np.empty(d[start:].size // 3 + 16, np.int64)
    ne = nr = 0
    i, inside, first = start, False, 0
    while i < n:
        c = d[i]
        if c == 39:                                    # 'string'
            i += 1
            while i < n and d[i] != 39:
                i += 1
        elif c == 47 and i + 1 < n and d[i + 1] == 42:  # /* comment */
            i += 2
            while i + 1 < n and not (d[i] == 42 and d[i + 1] == 47):
                i += 1
            i += 1
        elif c == 35:                                  # #123
            v, j = 0, i + 1
            while j < n and 48 <= d[j] <= 57:
                v = v * 10 + (d[j] - 48)
                j += 1
            if inside:
                refs[nr] = v
                nr += 1
            else:
                inside, first = True, i
                ids[ne] = v
                ptr[ne] = nr
            i = j - 1
        elif c == 59:                                  # ;
            if inside:
                beg[ne], end[ne] = first, i + 1
                ne += 1
                inside = False
        i += 1
    ptr[ne] = nr
    return ids[:ne].copy(), beg[:ne].copy(), end[:ne].copy(), ptr[:ne + 1].copy(), refs[:nr].copy()


@nb.njit(cache=True)
def _closure(seeds, ptr, refs, row, stop, mark, stamp):
    """Rows reachable from the seeds, without going below rows where stop is set."""
    out = [np.int64(0) for _ in range(0)]
    for s in seeds:
        if mark[s] != stamp:
            mark[s] = stamp
            out.append(s)
    k = 0
    while k < len(out):
        e = out[k]
        k += 1
        if stop[e]:
            continue
        for q in range(ptr[e], ptr[e + 1]):
            r = refs[q]
            if r < len(row):
                t = row[r]
                if t >= 0 and mark[t] != stamp:
                    mark[t] = stamp
                    out.append(t)
    return np.array(out, dtype=np.int64) if len(out) else np.empty(0, np.int64)


class _File:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        at = self.data.find(b"DATA;")
        if at < 0:
            raise ValueError("no DATA section")
        self.header = self.data[:at + 5]
        arr = np.frombuffer(self.data, np.uint8)
        self.ids, self.beg, self.end, self.ptr, self.refs = _scan(arr, at + 5)
        if not len(self.ids):
            raise ValueError("no entities")
        self.row = np.full(int(self.ids.max()) + 1, -1, np.int64)
        self.row[self.ids] = np.arange(len(self.ids))
        self.mark = np.zeros(len(self.ids), np.int64)
        self.stamp = 0

    def rows_of_type(self, names):
        """Rows of simple entities of these types, and complex ones that contain them."""
        found = [int(m.group(1)) for m in re.finditer(rb"#(\d+)\s*=\s*(?:" + names + rb")\s*\(", self.data)]
        found += [int(m.group(1)) for m in
                  re.finditer(rb"#(\d+)\s*=\s*\([^;]*?\b(?:" + names + rb")\s*\(", self.data)]
        found = np.array(sorted({i for i in found if i < len(self.row)}), np.int64)
        rows = self.row[found] if len(found) else np.empty(0, np.int64)
        return rows[rows >= 0]

    def reach(self, seeds, stop):
        self.stamp += 1
        return _closure(np.asarray(seeds, np.int64), self.ptr, self.refs, self.row, stop, self.mark, self.stamp)

    def text(self, rows):
        d, b, e = self.data, self.beg, self.end
        return b"\n".join(d[b[r]:e[r]] for r in np.sort(rows).tolist())


def _ball(next_id, k):
    """A numbered unit ball: the number is its x position, so it survives any unit."""
    i = next_id
    return i + 9, (
        f"#{i}=CARTESIAN_POINT('',({10.0 * (k + 1)},{BALL_Y},{BALL_Z}));\n#{i + 1}=DIRECTION('',(0.,0.,1.));\n"
        f"#{i + 2}=DIRECTION('',(1.,0.,0.));\n#{i + 3}=AXIS2_PLACEMENT_3D('',#{i},#{i + 1},#{i + 2});\n"
        f"#{i + 4}=SPHERICAL_SURFACE('',#{i + 3},1.);\n"
        f"#{i + 5}=CARTESIAN_POINT('',({10.0 * (k + 1)},{BALL_Y},{BALL_Z + 1}));\n"
        f"#{i + 6}=VERTEX_POINT('',#{i + 5});\n#{i + 7}=VERTEX_LOOP('',#{i + 6});\n"
        f"#{i + 8}=FACE_BOUND('',#{i + 7},.T.);\n"), i + 4, i + 8


def split(path, folder, workers):
    """Write skeleton + solid files. Returns (skeleton path, [files], {solid number: pieces})."""
    f = _File(path)
    none = np.zeros(len(f.ids), np.bool_)
    solids = f.rows_of_type(SOLIDS)
    is_solid = none.copy()
    is_solid[solids] = True
    tree = f.reach(f.rows_of_type(TREE), is_solid)
    used = tree[is_solid[tree]]                          # solids that belong to a product
    if not len(used):
        raise ValueError("no solids that can be split off")

    # unit context of every solid = last reference of the representation that lists it
    context = {}
    for r in tree.tolist():
        if is_solid[r]:
            continue
        a, b = f.ptr[r], f.ptr[r + 1]
        if b - a >= 2:
            for q in f.row[f.refs[a:b - 1]].tolist():
                if q >= 0 and is_solid[q]:
                    context[q] = int(f.refs[b - 1])
    used = np.array([r for r in np.sort(used).tolist() if r in context], np.int64)
    keep = tree[~np.isin(tree, used)]

    next_id = int(f.ids.max()) + 1
    out = [f.header, f.text(keep)]
    for k, r in enumerate(used.tolist()):
        next_id, txt, surf, bound = _ball(next_id, k)
        out.append((f"{txt}#{next_id}=ADVANCED_FACE('',(#{bound}),#{surf},.T.);\n"
                    f"#{next_id + 1}=CLOSED_SHELL('',(#{next_id}));\n"
                    f"#{f.ids[r]}=MANIFOLD_SOLID_BREP('',#{next_id + 1});").encode())
        next_id += 2
    out.append(b"ENDSEC;\nEND-ISO-10303-21;\n")
    skeleton = Path(folder) / "skeleton.step"
    skeleton.write_bytes(b"\n".join(out))

    # pieces of work: (solid number, extra text, id of the shape, its rows). A solid that is much
    # bigger than the others is cut into groups of faces, or one core would do all the work.
    reach = [f.reach([r], none) for r in used.tolist()]
    # Size is counted in bytes: one spline with thousands of points is slow but only one entity.
    length = f.end - f.beg
    size = lambda rows: int(length[rows].sum())
    bulk = [size(x) for x in reach]
    limit = max(1_000_000, sum(bulk) / (workers * 4))
    work, pieces = [], {}
    for k, r in enumerate(used.tolist()):
        faces = _faces(f, r) if bulk[k] > 1.5 * limit else []
        n = min(len(faces) // 4, int(np.ceil(1.5 * bulk[k] / limit)))
        if n < 2:
            work.append((k, "", int(f.ids[r]), reach[k]))
        else:
            each = np.cumsum([size(f.reach([x], none)) for x in faces])
            cut = np.unique(np.searchsorted(each, each[-1] * np.arange(1, n) / n))
            groups = [g for g in np.split(np.array(faces), cut) if len(g)]
            n = len(groups)
            for part in groups:
                text = (f"#{next_id}=OPEN_SHELL('',({','.join('#%d' % f.ids[x] for x in part)}));\n"
                        f"#{next_id + 1}=SHELL_BASED_SURFACE_MODEL('',(#{next_id}));\n")
                work.append((k, text, next_id + 1, f.reach(part, none)))
                next_id += 2
        pieces[k] = max(1, n)

    # share them out by size, biggest first
    cost = np.array([size(x[3]) for x in work])
    n_bins = max(1, min(len(work), workers * 4))
    bins, load = [[] for _ in range(n_bins)], np.zeros(n_bins)
    for w in np.argsort(-cost).tolist():
        b = int(np.argmin(load))
        bins[b].append(work[w])
        load[b] += cost[w]
    jobs = []
    for n in np.argsort(-load).tolist():
        ctx = f.row[[context[int(used[x[0]])] for x in bins[n]]]
        rows = np.unique(np.concatenate([x[3] for x in bins[n]] + [f.reach(ctx, none)]))
        wrap = "\n".join(f"#{next_id + j}=SHAPE_REPRESENTATION('solid {k}',(#{shape}),#{context[int(used[k])]});\n{text}"
                         for j, (k, text, shape, _) in enumerate(bins[n]))
        file = Path(folder) / f"solids_{n}.step"
        file.write_bytes(b"\n".join([f.header, wrap.encode(), f.text(rows), b"ENDSEC;\nEND-ISO-10303-21;\n"]))
        jobs.append(str(file))
    return skeleton, jobs, pieces


def _faces(f, r):
    """Rows of the faces of a simple solid, or [] when it is something else."""
    text = lambda x: f.data[f.beg[x]:f.end[x]].split(b"=", 1)[1].strip()
    if not text(r).startswith(b"MANIFOLD_SOLID_BREP") or f.ptr[r + 1] - f.ptr[r] != 1:
        return []
    shell = f.row[f.refs[f.ptr[r]]]
    if shell < 0 or not text(shell).startswith(b"CLOSED_SHELL"):
        return []
    faces = f.row[f.refs[f.ptr[shell]:f.ptr[shell + 1]]]
    return faces.tolist() if (faces >= 0).all() else []


# ---------------------------------------------------------------- shapes
def measure(shape, tol, folder):
    """Mesh a shape and describe its surfaces. Returns a dict of plain numbers and arrays."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    BRepMesh_IncrementalMesh(shape, tol, False, ANGLE, True)
    stl = str(Path(folder) / f"m{os.getpid()}.stl")
    w = StlAPI_Writer()
    w.ASCIIMode = False
    Path(stl).unlink(missing_ok=True)
    tri = np.empty((0, 3, 3))
    if w.Write(shape, stl) and Path(stl).is_file():
        raw = np.fromfile(stl, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
        tri = raw["v"].astype(float)
    Path(stl).unlink(missing_ok=True)
    pts = tri.reshape(-1, 3)
    if len(pts):
        _, first, inv = np.unique(np.round(pts, 4), axis=0, return_index=True, return_inverse=True)
        verts, faces = pts[first], inv.reshape(-1, 3)
        ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        faces = faces[ok]
    else:
        verts, faces = np.empty((0, 3)), np.empty((0, 3), int)
    return {"verts": verts, "faces": faces, "surf": _surfaces(shape)}


def _surfaces(shape):
    """Cylinders and planes: the raw material for recognising parts by shape.
    cyl: rows of [radius, axis x y z, point x y z, area, length, 1 if a hole else 0]
    plane: rows of [normal x y z, area]"""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    cyl, plane, n = [], [], 0
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        face = TopoDS.Face_s(e.Current()) if hasattr(TopoDS, "Face_s") else TopoDS.Face(e.Current())
        e.Next()
        n += 1
        try:
            s = BRepAdaptor_Surface(face, True)
            kind = s.GetType()
            back = face.Orientation() == TopAbs_REVERSED
            if kind == GeomAbs_Cylinder:
                c, high = s.Cylinder(), s.LastVParameter() - s.FirstVParameter()
                d, p = c.Axis().Direction(), c.Axis().Location()
                hole = back == c.Direct()
                cyl.append([c.Radius(), d.X(), d.Y(), d.Z(), p.X(), p.Y(), p.Z(),
                            c.Radius() * (s.LastUParameter() - s.FirstUParameter()) * high, high, float(hole)])
            elif kind == GeomAbs_Plane:
                d = s.Plane().Axis().Direction()
                sg = -1.0 if back == s.Plane().Direct() else 1.0
                g = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, g)
                plane.append([sg * d.X(), sg * d.Y(), sg * d.Z(), abs(g.Mass())])
        except Exception:
            continue
    return {"cyl": np.array(cyl, float).reshape(-1, 10), "plane": np.array(plane, float).reshape(-1, 4),
            "n_faces": n}


def _read_solids(job):
    """Worker: read one solids file. Returns [(solid number, measurements)]."""
    file, tol, folder = job
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    Interface_Static.SetIVal_s("read.step.product.mode", 0)     # these files hold shapes without products
    if r.ReadFile(file) != IFSelect_RetDone:
        return []
    out = []
    for i in range(1, r.NbRootsForTransfer() + 1):
        label, n = r.RootForTransfer(i).Name(), r.NbShapes()
        m = re.fullmatch(r"solid (\d+)", label.ToCString() if label else "")
        if m and r.TransferRoot(i) and r.NbShapes() > n:
            geom = measure(r.Shape(r.NbShapes()), tol, folder)
            if len(geom["faces"]):
                out.append((int(m[1]), geom))
    return out


def _matrix(loc):
    t = loc.Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0, 0, 0, 1.0]])


def _readable(inst, own):
    return own if own and not own.upper().startswith(("COMPOUND", "NAUO", "=>")) else inst


def _tree(path):
    """Read a STEP file. Returns [(name, product name, [assembly names], [assembly numbers], shape, 4x4 position)]."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    for off in (r.SetColorMode, r.SetLayerMode, r.SetPropsMode, r.SetGDTMode, r.SetMatMode, r.SetViewMode):
        off(False)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("OpenCascade could not read the file")
    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    if not r.Transfer(doc):
        raise ValueError("OpenCascade could not read the geometry")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(label):
        a = TDataStd_Name()
        return str(a.Get().ToExtString()).strip() if label.FindAttribute(TDataStd_Name.GetID_s(), a) else ""

    out, memo, count = [], {}, [0]

    def go(label, inst, trail, nodes, M):
        kids = TDF_LabelSequence()
        tool.GetComponents_s(label, kids)
        own = name(label)
        if kids.Length() == 0:
            key = label.Tag(), label.Depth()
            if key not in memo:
                memo[key] = tool.GetShape_s(label)
            out.append((inst, own, trail, nodes, memo[key], M))
            return
        count[0] += 1                                  # every use of an assembly gets its own number
        nodes = nodes + [count[0]]
        for i in range(kids.Length()):
            c, ref = kids.Value(i + 1), TDF_Label()
            tool.GetReferredShape_s(c, ref)
            go(ref, name(c), trail + [_readable(inst, own)], nodes, M @ _matrix(tool.GetLocation_s(c)))

    free = TDF_LabelSequence()
    tool.GetFreeShapes(free)
    for i in range(free.Length()):
        go(free.Value(i + 1), name(free.Value(i + 1)), [], [], np.eye(4))
    return out


def _balls(shape):
    """(numbers of the balls in a skeleton shape, True if it also has real geometry)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Sphere
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    found, real = [], False
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        f = TopoDS.Face_s(e.Current()) if hasattr(TopoDS, "Face_s") else TopoDS.Face(e.Current())
        e.Next()
        s = BRepAdaptor_Surface(f, False)              # without the instance position
        if s.GetType() == GeomAbs_Sphere:
            b = s.Sphere()
            c, r = b.Location(), b.Radius()
            if abs(c.Y() / r - BALL_Y) < 1e-6 and abs(c.Z() / r - BALL_Z) < 1e-6:
                found.append(int(round(c.X() / r / 10)) - 1)
                continue
        real = True
    return found, real


def _solids_of(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    out, e = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def _placed(shape, M):
    """The shape as a cadquery Shape in world position."""
    import cadquery as cq
    from OCP.gp import gp_Trsf
    t = gp_Trsf()
    t.SetValues(*[float(x) for x in M[:3].ravel()])
    return cq.Shape.cast(shape).moved(cq.Location(t))


def _merge(ms, weld=False):
    """Several solids of one part, or (weld) pieces of one solid -> one set of measurements."""
    if len(ms) == 1:
        return ms[0]
    off = np.cumsum([0] + [len(m["verts"]) for m in ms[:-1]])
    verts, faces = np.vstack([m["verts"] for m in ms]), np.vstack([m["faces"] + o for m, o in zip(ms, off)])
    if weld:
        _, first, inv = np.unique(np.round(verts, 4), axis=0, return_index=True, return_inverse=True)
        verts, faces = verts[first], inv.reshape(-1)[faces]
    return {"verts": verts, "faces": faces,
            "surf": {"cyl": np.vstack([m["surf"]["cyl"] for m in ms]),
                     "plane": np.vstack([m["surf"]["plane"] for m in ms]),
                     "n_faces": sum(m["surf"]["n_faces"] for m in ms)}}


def _result(job, pool):
    """The result of a worker; when the user cancels, the workers are stopped instead of waited for."""
    while True:
        try:
            cancel.check()
            return job.result(timeout=0.3)
        except TimeoutError:
            if job.done():                                   # the worker itself failed with a timeout
                raise
        except cancel.Cancelled:
            for p in list(pool._processes.values()):
                p.terminate()
            raise


def read(path, tol=0.1, workers=None, shapes=False):
    """Returns [{name, product, path, geom, matrix}] for every part, geom shared by repeated parts.
    geom is None for a part whose geometry cannot be read."""
    size = Path(path).stat().st_size
    workers = workers or max(1, min(6, (os.cpu_count() or 2) // 2))
    with tempfile.TemporaryDirectory(prefix="servicescope_") as tmp:
        solids, jobs = {}, []
        source = path
        if size >= SPLIT_FROM_BYTES and workers > 1 and not shapes:
            try:
                source, jobs, pieces = split(path, tmp, workers)
            except ValueError:
                source, jobs = path, []
        if jobs:
            got = {}
            try:
                with ProcessPoolExecutor(workers) as pool:
                    running = [pool.submit(_read_solids, (f, tol, tmp)) for f in jobs]
                    leaves = _tree(source)
                    for x in running:
                        for k, g in _result(x, pool):
                            got.setdefault(k, []).append(g)
            except BrokenProcessPool:                        # a worker ran out of memory: read it the normal way
                got = {}
            solids = {k: _merge(g, weld=True) for k, g in got.items() if len(g) == pieces[k]}
            if len(solids) < len(pieces):                    # something did not survive the split
                leaves, solids, jobs = _tree(path), {}, []
        else:
            leaves = _tree(source)
        if len(leaves) == 1:                           # one body: treat its solids as the parts
            inst, product, trail, nodes, shape, M = leaves[0]
            pieces = _balls(shape)[0] if jobs else _solids_of(shape)
            if len(pieces) > 1:
                out = []
                for i, x in enumerate(pieces):
                    g = solids[x] if jobs else measure(x, tol, tmp)
                    out.append({"name": f"PART_{i + 1:03d}", "product": "", "path": [], "nodes": [], "geom": g, "matrix": M})
                    if shapes:
                        out[-1]["shape"] = _placed(x, M)
                return [x if len(x["geom"]["faces"]) else {**x, "geom": None} for x in out]
        out, done = [], {}
        for inst, product, trail, nodes, shape, M in leaves:
            key = id(shape)
            if key not in done:
                geoms = []
                if shape is not None and not shape.IsNull():
                    numbers, real = _balls(shape) if jobs else ([], True)
                    geoms = [solids[k] for k in dict.fromkeys(numbers)]
                    if real and not numbers:
                        m = measure(shape, tol, tmp)
                        geoms = [m] if len(m["faces"]) else []
                done[key] = _merge(geoms) if geoms else None
            out.append({"name": inst, "product": product, "path": trail, "nodes": nodes, "geom": done[key], "matrix": M})
            if shapes and done[key] is not None:
                out[-1]["shape"] = _placed(shape, M)
    return out
