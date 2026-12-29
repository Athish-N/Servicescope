"""
ServiceScope step 2 - STEP + BOM loader.

Reads a STEP assembly (names preserved), tessellates every part into a trimesh,
and joins each part to its BOM row. Works on any STEP assembly; when the file
has no usable assembly structure it falls back to splitting solids and says so.

Run from the servicescope folder:
  python -m core.loader assemblies/output/appliance_revA.step \
         --bom assemblies/output/bom_revA.csv
"""
import argparse
import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
import cadquery as cq


@dataclass
class Part:
    idx: int
    name: str
    shape: object                      # cadquery Shape, already in world position
    mesh: trimesh.Trimesh              # tessellated copy used for contacts / collisions
    bom: dict = field(default_factory=dict)

    @property
    def category(self):
        return self.bom.get("category") or "unknown"

    @property
    def bom_line(self):
        return self.bom.get("bom_line", "")

    @property
    def bounds(self):
        return self.mesh.bounds        # [[xmin, ymin, zmin], [xmax, ymax, zmax]]

    @property
    def size(self):
        b = self.mesh.bounds
        return b[1] - b[0]

    @property
    def volume(self):
        try:
            v = abs(float(self.mesh.volume))
        except Exception:
            v = 0.0
        return v


# ---------------------------------------------------------------- file check
def diagnose_step(path):
    """Return a plain-language reason when the file is clearly not a readable STEP file, else None."""
    p = Path(path)
    if not p.is_file():
        return f"file not found: {p.resolve()}"
    if p.stat().st_size == 0:
        return "the file is empty (0 bytes). The download probably failed: download it again."
    with open(p, "rb") as f:
        head = f.read(512)
    low = head.lower()
    if head[:2] == b"PK":
        return ("this is a ZIP archive, not a STEP file (Fusion .f3d files are zip archives too). "
                "Extract the zip and upload the .step file inside, or export STEP from the CAD program.")
    if b"<html" in low or b"<!doctype" in low:
        return ("this is a web page saved with a .step name, not a CAD file. Download the real file "
                "(right-click the download button and choose 'Save link as').")
    if b"iso-10303-21" not in low:
        return ("the file does not start with the STEP header 'ISO-10303-21'. It may be another format "
                "(SolidWorks, Fusion, STL, OBJ) renamed to .step. Export it as STEP from the CAD program.")
    return None


# ---------------------------------------------------------------- BOM
CATEGORIES = ("structure", "component", "fastener", "other", "unknown")


def clean_row(row):
    """Bring one BOM row to the spelling the rules expect. Returns (row, note or None)."""
    r = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if isinstance(v, (str, type(None)))}
    note = None
    for k in ("category", "fastener_type"):
        r[k] = r.get(k, "").lower()
    if r["category"] not in CATEGORIES:
        r["category"] = "unknown"
    name = r.get("instance", "")
    if r["category"] == "fastener" and r["fastener_type"] in ("adhesive", "soldered"):
        # a label or pad holds nothing: it travels with the part it is stuck to
        r["category"] = "other"
    if r["category"] in ("structure", "component"):
        r["fastener_type"] = ""
    mat = re.sub(r"[^a-z0-9]", "", r.get("material", "").lower())
    if re.fullmatch(r"(li|lithium)(ion|po|polymer|ionpolymer)?(battery|cell|pack)?|lipo|lifepo4|nmc", mat):
        r["material"] = "Li-ion"
    elif not mat and r["category"] == "component" and re.search(r"batter|accu\b|18650|lipo", name, re.I):
        r["material"] = "Li-ion"
        note = f"{name}: battery type not given, assumed lithium so the safety rules apply"
    return r, note


def read_bom(path, notes=None):
    """Return {instance_name: row_dict}. Empty dict if no BOM is given."""
    if not path:
        return {}
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    first = text.splitlines()[0] if text.strip() else ""
    delim = max([",", ";", "\t"], key=first.count)
    rows = {}
    for raw_row in csv.DictReader(io.StringIO(text), delimiter=delim):
        row, note = clean_row(raw_row)
        if not row.get("instance"):
            continue
        rows[row["instance"]] = row
        if note and notes is not None:
            notes.append(note)
    if not rows:
        raise ValueError("the BOM has no usable rows. It needs an 'instance' column with the part "
                         "names from the CAD file, and a 'category' column.")
    return rows


def _match_bom(name, bom):
    """Match a part name to a BOM row: exact, then without ':n' suffix, then case-insensitive."""
    if name in bom:
        return name
    base = re.sub(r"[:#]\d+$", "", name)
    if base in bom:
        return base
    lower = {k.lower(): k for k in bom}
    if name.lower() in lower:
        return lower[name.lower()]
    if base.lower() in lower:
        return lower[base.lower()]
    return None


# ---------------------------------------------------------------- geometry
def _shape_of(obj):
    """Turn a cadquery Workplane/Shape into a single Shape (or None)."""
    if obj is None:
        return None
    if isinstance(obj, cq.Workplane):
        vals = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        if not vals:
            return None
        return vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    return obj


def to_mesh(shape, tol=0.1, ang=0.2):
    """Tessellate a cadquery Shape into a trimesh (tol in mm)."""
    verts, tris = shape.tessellate(tol, ang)
    v = np.array([[p.x, p.y, p.z] for p in verts], dtype=float)
    f = np.array(tris, dtype=int)
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def _walk(node, parent_loc, out):
    """Depth-first walk of a cadquery Assembly, collecting (name, world_shape)."""
    loc = parent_loc * node.loc if node.loc is not None else parent_loc
    shape = _shape_of(node.obj)
    if shape is not None:
        out.append((node.name, shape.moved(loc)))
    for child in node.children:
        _walk(child, loc, out)


def _read_named_parts(step_path):
    """Return (list of (name, shape), note). Tries assembly import, then solid split."""
    assy = None
    for reader in ("importStep", "load"):
        fn = getattr(cq.Assembly, reader, None)
        if fn is None:
            continue
        try:
            assy = fn(str(step_path))
            break
        except Exception:
            assy = None

    out = []
    if assy is not None:
        _walk(assy, cq.Location(), out)
    if out:
        return out, "assembly structure and names read from STEP"

    # Fallback: single compound -> split into solids, names are lost.
    try:
        wp = cq.importers.importStep(str(step_path))
    except Exception as e:
        raise ValueError(
            "the STEP header is fine, but the CAD kernel (OpenCascade) could not read the geometry "
            f"({e}). The file may use an unsupported STEP version or be damaged. Re-export it as STEP "
            "AP214 from the CAD program, or open it in a free STEP viewer to check that it is valid.") from e
    solids = []
    for v in wp.vals():
        solids.extend(v.Solids())
    out = [(f"PART_{i + 1:03d}", s) for i, s in enumerate(solids)]
    return out, "WARNING: no assembly names found, split into solids (names are generic)"


# ---------------------------------------------------------------- main API
def load_assembly(step_path, bom_path=None, tol=0.1):
    """Load a STEP assembly into a list of Part. Returns (parts, report_dict)."""
    problem = diagnose_step(step_path)
    if problem:
        raise ValueError(problem)
    if bom_path and not Path(bom_path).is_file():
        raise FileNotFoundError(f"BOM file not found: {Path(bom_path).resolve()}")
    named, note = _read_named_parts(step_path)
    notes = []
    bom = read_bom(bom_path, notes)

    parts, seen, unmatched = [], {}, []
    used_bom = set()
    for name, shape in named:
        # keep names unique
        if name in seen:
            seen[name] += 1
            name = f"{name}#{seen[name]}"
        else:
            seen[name] = 1
        try:
            mesh = to_mesh(shape, tol=tol)
        except Exception as e:
            print(f"  skipped {name}: could not tessellate ({e})")
            continue
        key = _match_bom(name, bom) if bom else None
        row = bom[key] if key else {}
        if bom and not key:
            unmatched.append(name)
        if key:
            used_bom.add(key)
        parts.append(Part(idx=len(parts), name=name, shape=shape, mesh=mesh, bom=row))

    report = {
        "note": note,
        "bom_notes": notes,
        "parts": len(parts),
        "bom_rows": len(bom),
        "parts_without_bom": unmatched,
        "bom_rows_without_part": sorted(set(bom) - used_bom),
    }
    return parts, report


# ---------------------------------------------------------------- CLI
def _print_table(parts):
    print(f"{'#':>3}  {'name':<20} {'category':<10} {'bom':<4} "
          f"{'size x*y*z (mm)':<22} {'volume mm3':>11}")
    for p in parts:
        sx, sy, sz = p.size
        print(f"{p.idx:>3}  {p.name:<20} {p.category:<10} {p.bom_line:<4} "
              f"{sx:6.1f}*{sy:5.1f}*{sz:5.1f}      {p.volume:11.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load a STEP assembly and list its parts")
    ap.add_argument("step")
    ap.add_argument("--bom", default=None, help="BOM csv (instance column = part name)")
    ap.add_argument("--tol", type=float, default=0.1, help="tessellation tolerance, mm")
    ap.add_argument("--json", default=None, help="write a summary json here")
    args = ap.parse_args()

    parts, report = load_assembly(args.step, args.bom, tol=args.tol)
    print(f"\n{report['note']}\n")
    _print_table(parts)

    by_cat = {}
    for p in parts:
        by_cat[p.category] = by_cat.get(p.category, 0) + 1
    print(f"\nTotal parts: {report['parts']}   by category: {by_cat}")
    if args.bom:
        print(f"BOM rows: {report['bom_rows']}")
        if report["parts_without_bom"]:
            print("Parts with no BOM row:", report["parts_without_bom"])
        if report["bom_rows_without_part"]:
            print("BOM rows with no part:", report["bom_rows_without_part"])

    if args.json:
        data = dict(report)
        data["table"] = [
            dict(idx=p.idx, name=p.name, category=p.category, bom_line=p.bom_line,
                 size=[round(float(x), 2) for x in p.size],
                 bounds=[[round(float(x), 2) for x in row] for row in p.bounds])
            for p in parts
        ]
        Path(args.json).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Summary written to {args.json}")
