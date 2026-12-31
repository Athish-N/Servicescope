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
import hashlib
import io
import json
import pickle
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from core import frame, stepread
from core.classify import name_rule

CACHE = Path(__file__).resolve().parent.parent / "runs" / ".cache"
CACHE_VERSION, CACHE_FILES = 3, 12


@dataclass
class Part:
    idx: int
    name: str
    shape: object                      # cadquery Shape in world position (only with shapes=True)
    mesh: trimesh.Trimesh              # tessellated copy used for contacts / collisions
    bom: dict = field(default_factory=dict)
    path: list = field(default_factory=list)      # names of the assemblies it sits in
    product: str = ""                  # product name, when it differs from the instance name
    geom: dict = None                  # mesh and surfaces before positioning, shared by copies
    matrix: np.ndarray = None          # position of this copy
    nodes: list = field(default_factory=list)     # numbers of the assemblies in path
    members: list = field(default_factory=list)   # pieces of a bought-in unit, see core/units.py
    hint: dict = None                  # what the unit is
    turn: np.ndarray = None            # rotation from the file to the lined-up model, see core/frame.py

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
SAME_WORD = {"structures": "structure", "structural": "structure", "components": "component", "fasteners": "fastener",
             "others": "other"}
FASTENER_WORDS = [(r"plug|connector", "plug"), (r"glue|adhesive|tape", "adhesive"), (r"solder", "soldered"), (r"press|insert", "pressed"),
                  (r"screw|bolt|stud", "screw"), (r"washer", "washer"), (r"\bnuts?\b", "nut"), (r"rivet", "rivet"),
                  (r"snap", "snap"), (r"clip|latch", "clip"), (r"cable|wire", "cable")]
DRIVES = [(r"security|tamper", "security"), (r"torx|^t ?\d+$|star", "Torx"), (r"phillips|philips|cross|^ph ?\d$", "Phillips"),
          (r"hex|allen|socket", "Hex"), (r"slot|flat", "slotted"), (r"^(none|no|-|n/?a)$", "none")]
REPAIR_WORDS = [(r"often|high|frequent", "often"), (r"sometimes|medium", "sometimes"), (r"rare|low|never", "rarely")]
POSITION_WORDS = [(r"lock|fixed|cannot|can't", "locked"), (r"free|can move|movable", "free")]
LITHIUM = re.compile(r"\bli[\s\-]?(ion|po|poly|polymer|fepo4|mn|co)\b|\blithium|\blifepo4\b|\blipo\b|^nmc$", re.I)


OTHER_BATTERY = re.compile(r"ni[\s\-]?(mh|cd|zn)\b|nickel|alkaline|\blead\b|\bagm\b|zinc|\bzn\b|silver|mercury|"
                           r"carbon|sodium|\bna[\s\-]?ion\b|super ?cap|\b(not|non|no)\b", re.I)


def is_lithium(text):
    """True for every usual way to write a lithium battery (Li-ion 18650, LiPo 3.7V, Lithium polymer ...)."""
    return bool(LITHIUM.search(text or "")) and not re.search(r"\b(not|non|no)\b", text, re.I)


def names_battery(text):
    """True if the text says that this part IS a battery, not a battery connector or holder."""
    if not re.search(r"batter|accu\b|akku|18650|lipo|\bli[\s_\-]?ion\b", text or "", re.I):
        return False
    rule = name_rule(re.sub(r"(?<=[A-Za-z])\d+", "", text))
    return rule is None or rule["material"] == "Li-ion"


def read_table(path):
    """Rows of a csv file as written by Excel: any usual encoding, comma, semicolon or tab."""
    raw = Path(path).read_bytes()
    if raw[:4] == b"PK\x03\x04":
        raise ValueError(f"{Path(path).name} is an Excel workbook. In Excel choose Save as > CSV and use that file")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", "replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", "replace")
    first = text.splitlines()[0] if text.strip() else ""
    delim = max([",", ";", "\t"], key=first.count)
    return list(csv.DictReader(io.StringIO(text, newline=None), delimiter=delim))


def clean_row(row):
    """Bring one BOM row to the spelling the rules expect. Returns (row, note or None)."""
    r = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if isinstance(v, (str, type(None)))}
    note = None
    for k in ("category", "fastener_type"):
        r[k] = r.get(k, "").lower()
    r["category"] = SAME_WORD.get(r["category"], r["category"])
    r["fastener_type"] = next((t for pat, t in FASTENER_WORDS if re.search(pat, r["fastener_type"])), r["fastener_type"])
    size = re.match(r"m\s*(\d+(?:[.,]\d+)?)", r.get("fastener_size", ""), re.I)
    if size:                                           # "M3x14" and "m3" are both M3
        r["fastener_size"] = f"M{float(size[1].replace(',', '.')):g}"
    if r.get("drive"):
        r["drive"] = next((d for pat, d in DRIVES if re.search(pat, r["drive"], re.I)), r["drive"])
    for k, words in (("repair", REPAIR_WORDS), ("position", POSITION_WORDS)):
        if k in r:                                     # optional columns, see core/design.py
            r[k] = next((w for pat, w in words if re.search(pat, r[k], re.I)), "")
    if r["category"] not in CATEGORIES:
        r["category"] = "unknown"
    name = r.get("instance", "")
    if r["category"] == "fastener" and r["fastener_type"] in ("adhesive", "soldered", "pressed"):
        # a label, pad or insert holds nothing: it travels with the part it is stuck to
        r["category"] = "other"
    if r["category"] in ("structure", "component") and (r["category"], r["fastener_type"]) != ("component", "cable"):
        r["fastener_type"] = ""
    if is_lithium(r.get("material")):
        r["material"] = "Li-ion"
    elif not r.get("material") and r["category"] == "component" and (
            names_battery(name) or (not name_rule(name) and names_battery(r.get("description")))):
        r["material"] = "Li-ion"
        note = f"{name}: battery type not given, assumed lithium so the safety rules apply"
    elif r["category"] == "component" and names_battery(name) and not OTHER_BATTERY.search(r["material"]):
        note = f"{name}: battery type '{r['material']}' is not known, treated as lithium so the safety rules apply"
        r["material"] = "Li-ion"
    return r, note


def read_bom(path, notes=None):
    """Return {instance_name: row_dict}. Empty dict if no BOM is given."""
    if not path:
        return {}
    rows = {}
    for raw_row in read_table(path):
        row, note = clean_row(raw_row)
        if not row.get("instance"):
            continue
        first = rows.get(row["instance"])
        if first:                                      # listed twice: only a problem when the rows disagree
            if any((first.get(k) or "") != (row.get(k) or "") for k in
                   ("category", "fastener_type", "fastener_size", "drive", "material")):
                first.update(review="yes", reason="listed twice in your BOM with different details; the first row is used")
                if notes is not None:
                    notes.append(f"{row['instance']} is listed twice in the BOM with different details; the first row is used")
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
GENERIC = re.compile(r"^(=>)?\[[\d:]+\]$|^(NAUO|SOLID|COMPOUND|SHELL|OPEN CASCADE.*|NONE|UNKNOWN)?[\s_:.\-]*\d*$", re.I)


def part_name(leaf):
    """Instance name, or the product or assembly name when the instance name says nothing."""
    for n in (leaf["name"], leaf["product"], *reversed(leaf["path"])):
        if n and not GENERIC.match(n.strip()):
            return n.strip()
    return leaf["name"] or "PART"


def _read_leaves(step_path, tol, shapes):
    """stepread.read with a disk cache: rescoring or comparing a file does not read it again."""
    if shapes:
        return stepread.read(step_path, tol, shapes=True)
    key = hashlib.sha256(Path(step_path).read_bytes()).hexdigest()[:24]
    file = CACHE / f"{key}_{CACHE_VERSION}_{tol:g}.pkl"
    try:
        leaves = pickle.loads(file.read_bytes())
        file.touch()
        return leaves
    except Exception:                                  # not there yet, or damaged
        leaves = stepread.read(step_path, tol)
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")       # two runs may read the same file
        part.write_bytes(pickle.dumps(leaves, protocol=5))
        part.replace(file)
        for old in sorted(CACHE.glob("*.pkl"), key=lambda f: -f.stat().st_mtime)[CACHE_FILES:]:
            old.unlink()
    except OSError as e:                               # a full disk must not stop the analysis
        print(f"  (the loaded file could not be cached: {e})")
    return leaves


def _read_named_parts(step_path, tol, shapes):
    """Return (list of (name, leaf), note)."""
    try:
        leaves = _read_leaves(step_path, tol, shapes)
    except ValueError as e:
        raise ValueError(
            "the STEP header is fine, but the CAD kernel (OpenCascade) could not read the geometry "
            f"({e}). The file may use an unsupported STEP version or be damaged. Re-export it as STEP "
            "AP214 from the CAD program, or open it in a free STEP viewer to check that it is valid.") from e
    if leaves and all(x["name"].startswith("PART_") and not x["path"] for x in leaves):
        return ([(x["name"], x) for x in leaves],
                "WARNING: no assembly names found, split into solids (names are generic)")
    return [(part_name(x), x) for x in leaves], "assembly structure and names read from STEP"


# ---------------------------------------------------------------- main API
def load_assembly(step_path, bom_path=None, tol=0.1, shapes=False):
    """Load a STEP assembly into a list of Part. Returns (parts, report_dict).
    shapes=True also keeps the exact CAD shapes, which is needed to write a new STEP file."""
    problem = diagnose_step(step_path)
    if problem:
        raise ValueError(problem)
    if bom_path and not Path(bom_path).is_file():
        raise FileNotFoundError(f"BOM file not found: {Path(bom_path).resolve()}")
    named, note = _read_named_parts(step_path, tol, shapes)
    unreadable = [name for name, leaf in named if leaf["geom"] is None]
    named = [(name, leaf) for name, leaf in named if leaf["geom"] is not None]
    R = frame.find_turn([leaf for _, leaf in named])
    turn = np.eye(4)
    if R is not None:
        turn[:3, :3] = R
    notes = []
    bom = read_bom(bom_path, notes)

    parts, seen, unmatched = [], {}, []
    used_bom = set()
    for name, leaf in named:
        # keep names unique
        stem = name
        while name in seen:
            seen[stem] += 1
            name = f"{stem}#{seen[stem]}"
        seen[name] = 1
        g, M = leaf["geom"], turn @ leaf["matrix"]
        faces = g["faces"] if np.linalg.det(M[:3, :3]) > 0 else g["faces"][:, ::-1]
        mesh = trimesh.Trimesh(g["verts"] @ M[:3, :3].T + M[:3, 3], faces, process=False)
        key = _match_bom(name, bom) if bom else None
        row = bom[key] if key else {}
        if bom and not key:
            unmatched.append(name)
        if key:
            used_bom.add(key)
        parts.append(Part(len(parts), name, leaf.get("shape"), mesh, row, leaf["path"], leaf["product"], g, M,
                          leaf["nodes"], turn=turn[:3, :3]))

    report = {
        "note": note,
        "bom_notes": notes,
        "unreadable": unreadable,
        "turned_deg": 0.0 if R is None else round(frame.degrees(R), 1),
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
