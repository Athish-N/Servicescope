"""
Printable version of the test appliance, revisions A and B, for stopwatch trials.

The appliance from generate_assembly.py has no screw holes and walls too thin for its screws.
This version has the same layout and part names, with real holes, screw posts and clearances. The
standoffs are part of the base. The battery wires, plug and socket are bought, not printed. Score these files, not the originals, when comparing with trials.

  python assemblies/print_version.py        writes assemblies/print/revA and revB
     appliance_print_revX.step, bom_print_revX.csv, stl/*.stl (already turned the way they print)
"""
import argparse
import csv
from pathlib import Path

import cadquery as cq

from generate_assembly import CONSTRAINTS, battery_plug, wire_length

PILOT, CLEAR = 1.25, 1.7            # hole radius an M3 screw cuts its thread into / passes through
COVER_AT = [(x, y) for x in (-81.5, 81.5) for y in (-30.0, 0.0, 30.0)]
FAN_AT = [(52 + dx, dy) for dx in (-16.0, 16.0) for dy in (-16.0, 16.0)]
BRACKET_AT = [(-50.0, -14.0), (-50.0, 14.0)]
HARNESS_Y, CLIP_AT = -37.0, (-20.0, 20.0)


def box(dx, dy, dz, cx, cy, z0):
    return cq.Workplane("XY").box(dx, dy, dz, centered=(True, True, False)).translate((cx, cy, z0))


def cyl(r, h, cx, cy, z0):
    return cq.Workplane("XY").circle(r).extrude(h).translate((cx, cy, z0))


def holes(shape, at, r, z0, z1):
    for x, y in at:
        shape = shape.cut(cyl(r, z1 - z0, x, y, z0))
    return shape


def screw(length, cx, cy, z_head):
    return cyl(1.5, length, cx, cy, z_head - length).union(cyl(2.75, 2.2, cx, cy, z_head))


def boss(x, y):
    """Block on the inside of the wall for a cover screw, with a 45 degree underside."""
    s = 1 if x > 0 else -1
    pts = [(80.5 * s, 32.5), (77 * s, 36), (77 * s, 45), (80.5 * s, 45)]
    return cq.Workplane("XZ").polyline(pts).close().extrude(4, both=True).translate((0, y, 0))


def pcb_holes(rev):
    cx = -50.0 if rev == "A" else 5.0
    return cx, [(cx + dx, dy) for dx in (-22.0, 22.0) for dy in (-20.0, 20.0)]


def build(rev):
    """[(name, shape, category, material, fastener_type, size, print it?)]"""
    pcb_cx, pcb_at = pcb_holes(rev)
    parts = []

    def add(name, shape, cat, mat, ftype="", size="", printed=True):
        parts.append((name, shape, cat, mat, ftype, size, printed))

    base = box(166, 96, 45, 0, 0, 0).cut(box(160, 90, 45, 0, 0, 3))
    for x, y in COVER_AT:
        base = base.union(boss(x, y))
    for x, y in pcb_at:
        base = base.union(cyl(3, 19.5, x, y, 2.5))
    for x, y in BRACKET_AT:
        base = base.union(cyl(2.8, 10.5, x, y, 2.5))
    for x, y in FAN_AT:
        base = base.union(cyl(3.5, 5.5, x, y, 2.5))
    for x in CLIP_AT:                                  # saddles for the harness
        base = base.union(box(6, 8, 4.5, x, HARNESS_Y, 2.5).cut(box(6, 4.6, 5, x, HARNESS_Y, 3)))
    base = holes(holes(base, COVER_AT, PILOT, 35.5, 45), pcb_at, PILOT, 13, 22)
    base = holes(holes(base, BRACKET_AT, PILOT, 1.5, 13), FAN_AT, PILOT, 1, 8)
    add("BASE", base, "structure", "PLA")

    ring = box(166, 96, 1, 0, 0, 45).cut(box(160, 90, 1, 0, 0, 45))
    for x, y in COVER_AT:
        ring = ring.union(box(4, 8, 1, 79 if x > 0 else -79, y, 45))
    add("GASKET", holes(ring, COVER_AT, CLEAR, 45, 46), "structure", "TPU")
    add("COVER", holes(box(166, 96, 3, 0, 0, 46), COVER_AT, CLEAR, 46, 49), "structure", "PLA")
    for n, (x, y) in enumerate(COVER_AT, 1):
        add(f"COVER_SCREW_{n}", screw(12, x, y, 49), "fastener", "Steel", "screw", "M3", False)

    add("BATTERY", box(49.6, 21.6, 9.8, -50, 0, 3), "component", "Li-ion")
    add("BATTERY_BRACKET", holes(box(54, 32, 2, -50, 0, 13), BRACKET_AT, CLEAR, 13, 15), "structure", "PLA")
    for n, (x, y) in enumerate(BRACKET_AT, 1):
        add(f"BRACKET_SCREW_{n}", screw(12, x, y, 15), "fastener", "Steel", "screw", "M3", False)

    add("PCB", holes(box(50, 46, 1.6, pcb_cx, 0, 22), pcb_at, CLEAR, 22, 23.6), "component", "FR4")
    for n, (x, y) in enumerate(pcb_at, 1):
        add(f"PCB_SCREW_{n}", screw(6, x, y, 23.6), "fastener", "Steel", "screw", "M3", False)

    kinds = {"BATTERY_SOCKET": ("other", "Mixed", "soldered"), "BATTERY_PLUG": ("fastener", "Nylon", "plug"),
             "BATTERY_WIRES": ("other", "Copper", "cable")}
    for name, shape in battery_plug(pcb_cx, -50 + 49.6 / 2, -32.0 if rev == "A" else -12.0):
        cat, mat, ftype = kinds[name]
        add(name, shape, cat, mat, ftype, "", False)

    fan = box(40, 40, 10, 52, 0, 8).cut(cyl(18.5, 10, 52, 0, 8)).union(cyl(10, 10, 52, 0, 8))
    fan = fan.union(box(38, 3, 3, 52, 0, 8)).union(box(3, 38, 3, 52, 0, 8))
    add("FAN", holes(fan, FAN_AT, CLEAR, 8, 18), "component", "Mixed")
    for n, (x, y) in enumerate(FAN_AT, 1):
        add(f"FAN_SCREW_{n}", screw(16, x, y, 18), "fastener", "Steel", "screw", "M3", False)

    add("USB_PORT", box(9, 14, 6, 72, -30, 3), "component", "Mixed")
    add("SWITCH", box(8, 10, 8, 72, 30, 3), "component", "Mixed")
    add("HARNESS", box(60, 4, 3, 0, HARNESS_Y, 3), "component", "Copper", "cable")
    for n, x in enumerate(CLIP_AT, 1):                 # cap pressed over the saddle by hand
        cap = box(6, 11, 4.8, x, HARNESS_Y, 3.6).cut(box(6, 8.1, 3.5, x, HARNESS_Y, 3.6))
        add(f"HARNESS_CLIP_{n}", cap, "fastener", "PLA", "clip")
    return parts


FLIP = ("HARNESS_CLIP",)            # printed upside down, so nothing hangs in the air


def export(rev, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "stl").mkdir(exist_ok=True)
    parts, assy = build(rev), cq.Assembly(name=f"Print_rev{rev}")
    for name, shape, *_ in parts:
        assy.add(shape, name=name)
    assy.save(str(out / f"appliance_print_rev{rev}.step"), exportType="STEP")
    with open(out / f"bom_print_rev{rev}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance", "bom_line", "description", "category", "material", "fastener_type", "fastener_size", "drive"])
        for k, (name, _, cat, mat, ftype, size, _) in enumerate(parts, 1):
            w.writerow([name, 10 * k, name.replace("_", " ").title(), cat, mat, ftype, size,
                        "Phillips" if ftype == "screw" else "none" if cat == "fastener" else ""])
    (out / f"constraints_print_rev{rev}.yaml").write_text(CONSTRAINTS.format(
        rev=rev, script="assemblies/print_version.py", wire=wire_length({n: s for n, s, *_ in parts}), mounts="",
        thermal="").replace("thermal:\nports", "ports"), encoding="utf-8")
    for name, shape, *_, printed in parts:
        if not printed:
            continue
        s = shape.val()
        if name.startswith(FLIP):
            s = s.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 180)
        b = s.BoundingBox()
        s = s.translate(cq.Vector(-(b.xmin + b.xmax) / 2, -(b.ymin + b.ymax) / 2, -b.zmin))
        cq.exporters.export(cq.Workplane(obj=s), str(out / "stl" / f"{name}.stl"), tolerance=0.05, angularTolerance=0.2)
    print(f"Rev {rev}: {len(parts)} parts, {sum(p[-1] for p in parts)} to print -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "print"))
    args = ap.parse_args()
    for r in ("A", "B"):
        export(r, Path(args.out) / f"rev{r}")
