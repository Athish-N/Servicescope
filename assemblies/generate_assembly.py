"""
ServiceScope - controlled test assembly generator.

Builds a small appliance (41 parts) in three design revisions and exports each as:
  appliance_revA.step, _revB, _revC           (assembly with named parts)
  bom_revA.csv ...                            (one row per part instance)
  ground_truth_revA.json ...                  (hand-derived answers for validation)
  constraints_revA.yaml ...                   (what the design itself says, see core/constraints.py)

Design intent
  Rev A: the battery is buried. A PCB sits directly above the battery bracket,
         so the bracket screws are hidden under the PCB.
  Rev B: the PCB is moved sideways (clear of the bracket), so the bracket screws
         and battery are reachable from the top once the cover is off.
  Rev C: rev B with two bad spots for the tools. A rib stands 4.2 mm from the axis of
         FAN_SCREW_3 (the driver only just fits) and a tall duct stands 6 mm from the axis
         of FAN_SCREW_4 (no room for the hand).
  All: the battery is wired to the PCB with a plug that is pulled up by hand. Wires, plug and socket are
       simple blocks, not a real connector series.

Units: mm. Z is up. Base floor top is z = 3, base rim is z = 45.

Run:  python generate_assembly.py            (writes to ./output)
      python generate_assembly.py --out DIR
"""
import argparse
import csv
import json
from pathlib import Path

import cadquery as cq


# ---------- geometry helpers (everything is built directly in world coordinates)
def box(sx, sy, sz, cx, cy, z0):
    """Box of size sx*sy*sz, centred on (cx, cy), bottom face at z0."""
    return (
        cq.Workplane("XY")
        .box(sx, sy, sz, centered=(True, True, False))
        .translate((cx, cy, z0))
    )


def cyl(r, h, cx, cy, z0):
    """Cylinder of radius r and height h, centred on (cx, cy), bottom at z0."""
    return cq.Workplane("XY").circle(r).extrude(h).translate((cx, cy, z0))


def screw(cx, cy, z_bottom, z_head_base, r_shank=1.5, r_head=3.0, head_h=2.0):
    """Screw modelled as shank + round head, pointing down."""
    shank = cyl(r_shank, z_head_base - z_bottom, cx, cy, z_bottom)
    head = cyl(r_head, head_h, cx, cy, z_head_base)
    return shank.union(head)


def battery_plug(pcb_cx, batt_end, plug_cx):
    """[(name, shape)]: socket on the PCB (top at z = 23.6), plug on it, and the wires from the battery. The wires leave
    the battery end, rise in the gap between bracket and PCB, and enter the plug from the side."""
    up, side = -21.5, 4 if plug_cx < -21.5 else -4                # x of the rising wires; the plug face they enter
    ends = sorted((up + (0.8 if side > 0 else -0.8), plug_cx + side))
    flat = box(ends[1] - ends[0], 3, 1.6, sum(ends) / 2, 0, 30.2)
    low = box(up + 0.8 - batt_end, 3, 1.6, (up + 0.8 + batt_end) / 2, 0, 7)
    return [("BATTERY_SOCKET", box(8, 6, 5, plug_cx, 0, 23.6)), ("BATTERY_PLUG", box(8, 6, 5, plug_cx, 0, 28.6)),
            ("BATTERY_WIRES", low.union(box(1.6, 3, 24.8, up, 0, 7)).union(flat).clean())]


# What the design itself says. Nobody has decided how many screws a part needs, whether a snap fit or an opening is
# strong enough, how long the wires may be or which zones stay free: that is left out, and the tool reports it as unknown.
CONSTRAINTS = """# Constraints of the test appliance, revision {rev}. Written by {script}
# Only what the design itself says. Left out because nobody has decided it yet:
#   min_screws, snap_fit and opening of every part, the longest length of BATTERY_WIRES (about {wire:.0f} mm as drawn),
#   the two ends of HARNESS (it is drawn without connections), and keep-out zones.
parts:
  PCB:
    position: movable              # revisions A and B differ in exactly this
{mounts}thermal:
{thermal}ports:                             # the two parts used from outside; both sit at the +X wall
  - {{part: USB_PORT, side: "+X"}}
  - {{part: SWITCH, side: "+X"}}
complete: [thermal, ports]
"""


# ---------- build one revision
def build(rev):
    # Rev A: PCB over the battery zone (left). Rev B: PCB moved right, clear of the
    # bracket (bracket ends at x = -23, PCB then starts at x = -20).
    pcb_cx = -50.0 if rev == "A" else 5.0
    batt_cx = -50.0  # battery zone is the same in both revisions
    fan_cx = 52.0

    parts = []  # each: dict(name, shape, bom_line, desc, cat, mat, ftype, size, drive)

    def add(name, shape, bom_line, desc, cat, mat, ftype="", size="", drive=""):
        parts.append(
            dict(
                name=name, shape=shape, bom_line=bom_line, desc=desc, cat=cat,
                mat=mat, ftype=ftype, size=size, drive=drive,
            )
        )

    # --- structure
    base = box(166, 96, 45, 0, 0, 0).cut(box(160, 90, 45, 0, 0, 3))
    add("BASE", base, "10", "Housing base", "structure", "ABS")

    gasket = box(166, 96, 1, 0, 0, 45).cut(box(160, 90, 1, 0, 0, 45))
    add("GASKET", gasket, "11", "Cover gasket", "structure", "Silicone")

    cover = box(166, 96, 3, 0, 0, 46)
    if rev == "C":
        cover = cover.cut(box(7, 13, 3, 77, 16, 46))
        add("DUCT", box(6, 12, 117, 77, 16, 3), "14", "Air duct", "structure", "ABS")
        add("RIB", box(7.8, 10, 41, 76.1, -16, 3), "15", "Stiffening rib", "structure", "ABS")
    add("COVER", cover, "12", "Top cover", "structure", "ABS")
    add("LABEL", box(30, 20, 0.2, 0, 0, 49), "13", "Rating label", "other",
        "Paper", "adhesive")

    # --- cover screws (6x, M3 Phillips) at wall centre, x = +/-81.5
    n = 0
    for x in (-81.5, 81.5):
        for y in (-30.0, 0.0, 30.0):
            n += 1
            add(f"COVER_SCREW_{n}", screw(x, y, 36, 49), "20",
                "Cover screw M3x14", "fastener", "Steel", "screw", "M3", "Phillips")

    # --- battery group
    add("BATTERY", box(50, 24, 10, batt_cx, 0, 3), "30", "Li-ion battery pack",
        "component", "Li-ion")
    add("BATTERY_BRACKET", box(54, 32, 2, batt_cx, 0, 13), "31", "Battery bracket",
        "structure", "Steel")
    for i, y in enumerate((-14.0, 14.0), start=1):
        add(f"BRACKET_SCREW_{i}", screw(batt_cx, y, 3, 15), "32",
            "Bracket screw M3x12", "fastener", "Steel", "screw", "M3", "Phillips")

    # --- PCB group
    add("PCB", box(50, 44, 1.6, pcb_cx, 0, 22), "40", "Main PCB", "component", "FR4")
    add("THERMAL_PAD", box(20, 20, 1, pcb_cx, 0, 21), "41", "Thermal pad",
        "other", "Silicone", "adhesive")
    n = 0
    for dx in (-22.0, 22.0):
        for dy in (-20.0, 20.0):
            n += 1
            add(f"STANDOFF_{n}", cyl(2.5, 19, pcb_cx + dx, dy, 3), "42",
                "PCB standoff", "structure", "Brass")
            add(f"PCB_SCREW_{n}", screw(pcb_cx + dx, dy, 18, 23.6), "43",
                "PCB screw M3x6", "fastener", "Steel", "screw", "M3", "Phillips")

    plug_cx = -32.0 if rev == "A" else -12.0
    rows = {"BATTERY_SOCKET": ("44", "Battery socket", "other", "Mixed", "soldered"),
            "BATTERY_PLUG": ("33", "Battery plug", "fastener", "Nylon", "plug", "", "none"),
            "BATTERY_WIRES": ("34", "Battery wires", "other", "Copper", "cable")}
    for name, shape in battery_plug(pcb_cx, batt_cx + 25, plug_cx):
        add(name, shape, *rows[name])

    # --- fan group
    add("FAN", box(40, 40, 10, fan_cx, 0, 3), "50", "40 mm fan", "component", "Mixed")
    n = 0
    for dx in (-16.0, 16.0):
        for dy in (-16.0, 16.0):
            n += 1
            add(f"FAN_SCREW_{n}", screw(fan_cx + dx, dy, 3, 13), "51",
                "Fan screw M3x10", "fastener", "Steel", "screw", "M3", "Phillips")

    # --- I/O and wiring
    add("USB_PORT", box(10, 14, 6, 75, -30, 3), "60", "USB port board",
        "component", "Mixed")
    add("SWITCH", box(8, 10, 8, 75, 30, 3), "61", "Power switch", "component", "Mixed")
    add("HARNESS", box(60, 4, 3, 0, -40, 3), "62", "Wire harness", "component", "Copper", "cable")
    for i, x in enumerate((-20.0, 20.0), start=1):
        add(f"HARNESS_CLIP_{i}", box(6, 6, 4, x, -40, 3), "63", "Harness clip",
            "fastener", "Nylon", "clip", "", "none")

    # --- rubber feet (glued under the base)
    n = 0
    for x in (-60.0, 60.0):
        for y in (-35.0, 35.0):
            n += 1
            add(f"FOOT_{n}", cyl(5, 2, x, y, -2), "70", "Rubber foot", "other",
                "Rubber", "adhesive")

    return parts


# ---------- hand-derived ground truth for validation (target = BATTERY, removal along +Z)
GROUND_TRUTH = {
    "A": {
        "note": "Hand-derived. Parts in the +Z column above the target (bracket screw heads overhang the battery by 1 mm).",
        "target": "BATTERY",
        "direct_blockers_plus_z": ["BATTERY_BRACKET", "BRACKET_SCREW_1", "BRACKET_SCREW_2",
                                   "THERMAL_PAD", "PCB", "BATTERY_SOCKET", "BATTERY_PLUG", "BATTERY_WIRES", "COVER"],
        "hidden_fasteners": ["BRACKET_SCREW_1", "BRACKET_SCREW_2"],
        "hidden_reason": "PCB sits 5 mm above the bracket screw heads",
    },
    "B": {
        "note": "Hand-derived. Parts in the +Z column above the target (bracket screw heads overhang the battery by 1 mm).",
        "target": "BATTERY",
        "direct_blockers_plus_z": ["BATTERY_BRACKET", "BRACKET_SCREW_1", "BRACKET_SCREW_2",
                                   "COVER"],
        "hidden_fasteners": [],
        "hidden_reason": "PCB moved out of the battery zone",
    },
}
# Rev C: worked out by hand for a PH1 driver (4.5 mm shaft, 75 mm long) and a hand of 20 mm radius
GROUND_TRUTH["C"] = {
    **GROUND_TRUTH["B"],
    "tight_driver": {"FAN_SCREW_3": {"near": "RIB", "gap_mm": 1.95}},       # 4.2 - 4.5 / 2
    "no_room_for_hand": {"FAN_SCREW_4": {"near": "DUCT", "gap_mm": -14.0}},  # 6 - 20
}


def wire_length(shapes):
    """Centre line of the drawn wires in mm."""
    v = shapes["BATTERY_WIRES"].val()
    return v.Volume() / (3 * 1.6)


def export(rev, out_dir):
    parts = build(rev)

    assy = cq.Assembly(name=f"ServiceScope_rev{rev}")
    for p in parts:
        assy.add(p["shape"], name=p["name"])
    step_path = out_dir / f"appliance_rev{rev}.step"
    assy.save(str(step_path), exportType="STEP")

    bom_path = out_dir / f"bom_rev{rev}.csv"
    with open(bom_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance", "bom_line", "description", "category", "material",
                    "fastener_type", "fastener_size", "drive"])
        for p in parts:
            w.writerow([p["name"], p["bom_line"], p["desc"], p["cat"], p["mat"],
                        p["ftype"], p["size"], p["drive"]])

    gt_path = out_dir / f"ground_truth_rev{rev}.json"
    gt_path.write_text(json.dumps(GROUND_TRUTH[rev], indent=2), encoding="utf-8")

    (out_dir / f"constraints_rev{rev}.yaml").write_text(CONSTRAINTS.format(
        rev=rev, script="assemblies/generate_assembly.py", wire=wire_length(dict((p["name"], p["shape"]) for p in parts)),
        mounts="    mounts: [STANDOFF_1, STANDOFF_2, STANDOFF_3, STANDOFF_4]\n",
        thermal="  - {parts: [THERMAL_PAD, PCB]}\n"), encoding="utf-8")

    n_fast = sum(1 for p in parts if p["cat"] == "fastener")
    print(f"Rev {rev}: {len(parts)} parts ({n_fast} fasteners) -> {step_path.name}, "
          f"{bom_path.name}, {gt_path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output", help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in ("A", "B", "C"):
        export(r, out)
