"""
ServiceScope step 12 - hardware-assisted validation (depth camera, AR, ruler, mock-up).

The CAD model PREDICTS, for every screw, how much free space the screwdriver shaft and the
hand have (core/clearance.py). This module compares that prediction with what was MEASURED
on a physical or 3D-printed mock-up. Two ways to provide the measurement:

  A) a csv of numbers measured by ruler, calliper, AR headset or by hand-reading a depth image
  B) a point cloud from a depth camera (phone LiDAR, RealSense, Kinect ...), already expressed
     in the CAD coordinate frame in millimetres. The SAME clearance algorithm is run on the
     cloud, so the comparison is like for like.

What is NOT automatic: lining the point cloud up with the CAD model (registration). You either
place the mock-up at a known position and pass --transform, or align it in a free tool such
as CloudCompare and export the aligned cloud.

Commands (run from the servicescope folder):
  python -m core.hardware_validate guide --out validation/hardware_guide.txt
  python -m core.hardware_validate template --clearance assemblies/output/clearance_revA.json ^
        --out validation/measured_clearance.csv
  python -m core.hardware_validate compare --clearance assemblies/output/clearance_revA.json ^
        --measured validation/measured_clearance.csv --out validation/hardware_report.json
  python -m core.hardware_validate compare --clearance assemblies/output/clearance_revA.json ^
        --cloud validation/mockup_cloud.xyz --units mm --out validation/hardware_report.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.clearance import tube_gap, classify_gap

GUIDE = """Hardware validation - how to capture the evidence
==================================================

Goal: measure, on a real or 3D-printed mock-up of the product, the SAME two things the CAD
prediction gives for every screw:
  shaft gap : free space between the screwdriver shaft (radius shown in the template) and the
              nearest part, over the first 75 mm above the screw head
  hand gap  : free space between a 20 mm radius grip and the nearest part, from 75 mm to 175 mm
              above the screw head
A NEGATIVE gap means the tool or hand would hit something.

Set-up
  1. Build the mock-up at full scale (3D print the parts, or use a real product).
  2. Put the mock-up in the SAME state as the plan assumes: remove the parts listed in the
     'removed_before' column of the clearance json before measuring that screw.
  3. Do not look at the CAD prediction while measuring.

Method A - by hand / AR (simplest)
  - For each screw, hold a straight rod the size of the driver shaft on the screw head,
    pointing along the removal direction. Measure the smallest distance from the rod to any
    part, in mm. Write a negative number if the rod cannot be placed.
  - Repeat with a 40 mm diameter cylinder (a cardboard tube or a can) 75 mm above the head
    for the hand.
  - Fill validation/measured_clearance.csv (columns: fastener, shaft_gap_mm, hand_gap_mm, method).

Method B - depth camera
  1. Capture a point cloud of the opened mock-up from above and from the sides.
  2. Align it to the CAD frame (CloudCompare: align by picking 3+ matching points).
  3. Export as .xyz (x y z per line) or ASCII .ply, in millimetres (or say --units m).
  4. Run the compare command with --cloud.
  Registration errors of 1-2 mm are normal; report the alignment error you measured.

Report: the agreement per screw, the mean absolute error, the bias (does the CAD over- or
under-estimate the room?), and how often ok / tight / blocked agrees.
"""


# ------------------------------------------------------------------ point cloud input
def read_cloud(path, units="mm", transform=None):
    """.xyz / .txt (x y z per line) or ASCII .ply. Returns an (n,3) array in millimetres."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if p.suffix.lower() == ".ply":
        if not lines or not lines[0].startswith("ply"):
            raise SystemExit("Not a PLY file.")
        fmt = next((l for l in lines if l.startswith("format")), "")
        if "ascii" not in fmt:
            raise SystemExit("Binary PLY is not supported here. Export ASCII PLY or .xyz.")
        n = int(next(l.split()[-1] for l in lines if l.startswith("element vertex")))
        start = lines.index("end_header") + 1
        data = [l.split()[:3] for l in lines[start:start + n]]
    else:
        data = [l.replace(",", " ").split()[:3] for l in lines if l.strip() and not l.startswith("#")]
    pts = np.array([[float(x) for x in r] for r in data if len(r) >= 3], float)
    pts *= {"mm": 1.0, "cm": 10.0, "m": 1000.0}[units]
    if transform:
        T = np.array(json.loads(Path(transform).read_text(encoding="utf-8")), float).reshape(4, 4)
        pts = pts @ T[:3, :3].T + T[:3, 3]
    return pts


def measure_from_cloud(cloud, clearance, margin_mm=1.5, kth=10):
    """Run the clearance algorithm on a point cloud. Returns {fastener: {shaft_gap_mm, hand_gap_mm}}.
    margin_mm: the tube starts this far above the screw head, so sensor noise on the head's own
    surface is not mistaken for an obstacle (use about 3x the camera noise).
    kth: an obstacle needs at least this many points, so stray noise points do not count."""
    C = clearance["settings"]
    axis_of = {"+X": (0, 1), "-X": (0, -1), "+Y": (1, 1), "-Y": (1, -1), "+Z": (2, 1), "-Z": (2, -1)}
    out = {}
    for name, f in clearance["fasteners"].items():
        ax, sg = axis_of[f["direction"]]
        tip = np.array(f["tip"], float)
        g_s, _ = tube_gap({"cloud": cloud}, tip, ax, sg, margin_mm, C["shaft_length_mm"], f["shaft_radius_mm"], kth=kth)
        g_h, _ = tube_gap({"cloud": cloud}, tip, ax, sg, C["shaft_length_mm"],
                          C["shaft_length_mm"] + C["hand_length_mm"], C["hand_radius_mm"], kth=kth)
        out[name] = {"shaft_gap_mm": g_s, "hand_gap_mm": g_h}
    return out


# ------------------------------------------------------------------ comparison
def compare(clearance, measured):
    """measured: {fastener: {shaft_gap_mm, hand_gap_mm}} (None = nothing nearby / not measured)."""
    tight = clearance["settings"]["tight_gap_mm"]
    FAR = 60.0                       # a 'nothing within range' gap is treated as this much room
    rows, agree_s, agree_h, err_s, err_h = [], 0, 0, [], []
    n_s = n_h = 0
    for name, pred in clearance["fasteners"].items():
        m = measured.get(name)
        if not m:
            continue
        row = {"fastener": name}
        ps = FAR if pred["shaft_gap_mm"] is None else pred["shaft_gap_mm"]
        ph = FAR if pred["hand_gap_mm"] is None else pred["hand_gap_mm"]
        if "shaft_gap_mm" in m and (m["shaft_gap_mm"] is not None or m.get("explicit_far")):
            ms = FAR if m["shaft_gap_mm"] is None else m["shaft_gap_mm"]
            err_s.append(ms - ps)
            n_s += 1
            ok = classify_gap(ms, tight) == classify_gap(ps, tight)
            agree_s += ok
            row.update(shaft_pred=round(ps, 2), shaft_meas=round(ms, 2), shaft_status_agrees=bool(ok))
        if "hand_gap_mm" in m and (m["hand_gap_mm"] is not None or m.get("explicit_far")):
            mh = FAR if m["hand_gap_mm"] is None else m["hand_gap_mm"]
            err_h.append(mh - ph)
            n_h += 1
            ok = (mh < 0) == (ph < 0)
            agree_h += ok
            row.update(hand_pred=round(ph, 2), hand_meas=round(mh, 2), hand_status_agrees=bool(ok))
        rows.append(row)

    def stats(e):
        if not e:
            return {"n": 0}
        e = np.array(e)
        return {"n": len(e), "mean_abs_error_mm": round(float(np.abs(e).mean()), 2),
                "bias_mm": round(float(e.mean()), 2),
                "bias_meaning": ("CAD under-estimates the room" if e.mean() > 0.5 else
                                 "CAD over-estimates the room" if e.mean() < -0.5 else "no clear bias")}
    return {"items": rows,
            "shaft": {**stats(err_s), "status_agreement": round(agree_s / n_s, 3) if n_s else None},
            "hand": {**stats(err_h), "blocked_agreement": round(agree_h / n_h, 3) if n_h else None}}


def read_measured(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
            name = r.get("fastener", "")
            if not name:
                continue
            rec = {}
            for k in ("shaft_gap_mm", "hand_gap_mm"):
                try:
                    rec[k] = float(r.get(k, "").replace(",", "."))
                except ValueError:
                    pass
            if rec:
                out[name] = rec
    return out


def print_report(rep):
    print("\nHARDWARE VALIDATION: CAD prediction vs measurement")
    for part, label in (("shaft", "screwdriver shaft gap"), ("hand", "hand gap")):
        s = rep[part]
        if not s["n"]:
            print(f"  {label}: no measurements")
            continue
        key = "status_agreement" if part == "shaft" else "blocked_agreement"
        print(f"  {label}: n = {s['n']}, mean absolute error {s['mean_abs_error_mm']} mm, "
              f"bias {s['bias_mm']} mm ({s['bias_meaning']}), status agreement "
              f"{100 * s[key]:.0f}%")
    bad = [r for r in rep["items"] if not r.get("shaft_status_agrees", True)
           or not r.get("hand_status_agrees", True)]
    for r in bad:
        print(f"  DISAGREES: {r}")
    print("  (Measured on a mock-up; state the alignment error and the number of screws.)")


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Hardware-assisted validation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guide")
    g.add_argument("--out", default="validation/hardware_guide.txt")
    t = sub.add_parser("template")
    t.add_argument("--clearance", required=True)
    t.add_argument("--out", default="validation/measured_clearance.csv")
    c = sub.add_parser("compare")
    c.add_argument("--clearance", required=True)
    c.add_argument("--measured", default=None)
    c.add_argument("--cloud", default=None)
    c.add_argument("--units", default="mm", choices=["mm", "cm", "m"])
    c.add_argument("--transform", default=None, help="json 4x4 matrix cloud -> CAD frame")
    c.add_argument("--margin", type=float, default=1.5, help="mm above the head to ignore (sensor noise)")
    c.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.cmd == "guide":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(GUIDE, encoding="utf-8")
        print(f"Guide written to {args.out}")
    elif args.cmd == "template":
        cl = json.loads(Path(args.clearance).read_text(encoding="utf-8"))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fastener", "direction", "driver", "shaft_radius_mm", "removed_before",
                        "shaft_gap_mm", "hand_gap_mm", "method", "notes"])
            for n, v in cl["fasteners"].items():
                w.writerow([n, v["direction"], v["tool"], v["shaft_radius_mm"],
                            ";".join(v["removed_before"]), "", "", "", ""])
        print(f"Measurement sheet written to {args.out} (prediction columns left out on purpose)")
    else:
        cl = json.loads(Path(args.clearance).read_text(encoding="utf-8"))
        if args.cloud:
            cloud = read_cloud(args.cloud, args.units, args.transform)
            print(f"Point cloud: {len(cloud):,} points")
            measured = measure_from_cloud(cloud, cl, args.margin)
            for v in measured.values():
                v["explicit_far"] = True            # a cloud sees "nothing near" as lots of room
        elif args.measured:
            measured = read_measured(args.measured)
        else:
            raise SystemExit("Give --measured (csv) or --cloud (point cloud).")
        rep = compare(cl, measured)
        print_report(rep)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"\nReport written to {args.out}")
