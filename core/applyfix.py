"""
Apply the best auto-fix: save the changed design as a STEP file and compare before and after.

  python -m core.applyfix assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv
"""
import argparse
import json
from pathlib import Path

import cadquery as cq

from core.contacts import build_contact_graph
from core.dashboard import build_dashboard
from core.pipeline import run_pipeline
from core.removal import find_attached, find_locking
from core.units import load_for_bom


def main():
    ap = argparse.ArgumentParser(description="Apply the top auto-fix")
    ap.add_argument("step")
    ap.add_argument("--bom", required=True)
    ap.add_argument("--fixed", default=None, help="part that stays in place (default: the largest)")
    ap.add_argument("--service", default=None, help="service records, as used for the original score")
    ap.add_argument("--fixes", default="runs/autofix.json")
    ap.add_argument("--out", default="runs/fix")
    args = ap.parse_args()

    fixes = json.loads(Path(args.fixes).read_text(encoding="utf-8"))
    if not fixes:
        raise SystemExit("No fix to apply.")
    fix = fixes[0]

    parts = load_for_bom(args.step, args.bom, shapes=True)
    G = build_contact_graph(parts, tol=0.1)
    moving = {fix["move"], *find_locking(parts, G).get(fix["move"], [])}
    moving |= {a for a, h in find_attached(parts, G).items() if h == fix["move"]}
    offset = [fix["mm"] if axis == fix["axis"] else 0 for axis in "XYZ"]

    assy = cq.Assembly(name="fixed_design")
    for p in parts:
        shape = p.shape.moved(cq.Location(cq.Vector(*offset))) if p.name in moving else p.shape
        assy.add(cq.Workplane().newObject([shape]), name=p.name)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new_step = out / "fixed_design.step"
    assy.save(str(new_step), "STEP")

    before = run_pipeline(args.step, out / "before", args.bom, fixed=args.fixed, service_path=args.service)
    after = run_pipeline(new_step, out / "after", args.bom, fixed=args.fixed, service_path=args.service)
    scores = [json.loads((out / tag / s["files"]["score"]).read_text(encoding="utf-8"))
              for tag, s in (("before", before), ("after", after))]
    html = build_dashboard(*scores, f"before/{before['files']['viewer']}",
                           f"after/{after['files']['viewer']}")
    (out / "dashboard.html").write_text(html, encoding="utf-8")

    print(f"Applied: move {fix['move']} {fix['mm']:+} mm along {fix['axis']}")
    print(f"Product score: {before['product']['final_score']} -> {after['product']['final_score']}")
    print(f"New CAD file: {new_step}")
    print(f"Dashboard: {out / 'dashboard.html'}")


if __name__ == "__main__":                              # needed: large files are read by worker processes
    main()
