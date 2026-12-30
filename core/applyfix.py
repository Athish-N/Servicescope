"""
Make the moves auto-fix found: save the changed design as a STEP file and compare before and after.
Without a safe move, the page explains what stops each one.

  python -m core.applyfix assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv
"""
import argparse
import json
from pathlib import Path

import cadquery as cq

from core.dashboard import build_dashboard, fix_card, page
from core.autofix import describe
from core.pipeline import run_pipeline
from core.units import load_for_bom


def main():
    ap = argparse.ArgumentParser(description="Apply the moves found by auto-fix")
    ap.add_argument("step")
    ap.add_argument("--bom", required=True)
    ap.add_argument("--fixed", default=None, help="part that stays in place (default: the largest)")
    ap.add_argument("--service", default=None, help="service records, as used for the original score")
    ap.add_argument("--fixes", default="runs/autofix.json")
    ap.add_argument("--out", default="runs/fix")
    args = ap.parse_args()

    fixes = json.loads(Path(args.fixes).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not fixes["moves"]:
        (out / "dashboard.html").write_text(page("ServiceScope auto-fix", '<div class="wrap"><h1>ServiceScope - auto-fix</h1>'
                                                 + fix_card(fixes) + "</div>"), encoding="utf-8")
        print("No safe move improves the score.")
        return

    parts = load_for_bom(args.step, args.bom, shapes=True)
    offset = {p.name: [0.0, 0.0, 0.0] for p in parts}
    for move in fixes["moves"]:
        for name in (move["move"], *move["with"]):
            offset[name]["XYZ".index(move["axis"])] += move["mm"]

    assy = cq.Assembly(name="fixed_design")
    for p in parts:
        shape = p.shape.moved(cq.Location(cq.Vector(*offset[p.name]))) if any(offset[p.name]) else p.shape
        assy.add(cq.Workplane().newObject([shape]), name=p.name)

    new_step = out / "fixed_design.step"
    assy.save(str(new_step), "STEP")

    before = run_pipeline(args.step, out / "before", args.bom, fixed=args.fixed, service_path=args.service)
    after = run_pipeline(new_step, out / "after", args.bom, fixed=args.fixed, service_path=args.service)
    scores = [json.loads((out / tag / s["files"]["score"]).read_text(encoding="utf-8"))
              for tag, s in (("before", before), ("after", after))]
    html = build_dashboard(*scores, f"before/{before['files']['viewer']}",
                           f"after/{after['files']['viewer']}", fix_card(fixes, new_step.name))
    (out / "dashboard.html").write_text(html, encoding="utf-8")

    for move in fixes["moves"]:
        print("Applied:", describe(move))
    print(f"Product score: {before['product']['final_score']} -> {after['product']['final_score']}")
    print(f"New CAD file: {new_step}")
    print(f"Dashboard: {out / 'dashboard.html'}")


if __name__ == "__main__":                              # needed: large files are read by worker processes
    main()
