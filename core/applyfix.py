"""
Make a change auto-fix found: save the changed design as a STEP file with its parts list, write the list of
changes and compare before and after. --pick F2 makes one of the listed fixes; without it the moves are made.
Without a safe move, the page shows the other changes and explains what stops each move.

  python -m core.applyfix assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv
"""
import argparse
import csv
import json
from pathlib import Path

import cadquery as cq

from core.dashboard import build_dashboard, fix_card, page
from core import ai_classify, fixes as F
from core.autofix import describe
from core.pipeline import run_pipeline
from core.contacts import build_contact_graph
from core.removal import declare_plugs
from core.units import load_for_bom


def main():
    ap = argparse.ArgumentParser(description="Apply the moves found by auto-fix")
    ap.add_argument("step")
    ap.add_argument("--bom", required=True)
    ap.add_argument("--fixed", default=None, help="part that stays in place (default: the largest)")
    ap.add_argument("--service", default=None, help="service records, as used for the original score")
    ap.add_argument("--time-limit", default=None, help="as used for the original score")
    ap.add_argument("--fixes", default="runs/autofix.json")
    ap.add_argument("--pick", default=None, help="number of the fix to make, for example F2")
    ap.add_argument("--out", default="runs/fix")
    args = ap.parse_args()

    fixes = json.loads(Path(args.fixes).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    listed = fixes.get("fixes", [])
    fix = next((f for f in listed if f["id"] == args.pick), None)
    if args.pick and not fix:
        raise SystemExit(f"there is no fix {args.pick}")
    if not fix and not fixes["moves"]:
        (out / "dashboard.html").write_text(page("ServiceScope auto-fix", '<div class="wrap"><h1>ServiceScope - auto-fix</h1>'
                                                 + fix_card(fixes) + "</div>"), encoding="utf-8")
        print("No safe move improves the score.")
        return

    parts = load_for_bom(args.step, args.bom, shapes=True)
    ops = fix["ops"] if fix else [{"op": "shift", "parts": [m["move"], *m["with"]], "axis": m["axis"], "mm": m["mm"]}
                                  for m in fixes["moves"]]
    declare_plugs(parts, build_contact_graph(parts, tol=0.1))      # moved plugs stay connected
    new = F.rebuild(parts, ops)
    bom = out / "fixed_design_bom.csv"
    ai_classify.write_rows([{**p.bom, "instance": p.name} for p in new], bom)
    with open(out / "change_list.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "part", "change"])
        for kind, part, text in change_rows(fix, fixes["moves"], listed):
            w.writerow([kind, part, text])

    assy = cq.Assembly(name="fixed_design")
    for p in new:
        assy.add(cq.Workplane().newObject([p.shape]), name=p.name)

    new_step = out / "fixed_design.step"
    assy.save(str(new_step), "STEP")

    before = run_pipeline(args.step, out / "before", args.bom, fixed=args.fixed, service_path=args.service, time_limit=args.time_limit)
    after = run_pipeline(new_step, out / "after", bom, fixed=args.fixed, service_path=args.service, time_limit=args.time_limit)
    scores = [json.loads((out / tag / s["files"]["score"]).read_text(encoding="utf-8"))
              for tag, s in (("before", before), ("after", after))]
    html = build_dashboard(*scores, f"before/{before['files']['viewer']}",
                           f"after/{after['files']['viewer']}", fix_card(fixes, new_step.name, fix, after["product"]["final_score"]))
    (out / "dashboard.html").write_text(html, encoding="utf-8")

    for text in [fix["summary"]] if fix else map(describe, fixes["moves"]):
        print("Applied:", text)
    print(f"Product score: {before['product']['final_score']} -> {after['product']['final_score']}")
    print(f"New CAD file: {new_step}")
    print(f"Dashboard: {out / 'dashboard.html'}")


def change_rows(fix, moves, listed):
    """(kind, part, text): what to alter in CAD, what is still open, and what was checked."""
    made = [fix] if fix else [next((f for f in listed if f["type"] == "move" and f["part"] == m["move"]
                                    and f["ops"][0]["mm"] == m["mm"] and f["ops"][0]["axis"] == m["axis"]), None) for m in moves]
    out = []
    for i, f in enumerate(made):
        if f is None:                                  # a move after the first one is not in the list of single fixes
            out += [("design change", moves[i]["move"], describe(moves[i]))] + [("check", moves[i]["move"], c) for c in moves[i]["checks"]]
            continue
        out += [("verdict", f["part"], f["verdict"])] + [("design change", c["part"], c["change"]) for c in f["change_list"]]
        kinds = {"change": "to do in CAD", "unknown": "open question", "ok": "checked"}
        out += [(kinds[r], f["part"], c["text"]) for r in kinds for c in f["checks"] if c["result"] == r]
    return out


if __name__ == "__main__":                              # needed: large files are read by worker processes
    main()
