"""
ServiceScope step 5b - compare two design revisions.

Run from the servicescope folder:
  python -m core.compare assemblies/output/score_revA.json assemblies/output/score_revB.json
Optional:  --out assemblies/output/comparison_AB.json
"""
import argparse
import json
from pathlib import Path

CRITERIA = ["access", "step_count", "fastener_complexity", "replaceability",
            "repair_time", "ergonomics", "modularity", "safety"]


def _delta(x, y):
    return None if x is None or y is None else round(y - x, 1)


def label(criterion):
    """Name of a criterion for the user. step_count keeps its old key but counts handling moves."""
    return {"step_count": "handling", "repair_time": "fastener time"}.get(criterion, criterion.replace("_", " "))


def _seconds(p):
    """The removal time the score is based on."""
    s = p["metrics"].get("scored_s")
    return None if s is None else round(s)


def compare(a, b):
    out = {"a": a["meta"].get("step_file"), "b": b["meta"].get("step_file"),
           "rules_a": a["meta"].get("rule_version"), "rules_b": b["meta"].get("rule_version"),
           "same_rules": a["meta"].get("rules_sha256") == b["meta"].get("rules_sha256"),
           "time_limits": [(r.get("time_limit") or {}).get("seconds") for r in (a, b)],
           "product": {"a": a["product"]["final_score"], "b": b["product"]["final_score"],
                       "delta": _delta(a["product"]["final_score"], b["product"]["final_score"])},
           "subsystems": {}, "parts": {},
           "only_in_a": [n for n in a["parts"] if n not in b["parts"]],
           "only_in_b": [n for n in b["parts"] if n not in a["parts"]]}
    for s in a["subsystems"]:
        if s in b["subsystems"]:
            x, y = a["subsystems"][s]["final_score"], b["subsystems"][s]["final_score"]
            out["subsystems"][s] = {"a": x, "b": y, "delta": _delta(x, y)}
    for n in a["parts"]:
        if n not in b["parts"]:
            continue
        pa, pb = a["parts"][n], b["parts"][n]
        both = bool(pa["criteria"] and pb["criteria"])       # False if either was not analysed
        out["parts"][n] = {
            "a": pa["final_score"], "b": pb["final_score"],
            "delta": _delta(pa["final_score"], pb["final_score"]),
            "steps": [pa["metrics"].get("n_steps"), pb["metrics"].get("n_steps")],
            "seconds": [_seconds(pa), _seconds(pb)],
            "range_s": [pa["metrics"].get("range_s"), pb["metrics"].get("range_s")],
            "gate": [pa["gate_triggered"], pb["gate_triggered"]],
            "safety": [pa.get("safety"), pb.get("safety")],
            "criteria_delta": {c: round(pb["criteria"][c]["score"] - pa["criteria"][c]["score"], 1)
                               for c in CRITERIA} if both else {},
            "why_changed": [f"{label(c)}: {pa['criteria'][c]['why']}  ->  {pb['criteria'][c]['why']}"
                            for c in CRITERIA
                            if pa["criteria"][c]["why"] != pb["criteria"][c]["why"]] if both else [],
        }
    return out


def show(c):
    sign = lambda d: "n/a" if d is None else f"{d:+.1f}"
    print(f"\nREVISION COMPARISON:  {c['a']}  ->  {c['b']}")
    if not c["same_rules"]:
        print("  WARNING: the two reports used different rule files. Scores are not comparable.")
    if c["time_limits"][0] != c["time_limits"][1]:
        print("  WARNING: the two reports used different time limits. Scores are not comparable.")
    p = c["product"]
    print(f"\nProduct score: {p['a']}  ->  {p['b']}   ({sign(p['delta'])})")

    print("\nSubsystems:")
    for s, d in c["subsystems"].items():
        print(f"  {s:<12} {str(d['a']):>5} -> {str(d['b']):>5}   {sign(d['delta'])}")

    print("\nComponents:")
    print(f"  {'part':<10} {'score A':>7} {'score B':>7} {'delta':>6} {'steps':>9} "
          f"{'seconds':>13} {'gate':>10}")
    for n, d in c["parts"].items():
        steps = f"{d['steps'][0]}->{d['steps'][1]}"
        mins = f"{d['seconds'][0]}->{d['seconds'][1]}"
        gate = f"{'Y' if d['gate'][0] else '-'}->{'Y' if d['gate'][1] else '-'}"
        print(f"  {n:<10} {str(d['a']):>7} {str(d['b']):>7} {sign(d['delta']):>6} {steps:>9} "
              f"{mins:>13} {gate:>10}")

    for key, name in (("only_in_a", c["a"]), ("only_in_b", c["b"])):
        if c[key]:
            print(f"\nOnly in {name}, so not compared: {', '.join(c[key])}")

    changed = {n: d for n, d in c["parts"].items() if d["why_changed"]}
    if changed:
        print("\nWhat changed and why:")
        for n, d in changed.items():
            print(f"  {n}:")
            for line in d["why_changed"]:
                print(f"    - {line}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare two design revisions")
    ap.add_argument("report_a")
    ap.add_argument("report_b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = json.loads(Path(args.report_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.report_b).read_text(encoding="utf-8"))
    res = compare(a, b)
    show(res)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nComparison written to {args.out}")
