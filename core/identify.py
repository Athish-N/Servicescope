"""
How well are parts recognised when nobody can read their names? Every name is hidden, the parts are identified from shape
and neighbours, and the answers are compared with a parts list written by a person.

  python -m core.identify FILE.step=TRUTH.csv [FILE2.step=TRUTH2.csv ...] [--out result.json]

A safety error is a wrong answer that can make a product look safer or easier to repair than it is. "silent" means that the
part was not marked for a person to check, so nobody would notice.
"""
import argparse
import contextlib
import io
import json
import tempfile

CLASSES = ("component", "structure", "fastener", "other")


def compare(rows, truth_rows):
    """rows: the tool's answers, truth_rows: the parts list of a person. Both as lists of dicts."""
    from core.loader import clean_row
    truth = {t["instance"]: t for t in (clean_row(r)[0] for r in truth_rows)}
    rows = [r for r in rows if r["instance"] in truth]
    out = {"parts": len(rows), "accepted": sum(not r["review"] for r in rows),
           "accepted_right": sum(not r["review"] and r["category"] == truth[r["instance"]]["category"] for r in rows), "classes": {}, "safety": []}
    for c in CLASSES:
        t, s = {n for n, x in truth.items() if x["category"] == c} & {r["instance"] for r in rows}, {r["instance"] for r in rows if r["category"] == c}
        out["classes"][c] = _rates(len(t), len(s), len(t & s))
    for r in rows:
        t = truth[r["instance"]]
        cell, said = t["category"] == "component" and t.get("material") == "Li-ion", r["category"] == "component" and r.get("material") == "Li-ion"
        error = ("lithium battery missed" if cell and not said else "taken for a lithium battery" if said and not cell else
                 "fastener missed" if t["category"] == "fastener" != r["category"] else
                 "component missed" if t["category"] == "component" != r["category"] else None)
        if error:
            out["safety"].append({"part": r["instance"], "error": error, "said": r["category"], "silent": not r["review"]})
    return out


def _rates(truth, said, right):
    return {"truth": truth, "said": said, "right": right, "precision": right / said if said else None, "recall": right / truth if truth else None}


def together(results):
    """All files added up."""
    out = {k: sum(r[k] for r in results) for k in ("parts", "accepted", "accepted_right")}
    out["classes"] = {c: _rates(*(sum(r["classes"][c][k] for r in results) for k in ("truth", "said", "right"))) for c in CLASSES}
    out["safety"] = [e for r in results for e in r["safety"]]
    return out


def test_file(step, truth):
    from core.loader import read_table
    from core.pipeline import prepare
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        prep = prepare(step, folder, hide_names=True)
    return compare(prep.rows, read_table(truth))


def show(name, r):
    pct = lambda x: "  n/a" if x is None else f"{100 * x:4.0f}%"
    print(f"\n{name}: {r['parts']} parts. Accepted without asking: {r['accepted']}, of these right: {r['accepted_right']}")
    print("  class        labelled  said  right  precision  recall")
    for c, x in r["classes"].items():
        print(f"  {c:<12} {x['truth']:8} {x['said']:5} {x['right']:6}      {pct(x['precision'])}   {pct(x['recall'])}")
    quiet = [e for e in r["safety"] if e["silent"]]
    print(f"  safety errors: {len(r['safety'])}, of these not marked for a check: {len(quiet)}")
    for e in r["safety"]:
        print(f"    {e['part']}: {e['error']}, said {e['said']}{'  << nobody would be asked' if e['silent'] else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Identification with hidden names against a parts list written by a person")
    ap.add_argument("pairs", nargs="+", metavar="FILE.step=TRUTH.csv")
    ap.add_argument("--out")
    args = ap.parse_args()
    got = {}
    for pair in args.pairs:
        step, sep, truth = pair.rpartition("=")
        if not sep:
            raise SystemExit(f"{pair}: write FILE.step=TRUTH.csv")
        got[step] = test_file(step, truth)
        show(step, got[step])
    if len(got) > 1:
        got["all"] = together(list(got.values()))
        show("ALL FILES", got["all"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(got, f, indent=1)
