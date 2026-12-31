"""
Repeatability of the preparation: two people prepare the same CAD file without talking to each other, and the results are compared.

  python -m core.repro runs/FIRST runs/SECOND [--out result.json]

Each person starts from the CAD file, corrects the part list and lets the tool score it. Part answers must not be handed over by
the memory of the tool, so the second person uses another computer, or "analyze --no-memory" with an own parts list.
"""
import argparse
import csv
import json
from pathlib import Path

from core.validate import kappa

FIELDS = ("category", "fastener_type", "fastener_size", "drive", "material", "repair", "position", "keep_near")


def _read(folder):
    folder = Path(folder)
    f = folder / "summary.json"
    s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if s.get("status") != "done":
        raise ValueError(f"{folder} holds no finished result")
    with open(folder / s["files"]["bom"], newline="", encoding="utf-8-sig") as h:
        rows = {r["instance"]: r for r in csv.DictReader(h)}
    return s, rows, json.loads((folder / s["files"]["score"]).read_text(encoding="utf-8"))


def compare(first, second):
    (sa, a, ra), (sb, b, rb) = _read(first), _read(second)
    if ra["meta"]["step_sha256"] != rb["meta"]["step_sha256"]:
        raise ValueError("both people must prepare the same CAD file; these are two different files")
    for key, what in (("code_sha256", "program version"), ("rules_sha256", "rules")):
        if ra["meta"].get(key) != rb["meta"].get(key):
            raise ValueError(f"the two results come from a different {what}; calculate both again")
    names = sorted(set(a) & set(b))
    value = lambda r, k: (r.get(k) or "").strip()
    different = [{"part": n, **{k: [value(a[n], k), value(b[n], k)] for k in FIELDS if value(a[n], k) != value(b[n], k)}}
                 for n in names if any(value(a[n], k) != value(b[n], k) for k in FIELDS)]
    kinds = [[value(r[n], "category") for n in names] for r in (a, b)]
    score = lambda r, n: (r["parts"].get(n) or {}).get("final_score")
    parts = [{"component": n, "scores": [score(ra, n), score(rb, n)], "safety": [(r["parts"].get(n) or {}).get("safety") for r in (ra, rb)]}
             for n in sorted(set(ra["parts"]) | set(rb["parts"]))]
    both = [abs(p["scores"][0] - p["scores"][1]) for p in parts if None not in p["scores"]]
    pa, pb = ra["product"]["final_score"], rb["product"]["final_score"]
    warn = []
    if sorted(sa["fixed"]) != sorted(sb["fixed"]):
        warn.append(f"different base parts: {', '.join(sa['fixed'])} and {', '.join(sb['fixed'])}")
    for who, rows in (("first", a), ("second", b)):
        n = sum(r.get("source") == "memory" for r in rows.values())
        if n:
            warn.append(f"{n} answers of the {who} result came from the memory of the tool, so they are not independent")
    if not any(r.get("source") == "user" for r in a.values()) or not any(r.get("source") == "user" for r in b.values()):
        warn.append("at least one result holds no answer that a person typed on the page: make sure that both people really checked the part list")
    return {"file": sa["input"], "parts": len(names), "agreement": sum(x == y for x, y in zip(*kinds)) / len(names), "kappa": kappa(*kinds),
            "different": different, "components": parts, "largest_difference": max(both, default=None),
            "safety_differs": [p["component"] for p in parts if p["safety"][0] != p["safety"][1]],
            "product": {"scores": [pa, pb], "difference": round(abs(pa - pb), 1) if None not in (pa, pb) else None}, "warnings": warn}


def show(r):
    print(f"{r['file']}: {r['parts']} parts prepared twice")
    print(f"  same category: {100 * r['agreement']:.0f}%, Cohen's kappa {r['kappa']:.2f} (1 = always the same, 0 = no better than chance)")
    print(f"  product score: {r['product']['scores'][0]} and {r['product']['scores'][1]}; largest difference of one component: {r['largest_difference']}")
    if r["safety_differs"]:
        print(f"  the safety result differs for {', '.join(r['safety_differs'])}")
    for d in r["different"]:
        print(f"  {d['part']}: " + ", ".join(f"{k} {v[0] or '-'} / {v[1] or '-'}" for k, v in d.items() if k != "part"))
    for w in r["warnings"]:
        print(f"  Note: {w}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare two independent preparations of the same CAD file")
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--out")
    args = ap.parse_args()
    try:
        r = compare(args.first, args.second)
    except ValueError as e:
        raise SystemExit(str(e))
    show(r)
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
