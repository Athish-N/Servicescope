"""
ServiceScope preflight - is this file inside what the tool can judge?

Runs BEFORE the analysis. Result: ACCEPT, ACCEPT WITH WARNINGS or REJECT, with the reason
for every rule. The limits live in rules/limits.yaml.

Run from the servicescope folder:
  python -m core.preflight models/yourfile.step
Optional:  --bom models/yourfile_bom.csv   --limits rules/limits.yaml   --json out.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

GENERIC = re.compile(r"^(body|part|solid|shape|component|feature|unnamed|item|obj|object|node|"
                     r"surface|mesh|group|instance|default)[\s_\-.:]*\d*$", re.I)


def is_generic(name):
    n = name.strip()
    return (not n) or bool(GENERIC.match(n)) or bool(re.fullmatch(r"[\d\s_\-.:]+", n)) \
        or bool(re.fullmatch(r"[0-9a-f]{8}[-_0-9a-f]{8,}", n, re.I))


def preflight(parts, note, limits, extension=".step"):
    """parts: [{name, bounds, triangles, category?}]. Returns {verdict, checks, summary}."""
    L = limits
    checks = []

    def add(cid, level, msg):
        checks.append({"id": cid, "level": level, "message": msg})

    # 1. file type
    if extension.lower() not in L["file"]["allowed_extensions"]:
        add("file_type", "fail", f"'{extension}' is not supported. Export your CAD model as STEP "
            f"({', '.join(L['file']['allowed_extensions'])}). Mesh files (STL, OBJ) have no parts.")
        return _result(checks, {})
    add("file_type", "pass", f"{extension} file")

    n = len(parts)
    P = L["parts"]
    # 2. single body / part count
    if n < P["min_parts"]:
        add("part_count", "fail", f"only {n} part(s) found. The tool needs an assembly with separate "
            "parts, not one merged solid. Re-export with 'assembly' / 'keep structure' selected.")
        return _result(checks, {"parts": n})
    if n > P["max_parts"]:
        add("part_count", "fail", f"{n} parts is above the limit of {P['max_parts']}. "
            "Analyse a sub-assembly instead.")
        return _result(checks, {"parts": n})
    if n > P["warn_parts"]:
        add("part_count", "warn", f"{n} parts: the analysis will be slow (it grows with the square "
            "of the part count).")
    else:
        add("part_count", "pass", f"{n} parts")

    # 3. assembly structure / names
    if "no assembly names" in note.lower():
        add("structure", "warn", "the STEP file has no assembly structure; parts were split from "
            "one solid and have generic names.")
    generic = sum(is_generic(p["name"]) for p in parts)
    share = generic / n
    if share > L["names"]["warn_generic_share"]:
        add("names", "warn", f"{100 * share:.0f}% of the part names are generic (Body1, Part23 ...). "
            "Part types will be guessed from shape, so expect more rows to review.")
    else:
        add("names", "pass", f"{100 * (1 - share):.0f}% of the part names are meaningful")

    # 4. size / units
    lo = np.min([np.asarray(p["bounds"][0]) for p in parts], axis=0)
    hi = np.max([np.asarray(p["bounds"][1]) for p in parts], axis=0)
    longest = float(np.max(hi - lo))
    S = L["size"]
    if longest < S["min_assembly_mm"]:
        add("units", "warn", f"the whole assembly is only {longest:.2f} mm long: the file may be "
            "in metres or inches, so every size-based rule could be wrong.")
    elif longest > S["max_assembly_mm"]:
        add("units", "warn", f"the whole assembly is {longest:.0f} mm long: the file may be in "
            "micrometres, so every size-based rule could be wrong.")
    else:
        add("units", "pass", f"assembly is {longest:.0f} mm long (plausible millimetres)")

    # 5. tiny parts
    tiny = [p["name"] for p in parts if float(np.max(np.asarray(p["bounds"][1]) -
                                                     np.asarray(p["bounds"][0]))) < P["min_longest_mm"]]
    if len(tiny) / n > P["warn_tiny_share"]:
        add("tiny_parts", "warn", f"{len(tiny)} parts are under {P['min_longest_mm']} mm "
            "(sketch geometry or threads?). They can distort contacts.")

    # 6. detail / speed
    G = L["geometry"]
    tri = sum(p.get("triangles", 0) for p in parts)
    heavy = [p["name"] for p in parts if p.get("triangles", 0) > G["warn_part_triangles"]]
    if tri > G["warn_total_triangles"] or heavy:
        add("detail", "warn", f"{tri:,} triangles in total"
            + (f"; very detailed parts: {', '.join(heavy[:3])}" if heavy else "")
            + ". Expect a slow run. Consider removing thread detail from the CAD.")

    # 7. housing
    sizes = sorted((float(np.prod(np.maximum(np.asarray(p["bounds"][1]) - np.asarray(p["bounds"][0]), 1e-9)))
                    for p in parts), reverse=True)
    if len(sizes) > 1 and sizes[0] / sizes[1] < L["housing"]["warn_ratio"]:
        add("housing", "warn", "no single part is clearly the housing. Check which part is the "
            "fixed base and pass it with --fixed NAME.")

    # 8. what can be scored (only when categories are known)
    cats = [p.get("category") for p in parts]
    if any(cats):
        if not any(c == "fastener" for c in cats):
            add("fasteners", "warn", "the CAD file contains no screws or clips. If the real "
                "product has them, it is harder to service than this score says.")
        if not any(c == "component" for c in cats):
            add("components", "fail", "no part is marked as a component, so there is nothing to score. "
            "Mark the battery, circuit board, fan and similar parts as components in the part list.")
    return _result(checks, {"parts": n, "generic_names_pct": round(100 * share), "longest_mm": round(longest),
                            "triangles": tri})


def _result(checks, summary):
    levels = {c["level"] for c in checks}
    verdict = "REJECT" if "fail" in levels else ("ACCEPT WITH WARNINGS" if "warn" in levels else "ACCEPT")
    conf = {"ACCEPT": "High", "ACCEPT WITH WARNINGS": "Medium", "REJECT": "None"}[verdict]
    return {"verdict": verdict, "confidence": conf, "checks": checks, "summary": summary}


def print_result(res):
    icon = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}
    print(f"\nPREFLIGHT: {res['verdict']}   (report confidence: {res['confidence']})")
    for c in res["checks"]:
        print(f"  [{icon[c['level']]}] {c['message']}")
    if res["verdict"] == "REJECT":
        print("\nThe analysis was not run: the result would not be meaningful for this file.")
    elif res["verdict"] == "ACCEPT WITH WARNINGS":
        print("\nThe analysis can run. These warnings should appear next to the score in any report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check a STEP file against the supported limits")
    ap.add_argument("step")
    ap.add_argument("--bom", default=None)
    ap.add_argument("--limits", default="rules/limits.yaml")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    limits = yaml.safe_load(Path(args.limits).read_text(encoding="utf-8"))
    ext = Path(args.step).suffix
    if ext.lower() not in limits["file"]["allowed_extensions"]:
        res = preflight([], "", limits, ext)
    else:
        from core.loader import load_assembly      # needs cadquery, imported only here

        parts, report = load_assembly(args.step, args.bom)
        info = [{"name": p.name, "bounds": p.bounds.tolist(), "triangles": int(len(p.mesh.faces)),
                 "category": (p.category if p.category != "unknown" else None) if args.bom else None}
                for p in parts]
        res = preflight(info, report["note"], limits, ext)
    print_result(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2), encoding="utf-8")
