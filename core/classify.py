"""
ServiceScope step 7 - part classifier for ANY STEP assembly.

Reads a STEP file and writes a BOM template that guesses, for every part:
  category        structure | component | fastener | other
  fastener_type   screw | clip | rivet | adhesive | soldered
  fastener_size   M2 ... M8 (from the shank diameter or the name)
  drive           Phillips | Torx | Hex | slotted   (from the name; else assumed)
  material        only when the name says so (battery -> Li-ion, pcb -> FR4 ...)
plus a confidence (high / medium / low) and the reason for each guess.

IMPORTANT: this is a first draft. Open the CSV, fix the rows marked low, then use
it as the --bom file in the other steps. The tool never hides what it guessed.

Run from the servicescope folder:
  python -m core.classify path/to/model.step --out path/to/model_bom.csv
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- name rules
# (regex, category, fastener_type, material). First match wins, so order matters.
NAME_RULES = [
    (r"\b(labels?|stickers?|tape|foam|adhesive|glue|foot|feet|overlay)\b", "other", "adhesive", ""),
    (r"\bthermal pads?\b|\bpads?\b", "other", "adhesive", ""),
    (r"\b(screws?|bolts?)\b|\bm\d(\.\d)?x\d", "fastener", "screw", ""),
    (r"\b(clips?|snaps?|latch|hooks?)\b", "fastener", "clip", ""),
    (r"\brivets?\b", "fastener", "rivet", ""),
    (r"\b(nuts?|washers?|pins?|studs?)\b", "fastener", "screw", ""),
    (r"\b(battery|batteries|li ion|lipo|18650)\b", "component", "", "Li-ion"),
    (r"\bcells?\b", "component", "", ""),
    (r"\b(pcb|circuit|mainboard|motherboard|board)\b", "component", "", "FR4"),
    (r"\b(fan|motor|pump|compressor|blower|filter|heater|valve|relay|transformer|psu|"
     r"power supply)\b", "component", "", ""),
    (r"\b(pin headers?|headers?|usb|connectors?|sockets?|jack|ports?|plug|slot|switch|button|led|display|"
     r"lcd|tft|screen|sensor|speaker|buzzer|camera|microphone|mic|headphone|antenna|harness|cables?|"
     r"wires?|module)\b", "component", "", ""),
    (r"\b(cpu|gpu|sdram|ram|pmic|controller|transceiver|capacitors?|resistors?|inductors?|diodes?|"
     r"transistors?|crystal|oscillator|chip|ic)\b", "other", "soldered", ""),
    (r"\b(housing|case|enclosure|cover|lid|base|shell|chassis|frame|brackets?|mount|baffle|duct|"
     r"panel|plate|standoffs?|stands?|spacers?|gasket|seal|body|holder|cap)\b", "structure", "", ""),
]

# Circuit-board parts: a reference designator after ':' (0603-NO:C12) or a package code.
DESIGNATOR = re.compile(r":(c|r|l|d|q|u|ic|fb|led|sw|osc|y|x|j|tp|conn|rn)\d+$", re.I)
PACKAGE = re.compile(r"\b(0201|0402|0603|0805|1206|sot\s?\d+|sod\s?\d+|qfn\s?\d+|qfp\s?\d+|"
                     r"soic\s?\d+|tssop\s?\d+|bga\s?\d*|respack)\b", re.I)

DRIVE_WORDS = [(r"torx|star", "Torx"), (r"allen|hex|socket", "Hex"),
               (r"phillips|\bph\d|cross", "Phillips"), (r"slot", "slotted")]
METRIC = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]


# ---------------------------------------------------------------- geometry
def features(vertices, volume):
    """Shape numbers from a vertex cloud (numpy only)."""
    v = np.asarray(vertices, dtype=float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    size = hi - lo
    ax = int(np.argmax(size))
    others = [k for k in range(3) if k != ax]
    c = v[:, ax]
    band = 0.25 * (c.max() - c.min())

    def radial(mask):
        pts = v[mask]
        return max(float(np.ptp(pts[:, k])) for k in others) if len(pts) else 0.0

    r_lo, r_hi = radial(c <= c.min() + band), radial(c >= c.max() - band)
    box_vol = float(np.prod(np.maximum(size, 1e-9)))
    narrow, wide = min(r_lo, r_hi), max(r_lo, r_hi)
    return {
        "size": size, "axis": ax, "volume": abs(float(volume)),
        "fill": abs(float(volume)) / box_vol,
        "head_ratio": wide / narrow if narrow > 1e-9 else 1.0,
        "shank_d": narrow, "round_section": abs(size[others[0]] - size[others[1]]) < 0.15 * max(size[others]),
        "longest": float(size.max()), "thinnest": float(size.min()),
    }


def nearest_metric(d):
    best = min(METRIC, key=lambda m: abs(m - d))
    return f"M{best:g}" if abs(best - d) <= 0.35 else ""


# ---------------------------------------------------------------- one part
def classify_part(name, feat, is_largest=False):
    """Return dict(category, fastener_type, fastener_size, drive, material, confidence, reason)."""
    low = re.sub(r"[_\-.]+", " ", name.lower())
    out = {"category": "unknown", "fastener_type": "", "fastener_size": "", "drive": "",
           "material": "", "confidence": "low", "reason": ""}

    # 1) the name: the keyword nearest the END wins ("battery bracket" is a bracket)
    best = None
    for i, (pat, cat, ftype, mat) in enumerate(NAME_RULES):
        hits = list(re.finditer(pat, low))
        if hits:
            end = hits[-1].end()
            if best is None or end > best[0]:
                best = (end, i, hits[-1].group(0))
    if DESIGNATOR.search(name.strip()) or (PACKAGE.search(low) and feat["longest"] < 40):
        out.update(category="other", fastener_type="soldered", confidence="high",
                   reason="circuit-board part name: soldered, leaves with its board")
    elif best:
        _, i, word = best
        _, cat, ftype, mat = NAME_RULES[i]
        out.update(category=cat, fastener_type=ftype, material=mat, confidence="high",
                   reason=f"name contains '{word}'")
        if ftype == "soldered":
            if feat["longest"] > 25:       # too big for a chip: a separate module
                out.update(category="component", fastener_type="")
            out["confidence"] = "medium"

    # 2) the shape, when the name did not decide
    if out["category"] == "unknown":
        small = feat["longest"] <= 40
        if small and feat["round_section"] and feat["head_ratio"] >= 1.3:
            out.update(category="fastener", fastener_type="screw", confidence="medium",
                       reason="small round part with a wider head (looks like a screw)")
        elif small and feat["round_section"] and feat["longest"] >= 1.5 * feat["shank_d"] > 0:
            out.update(category="structure", confidence="low",
                       reason="small round post without a head (standoff or pin?)")
        elif is_largest:
            out.update(category="structure", confidence="medium",
                       reason="largest part: probably the housing")
        elif feat["thinnest"] < 0.8 and feat["longest"] < 60:
            out.update(category="other", fastener_type="adhesive", confidence="low",
                       reason="very thin small part (label or pad?)")
        else:
            out.update(category="unknown", confidence="low",
                       reason="could not tell: please set the category by hand")

    # 3) fastener details
    if out["category"] == "fastener":
        m = re.search(r"\bm(\d(?:\.\d)?)(?:x|_|\b)", low)
        if m:
            out["fastener_size"] = f"M{float(m.group(1)):g}"
        elif out["fastener_type"] in ("screw", "rivet") and feat["shank_d"] > 0:
            out["fastener_size"] = nearest_metric(feat["shank_d"])
        for pat, drive in DRIVE_WORDS:
            if re.search(pat, low):
                out["drive"] = drive
                break
        if not out["drive"]:
            if out["fastener_type"] == "screw":
                out["drive"] = "Phillips"
                out["reason"] += "; drive ASSUMED Phillips (not in the model)"
            else:
                out["drive"] = "none"
    return out


# ---------------------------------------------------------------- whole assembly
def classify_assembly(parts):
    """parts: list of (name, vertices, volume). Returns list of rows (dicts)."""
    feats = {n: features(v, vol) for n, v, vol in parts}
    largest = max(feats, key=lambda n: feats[n]["volume"])
    rows, lines = [], {}
    for name, _, _ in parts:
        c = classify_part(name, feats[name], is_largest=(name == largest))
        stem = re.sub(r"[_\- ]?\d+$", "", name) or name
        if stem not in lines:
            lines[stem] = 10 * (len(lines) + 1)
        rows.append({"instance": name, "bom_line": lines[stem],
                     "description": stem.replace("_", " ").title(), **c})
    return rows, largest


COLUMNS = ["instance", "bom_line", "description", "category", "material", "fastener_type",
           "fastener_size", "drive", "confidence", "reason"]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})


def print_summary(rows, largest, out):
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"\nClassified {len(rows)} parts: {counts}")
    print(f"Likely fixed housing: {largest}   (pass --fixed {largest} if it is wrong)")
    review = [r for r in rows if r["confidence"] == "low" or r["category"] == "unknown"]
    print(f"\nPlease review these {len(review)} row(s) in {out}:")
    for r in review:
        print(f"  {r['instance']:<22} -> {r['category']:<10} {r['reason']}")
    comps = [r["instance"] for r in rows if r["category"] == "component"]
    print(f"\nComponents that will be scored ({len(comps)}): {', '.join(comps) if comps else 'NONE - set some rows to component'}")
    if not comps:
        print("  The scoring step only scores parts whose category is 'component'.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Guess a BOM for any STEP assembly")
    ap.add_argument("step")
    ap.add_argument("--out", default=None, help="BOM csv to write (default: next to the STEP)")
    args = ap.parse_args()

    from core.loader import load_assembly      # needs cadquery, imported only here

    parts, report = load_assembly(args.step, None)
    print(report["note"])
    data = [(p.name, p.mesh.vertices, p.volume) for p in parts]
    rows, largest = classify_assembly(data)
    out = args.out or str(Path(args.step).with_suffix("")) + "_bom.csv"
    write_csv(rows, out)
    print_summary(rows, largest, out)
    print(f"\nBOM template written to {out}")
