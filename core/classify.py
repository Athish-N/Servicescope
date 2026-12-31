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
    (r"\b(labels?|stickers?|tape|foam|adhesive|glue|foot|feet|overlay|logo|magnets?|aufkleber|gaskets?|seals?)\b", "other", "adhesive", ""),
    (r"\bthermal pads?\b|\bpads?\b", "other", "adhesive", ""),
    (r"\b(heat ?set|heat ?stakes?|threaded inserts?|inserts?|pem)\b", "other", "pressed", ""),
    (r"\b(screws?|bolts?|[sbf]hcs|grub|schrauben?|vis|tornillos?)\b|螺丝|螺钉"
     r"|\b(din|iso|en) ?(84|85|912|933|931|965|966|7380|7984|7985|7991|4014|4017|4762|7045|7046|7047|10642|14580|14583)\b",
     "fastener", "screw", ""),
    (r"\b(clips?|snaps?|latch|hooks?|cable ties?|zip ?ties?|circlips?|retaining rings?|e clips?)\b", "fastener", "clip", ""),
    (r"\brivets?\b", "fastener", "rivet", ""),
    (r"\b(t ?nuts?|hammerhead( t ?nuts?)?|slot nuts?|nutensteine?)\b", "other", "pressed", ""),      # stays in its profile
    (r"\b(nuts?|nyloc|muttern?)\b|螺母|\b(din|iso|en) ?(934|985|555|439|4032|4035|10511)\b", "fastener", "nut", ""),
    (r"\b(washers?|shims?|unterlegscheiben?)\b|\b(din|iso|en) ?(125|127|433|7089|7090|9021)\b", "fastener", "washer", ""),
    (r"\b(pins?|dowels?|studs?)\b", "fastener", "screw", ""),
    (r"\b(battery|batteries|li ion|lipo|18650|akku|batterie)\b|电池", "component", "", "Li-ion"),
    (r"\bcells?\b", "component", "", ""),
    (r"\b(pcba?|circuit|mainboard|motherboard|board|raspberry( pi)?|arduino|platine|leiterplatte|octopus|skr|esp ?32)\b",
     "component", "", "FR4"),
    (r"\b(fans?|motors?|pumps?|compressor|blower|filters?|heaters?|valves?|relay|ssr|transformer|psu|nema ?\d+|"
     r"power supply|servos?|steppers?|solenoid|actuator|gearbox|encoder|l(ü|ue)fter|netzteil|pumpe)\b|电机|风扇", "component", "", ""),
    (r"\b(bearings?|kugellager|6\d\d(2rs|zz)?|f6\d\d(2rs|zz)?|lm\d+l?uu|mgn ?\d+[a-z]*|linear rail|gt2|pulleys?|"
     r"idlers?|sprockets?|hotend|nozzle|thermistor|extruder|heat ?break|hinges?|touchpad|trackpad|keyboard|springs?)\b", "component", "", ""),
    (r"\b(harness|cables?|wires?|wiring|kabel|fpc|ffc|ribbon|belts?|ptfe( tubes?)?|hoses?|tubing|bowden)\b(?!.*\b(tensioner|roller|pulley|idler|clamp|holder|gland|carrier|chain|duct|guide|mount|wheel)s?\b)", "component", "cable", ""),
    (r"\b(pin headers?|headers?|usb|hdmi|connectors?|sockets?|jack|ports?|plug|inlet|slot|switch|endstop|button|led|leds|display|"
     r"lcd|tft|screen|sensor|speaker|buzzer|camera|webcam|microphone|mic|headphone|antenna|module)\b", "component", "", ""),
    (r"\b(cpu|gpu|sdram|ram|pmic|controller|transceiver|capacitors?|resistors?|inductors?|diodes?|"
     r"transistors?|crystal|oscillator|chip|ic)\b", "other", "soldered", ""),
    (r"\b(housing|case|enclosure|cover|lid|base|shell|chassis|frame|brackets?|brk|mounts?|mounting|baffle|duct|bezel|"
     r"panels?|plate|standoffs?|stands?|spacers?|body|holders?|cap|extrusions?|profiles?|corner|"
     r"doors?|handles?|arm|support|carriage|tray|guide|retainer|block|knob|lens|carriers?|grill|grille|skirts?|diffuser|hinge|vhb|anchor|mask|upper|lower|left|right|geh(ä|ae)use|deckel|halter|rahmen|platte)\b",
     "structure", "", ""),
]

# Circuit-board parts: a reference designator after ':' (0603-NO:C12) or a package code.
DESIGNATOR = re.compile(r":(c|r|l|d|q|u|ic|fb|led|sw|osc|y|x|j|tp|conn|rn)\d+$", re.I)
PACKAGE = re.compile(r"\b(0201|0402|0603|0805|1206|sot\s?\d+|sod\s?\d+|qfn\s?\d+|qfp\s?\d+|"
                     r"soic\s?\d+|tssop\s?\d+|bga\s?\d*|respack)\b", re.I)

CHIP_SIZE = re.compile(r"\b(0201|0402|0603|0805|1206)\b")

DRIVE_WORDS = [(r"torx|star|14580|14583", "Torx"), (r"allen|hex|socket|[sbf]hcs|\b(912|7380|7984|7991|4762|10642|933|4017)\b", "Hex"),
               (r"phillips|\bph\d|cross|\b(965|7985|7045|7046|7047)\b", "Phillips"), (r"slot", "slotted")]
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
def name_rule(name):
    """What the name says, or None: dict(category, fastener_type, material, word).
    The keyword nearest the END wins ("battery bracket" is a bracket)."""
    raw = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", name)          # MotorMount -> Motor Mount
    low = " ".join(re.sub(r"[^\w.]+|_|(?<!\d)\.|\.(?!\d)", " ", raw.lower()).split())
    full = low
    low = re.sub(r"\b(v ?\d+|\d+|asm|assembly|step|stp|rev ?\w)$", "", low).strip()   # versions and counters
    low = re.sub(r"(?<=\w) for .*", "", low)                      # "cover for pcb" is a cover
    best = None
    for pat, cat, ftype, mat in NAME_RULES:
        hits = list(re.finditer(pat, low))
        if hits and (best is None or hits[-1].end() > best[0]):
            best = (hits[-1].end(), cat, ftype, mat, hits[-1].group(0))
    size = re.search(r"\bm\d(\.\d)?x\d+", low)
    if size and best is None:                          # "M3x8" and nothing else: a screw
        best = (size.end(), "fastener", "screw", "", size.group(0))
    if DESIGNATOR.search(name.strip()) or PACKAGE.search(full):
        return {"category": "other", "fastener_type": "soldered", "material": "", "word": "circuit-board part"}
    return dict(zip(("category", "fastener_type", "material", "word"), best[1:])) if best else None


def classify_part(name, feat, seen=None):
    """seen: what core/recognise.py says about the shape, or None.
    Return dict(category, fastener_type, fastener_size, drive, material, confidence, reason, label)."""
    out = {"category": "unknown", "fastener_type": "", "fastener_size": "", "drive": "",
           "material": "", "confidence": "low", "label": "", "reason": "neither the name nor the shape says what it is"}
    low = re.sub(r"[_\-]+", " ", name.lower())
    rule = name_rule(name)
    if rule and rule["word"] == "circuit-board part" and not (
            DESIGNATOR.search(name.strip()) or feat["longest"] < (8 if CHIP_SIZE.search(low) else 40)):
        rule = None                                    # "1206" can also be an article number
    if rule and rule["word"] in ("pin", "pins") and feat["thinnest"] < 0.8 and not feat["round_section"]:
        rule = {"category": "other", "fastener_type": "soldered", "material": "", "word": "pin, flat like a contact"}
    if rule:
        out.update({k: rule[k] for k in ("category", "fastener_type", "material")}, confidence="high",
                   reason=f"name contains '{rule['word']}'")
        if rule["word"] == "circuit-board part":
            out["reason"] = "circuit-board part name: soldered, leaves with its board"
        elif rule["fastener_type"] == "soldered":
            if feat["longest"] > 25:                   # too big for a chip: a separate module
                out.update(category="component", fastener_type="")
            out["confidence"] = "medium"
        # a name can mislead ("stepper upper" is a bracket): what matters is component or not, screw or not
        kind = lambda c, t: c if c == "component" else ("screw" if t == "screw" else "")
        if seen and seen["confidence"] != "low" and out["category"] != "unknown" and \
                kind(seen["category"], seen["fastener_type"]) != kind(out["category"], out["fastener_type"]) and \
                (seen["confidence"] == "high" or out["category"] == "component"):
            out.update(confidence="low", reason=out["reason"] + f", but the shape is a {seen['label']}: {seen['reason']}")
        elif seen and seen["category"] == "fastener" and out["category"] == "fastener":
            out.update(fastener_size=seen["fastener_size"], drive=seen["drive"])
    elif seen:
        out.update({k: seen[k] for k in out if k in seen})
        out["reason"] = f"{seen['label']}: {seen['reason']}"

    if out["category"] == "fastener":
        m = re.search(r"\bm(\d(?:\.\d)?)(?=x|\b)", low)
        if m:
            out["fastener_size"] = f"M{float(m.group(1)):g}"
        elif not out["fastener_size"] and out["fastener_type"] in ("screw", "rivet") and feat["shank_d"] > 0:
            out["fastener_size"] = nearest_metric(feat["shank_d"])
        for pat, drive in DRIVE_WORDS:
            if out["fastener_type"] == "screw" and re.search(pat, low):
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
def classify_assembly(parts, neighbours=None):
    """parts: list of Part. Returns (rows, name of the likely housing)."""
    from core.recognise import recognise
    feats = {p.name: features(p.mesh.vertices, p.volume) for p in parts}
    housing = max(parts, key=lambda p: float(np.prod(np.maximum(p.size, 1e-9)))).name
    seen = recognise(facts_of(parts), neighbours or {}, housing)
    rows, lines = [], {}
    for p in parts:
        c = classify_part(p.name, feats[p.name], seen[p.name])
        stem = re.sub(r"[_\- ]?\d+$", "", p.name) or p.name
        lines.setdefault(stem, 10 * (len(lines) + 1))
        rows.append({"instance": p.name, "bom_line": lines[stem],
                     "description": stem.replace("_", " ").title(), **c})
    return rows, housing


CONNECTOR = re.compile(r"\b(pin headers?|headers?|usb|hdmi|ethernet|rj ?45|connectors?|conn|sockets?|jack|ports?|plug|slot|jst\w*|"
                       r"headphone|terminal|switch|button|leds?)\b")


def settle_on_boards(rows, neighbours):
    """On a board that is drawn with its chips, the connectors are soldered as well: they leave with
    the board instead of being scored as parts of their own. Rows from a BOM are left alone."""
    row = {r["instance"]: r for r in rows}
    soldered = lambda n: row[n]["category"] == "other" and row[n].get("fastener_type") == "soldered"
    board_word = lambda r: r.get("material") == "FR4" or r.get("ai_label") == "Circuit board"
    boards = {n for n, r in row.items() if r["category"] == "component" and board_word(r)
              and sum(soldered(q) for q in neighbours.get(n, [])) >= 4}
    for n, r in row.items():
        if r["category"] not in ("component", "unknown") or r.get("source") in ("bom", "user", "memory", "assembly") or n in boards:
            continue
        on = [q for q in neighbours.get(n, []) if q in boards]
        low = re.sub(r"[_\W]+", " ", n.lower())
        kind = CONNECTOR.search(low + " " + (r.get("ai_label") or "").lower())
        if kind and len(on) == 1 and not any(row[q]["category"] == "fastener" for q in neighbours.get(n, [])):
            r.update(category="other", fastener_type="soldered", fastener_size="", drive="", material="",
                     confidence="medium", review="", reason=f"connector on {on[0]}: soldered, leaves with the board")


def settle_plugs(rows, neighbours):
    """A part named plug or connector that touches a cable is pulled by hand; the cable of one component leaves
    with it; the socket under the plug stays on its board. Rows from a BOM are left alone."""
    row = {r["instance"]: r for r in rows}
    mine = lambda n: row[n].get("source") not in ("bom", "user", "memory", "assembly")
    word = lambda n, w: re.search(w, re.sub(r"[_\W]+", " ", n.lower()))
    wire = lambda n: row[n].get("fastener_type") == "cable"
    for n in row:
        near = neighbours.get(n, [])
        if not (mine(n) and word(n, r"\b(plug|connector)\b") and any(map(wire, near))):
            continue
        say = dict(fastener_size="", drive="", material="", confidence="medium", review="")
        row[n].update(category="fastener", fastener_type="plug", reason="name says plug, and it touches a cable", **{**say, "drive": "none"})
        for q in near:
            boards = [b for b in neighbours.get(q, []) if row[b].get("material") == "FR4"]
            if mine(q) and word(q, r"\b(sockets?|headers?|receptacle)\b") and len(boards) == 1:
                row[q].update(category="other", fastener_type="soldered", reason=f"socket of {n} on {boards[0]}: leaves with the board", **say)
            ends = [b for b in neighbours.get(q, []) if row[b]["category"] == "component"]
            if mine(q) and wire(q) and len(ends) == 1:
                row[q].update(category="other", reason=f"wires of {ends[0]}, with the plug {n}", **say)


def facts_of(parts):
    """The input of core/recognise.py."""
    return [{"name": p.name, "verts": p.mesh.vertices, "faces": p.mesh.faces, "volume": p.volume,
             "bounds": p.bounds, "surf": p.geom["surf"] if p.geom else None, "geom_id": id(p.geom) if p.geom else None,
             "local": p.geom["verts"] if p.geom else p.mesh.vertices} for p in parts]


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
    from core.contacts import build_contact_graph
    G = build_contact_graph(parts)
    rows, largest = classify_assembly(parts, {n: list(G.neighbors(n)) for n in G})
    out = args.out or str(Path(args.step).with_suffix("")) + "_bom.csv"
    write_csv(rows, out)
    print_summary(rows, largest, out)
    print(f"\nBOM template written to {out}")
