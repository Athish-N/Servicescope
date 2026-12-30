"""
ServiceScope step 8 - validation against experts, timed trials and hand-made truth.

Three commands:

0) demo      : fills SYNTHETIC sheets into validation_demo/ and shows what the report
               looks like. For learning only; never report these numbers.
1) templates : writes blank sheets to fill in (expert scores, timed trials,
               obstruction truth) plus a README with the protocol.
2) analyze   : compares the tool with
                 - 3 expert reviewers      -> rank correlation (target >= 0.8)
                 - timed disassembly       -> repair-time error (target < 20 %)
                 - obstruction truth list  -> recall (target > 90 %), also on the
                                              hard cases (blind fasteners, tight gaps)
               and with the baseline checklist (fasteners + steps).

Run from the servicescope folder:
  python -m core.validate templates --score-a runs/AB/A/appliance_revA_score.json ^
      --score-b runs/AB/B/appliance_revB_score.json --out-dir validation
  python -m core.validate analyze --score-a runs/AB/A/appliance_revA_score.json ^
      --score-b runs/AB/B/appliance_revB_score.json --experts validation/expert_scores.csv ^
      --trials validation/timed_trials.csv --truth validation/obstruction_truth.csv ^
      --out validation/validation_report.json
Any of --experts / --trials / --truth may be left out; that part is skipped.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

TARGETS = {"rho": 0.8, "time_err": 0.20, "recall": 0.90}
NAN = float("nan")


def _k(revision, component):
    """Case-insensitive key for (revision, component)."""
    return (str(revision).strip().upper(), str(component).strip().upper())


# ------------------------------------------------------------------ statistics
def rankdata(a):
    """Ranks starting at 1, ties get the average rank."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return NAN
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return NAN
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_ci(x, y, n=2000, seed=0):
    """95 % interval of Spearman rho by resampling the items."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(x), len(x))
        r = spearman(x[idx], y[idx])
        if not np.isnan(r):
            vals.append(r)
    if len(vals) < 100:
        return (NAN, NAN)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


# ------------------------------------------------------------------ loading
def load_items(score_paths):
    """score_paths: {label: path}. Returns {(label, component): dict}."""
    items = {}
    for label, path in score_paths.items():
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
        for comp, p in rep["parts"].items():
            if p["final_score"] is None:
                continue                       # not analysed: nothing to compare
            m = p["metrics"]
            steps = p["steps"]
            required = {s["part"] for s in steps[:-1]}
            for s in steps[:-1]:
                required.update(s.get("with", []))
            items[_k(label, comp)] = {
                "tool_score": p["final_score"],
                "n_steps": m.get("n_steps", 0),
                "n_fasteners": m.get("n_fasteners", 0),
                "est_min": m.get("estimated_repair_min"),
                "gate": p["gate_triggered"],
                "required_parts": {p.upper() for p in required},
                # baseline checklist: count fasteners and removal steps (higher = harder)
                "baseline_score": -(m.get("n_fasteners", 0) + m.get("n_steps", 0)),
            }
    return items


def _rows(path):
    """Read a csv written by Excel: any delimiter, any common encoding, lower-case headers."""
    if not Path(path).is_file():
        raise SystemExit(f"File not found: {path}\n"
                         "Make blank forms with: python -m core.validate templates, and fill them in first "
                         "(see validation\\README.txt).")
    raw = Path(path).read_bytes()
    text = ""
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text.strip() else ""
    delim = max([",", ";", "\t"], key=first.count)
    out = []
    for r in csv.DictReader(io.StringIO(text), delimiter=delim):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        if row.get("revision", "").upper() != "EXAMPLE":
            out.append(row)
    return out


def _num(s):
    try:
        return float(str(s).replace(",", "."))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ analysis
def analyze_experts(items, rows):
    by_rev, filled, unmatched = {}, 0, []
    for r in rows:
        v = _num(r.get("ease_1_to_10"))
        key = _k(r.get("revision", ""), r.get("component", ""))
        if v is None:
            continue
        filled += 1
        if key not in items:
            unmatched.append(key)
            continue
        by_rev.setdefault(r.get("reviewer", "?"), {})[key] = v
    if len(by_rev) == 0:
        if filled == 0:
            return {"error": (f"the file was read ({len(rows)} rows) but the ease_1_to_10 column is "
                              "empty in every row. Type a rating from 1 to 10 in that column, save "
                              "as CSV (not .xlsx), and run this again.")}
        known = sorted(items)[:3]
        return {"error": (f"no usable rows. Read {len(rows)} rows; {filled} have a number in "
                          f"ease_1_to_10; {len(unmatched)} of those have a revision/component "
                          f"that does not match the scores (first: {unmatched[:2]}; expected like {known}). "
                          f"Columns found: {sorted(rows[0].keys()) if rows else 'none'}")}

    out = {"reviewers": {}, "n_reviewers": len(by_rev)}
    for rv, scores in by_rev.items():
        keys = sorted(scores)
        t = [items[k]["tool_score"] for k in keys]
        e = [scores[k] for k in keys]
        b = [items[k]["baseline_score"] for k in keys]
        out["reviewers"][rv] = {
            "n_items": len(keys), "rho_tool": spearman(t, e), "rho_baseline": spearman(b, e),
            "ci95_tool": bootstrap_ci(t, e)}

    keys = sorted({k for s in by_rev.values() for k in s})
    cons = {k: float(np.mean([s[k] for s in by_rev.values() if k in s])) for k in keys}
    t = [items[k]["tool_score"] for k in keys]
    c = [cons[k] for k in keys]
    b = [items[k]["baseline_score"] for k in keys]
    out["consensus"] = {"n_items": len(keys), "rho_tool": spearman(t, c),
                        "rho_baseline": spearman(b, c), "ci95_tool": bootstrap_ci(t, c)}

    pairs = []
    names = sorted(by_rev)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = sorted(set(by_rev[names[i]]) & set(by_rev[names[j]]))
            if len(common) >= 3:
                pairs.append(spearman([by_rev[names[i]][k] for k in common],
                                      [by_rev[names[j]][k] for k in common]))
    out["inter_reviewer_rho"] = float(np.nanmean(pairs)) if pairs else NAN

    # safety gate vs expert concern (majority of reviewers who answered)
    conc = {}
    for r in rows:
        key = _k(r.get("revision", ""), r.get("component", ""))
        v = r.get("safety_concern_y_n", "").upper()
        if key in items and v in ("Y", "N"):
            conc.setdefault(key, []).append(v == "Y")
    if conc:
        tp = fp = fn = tn = 0
        for k, votes in conc.items():
            exp, tool = (sum(votes) / len(votes)) >= 0.5, items[k]["gate"]
            tp += exp and tool
            fp += (not exp) and tool
            fn += exp and (not tool)
            tn += (not exp) and (not tool)
        out["safety_gate"] = {"true_positive": int(tp), "false_positive": int(fp),
                              "false_negative": int(fn), "true_negative": int(tn)}
    return out


def analyze_trials(items, rows):
    obs = {}
    for r in rows:
        v = _num(r.get("minutes"))
        key = _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and key in items and items[key]["est_min"]:
            obs.setdefault(key, []).append(v)
    if not obs:
        return {"error": "no timed trials found"}
    per, errs = [], []
    for k in sorted(obs):
        mean = float(np.mean(obs[k]))
        est = float(items[k]["est_min"])
        err = abs(est - mean) / mean
        errs.append(err)
        per.append({"revision": k[0], "component": k[1], "trials": len(obs[k]),
                    "observed_min": round(mean, 2), "estimated_min": round(est, 2),
                    "error_pct": round(100 * err, 1)})
    return {"items": per, "mean_abs_pct_error": round(100 * float(np.mean(errs)), 1),
            "share_within_target": round(float(np.mean([e < TARGETS["time_err"] for e in errs])), 2),
            "n_items": len(per)}


def analyze_truth(items, rows):
    truth = {}
    for r in rows:
        key = _k(r.get("revision", ""), r.get("component", ""))
        if key in items and r.get("part"):
            truth.setdefault(key, {})[r["part"].strip().upper()] = r.get("tag", "").lower()
    if not truth:
        return {"error": "no truth rows found"}
    hit = tot = hit_h = tot_h = tool_total = tool_hit = 0
    per = []
    for k in sorted(truth):
        t, tool = truth[k], items[k]["required_parts"]
        got = {p for p in t if p in tool}
        hard = {p for p, tag in t.items() if tag in ("blind_fastener", "tight_gap")}
        hit += len(got); tot += len(t)
        hit_h += len(got & hard); tot_h += len(hard)
        tool_total += len(tool); tool_hit += len(tool & set(t))
        per.append({"revision": k[0], "component": k[1], "truth": len(t), "found": len(got),
                    "missed": sorted(set(t) - tool), "extra": sorted(tool - set(t))})
    return {"recall": round(hit / tot, 3) if tot else NAN,
            "recall_hard_cases": round(hit_h / tot_h, 3) if tot_h else NAN,
            "n_hard": tot_h, "precision": round(tool_hit / tool_total, 3) if tool_total else NAN,
            "items": per}


# ------------------------------------------------------------------ report
def _verdict(ok):
    return "MET" if ok else "NOT MET"


def print_report(rep):
    print("\n================ VALIDATION REPORT ================")
    e = rep.get("experts")
    if e:
        print("\n1) RANK CORRELATION WITH EXPERTS   (target: rho >= %.1f)" % TARGETS["rho"])
        if "error" in e:
            print("  ", e["error"])
        else:
            for rv, d in e["reviewers"].items():
                lo, hi = d["ci95_tool"]
                print(f"   {rv:<10} tool rho = {d['rho_tool']:.2f}  (95% CI {lo:.2f} to {hi:.2f})"
                      f"   baseline rho = {d['rho_baseline']:.2f}   n = {d['n_items']}")
            c = e["consensus"]
            lo, hi = c["ci95_tool"]
            print(f"   CONSENSUS  tool rho = {c['rho_tool']:.2f}  (95% CI {lo:.2f} to {hi:.2f})"
                  f"   baseline rho = {c['rho_baseline']:.2f}   -> {_verdict(c['rho_tool'] >= TARGETS['rho'])}")
            print(f"   Agreement between the experts themselves: rho = {e['inter_reviewer_rho']:.2f}"
                  "  (the tool cannot be expected to beat this)")
            if "safety_gate" in e:
                print(f"   Safety gate vs expert concern: {e['safety_gate']}")
    t = rep.get("trials")
    if t:
        print("\n2) REPAIR-TIME ERROR   (target: under %d%%)" % (TARGETS["time_err"] * 100))
        if "error" in t:
            print("  ", t["error"])
        else:
            for d in t["items"]:
                print(f"   {d['revision']}/{d['component']:<9} observed {d['observed_min']:>5} min   "
                      f"estimated {d['estimated_min']:>5} min   error {d['error_pct']:>5}%   ({d['trials']} trials)")
            print(f"   MEAN ABSOLUTE ERROR = {t['mean_abs_pct_error']}%   "
                  f"-> {_verdict(t['mean_abs_pct_error'] < 100 * TARGETS['time_err'])}   "
                  f"({int(100 * t['share_within_target'])}% of items under target)")
    o = rep.get("truth")
    if o:
        print("\n3) OBSTRUCTION RECALL   (target: above %d%%)" % (TARGETS["recall"] * 100))
        if "error" in o:
            print("  ", o["error"])
        else:
            print(f"   recall = {100 * o['recall']:.1f}%   -> {_verdict(o['recall'] > TARGETS['recall'])}")
            if o["n_hard"]:
                print(f"   recall on hard cases (blind fasteners, tight gaps, n = {o['n_hard']}) = "
                      f"{100 * o['recall_hard_cases']:.1f}%   -> {_verdict(o['recall_hard_cases'] > TARGETS['recall'])}")
            else:
                print("   no rows are tagged blind_fastener or tight_gap, so the hard-case recall is not measured")
            print(f"   precision = {100 * o['precision']:.1f}%")
            for d in o["items"]:
                if d["missed"] or d["extra"]:
                    print(f"   {d['revision']}/{d['component']}: missed {d['missed'] or '-'}  extra {d['extra'] or '-'}")
    print("\nNOTE: with this few items the numbers are indicative, not proof. Report n and the intervals.")


# ------------------------------------------------------------------ templates
README = """ServiceScope validation protocol
================================

You need three things. Fill them in and run the analysis (command at the bottom).

1. expert_scores.csv  (3 reviewers, blind)
   - Show the reviewers the CAD model of each revision (the STEP file in any viewer,
     or screenshots). Do NOT show them the tool's scores, heat map or sequence.
   - Each reviewer fills the rows with their own name in the 'reviewer' column:
       ease_1_to_10      1 = very hard to service, 10 = very easy
       safety_concern_Y_N  Y if they see a safety problem servicing that part
       comment           optional
   - Give every reviewer the same instructions: "How easy is it to remove and
     replace this component in the field with ordinary tools?"

2. timed_trials.csv  (stopwatch, a physical mock-up or a real product)
   - Use a 3D-printed mock-up of each revision with real screws, or a real product.
   - Start the clock when the tools are on the table and the housing is closed.
     Stop it when the component is fully out. Do 3 trials per row if you can.
   - One row per trial. Leave out items you did not time.

3. obstruction_truth.csv  (independent of the tool)
   - From the physical mock-up (or by inspecting the CAD yourself) list every part
     that must be taken off before a component can be removed. One row per part.
   - Fill 'tag' with blind_fastener (a screw hidden under another part) or
     tight_gap (a part that only just blocks, a few mm) for the hard cases; else leave it empty.
   - Do this BEFORE you look at the tool's sequence, so the check is fair.

Rows whose revision is EXAMPLE are ignored.

First analyse both versions with the current program, so that no old results are used:
  python -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
Then run:
  python -m core.validate analyze --score-a runs/AB/A/appliance_revA_score.json --score-b runs/AB/B/appliance_revB_score.json --experts validation/expert_scores.csv --trials validation/timed_trials.csv --truth validation/obstruction_truth.csv --out validation/validation_report.json
"""


def write_templates(items, out_dir, reviewers=("R1", "R2", "R3"), trials=3):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(items)

    with open(out / "expert_scores_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reviewer", "revision", "component", "ease_1_to_10",
                    "safety_concern_Y_N", "comment"])
        for rv in reviewers:
            for rev, comp in keys:
                w.writerow([rv, rev, comp, "", "", ""])

    with open(out / "timed_trials_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["revision", "component", "trial", "tester", "minutes", "notes"])
        for rev, comp in keys:
            for t in range(1, trials + 1):
                w.writerow([rev, comp, t, "", "", ""])

    with open(out / "obstruction_truth_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["revision", "component", "part", "tag"])
        w.writerow(["EXAMPLE", "BATTERY", "SOME_PART_NAME", "blind_fastener"])
        w.writerow(["EXAMPLE", "BATTERY", "ANOTHER_PART", ""])

    (out / "README.txt").write_text(README, encoding="utf-8")
    print(f"Templates written to {out}:")
    for n in ("expert_scores_template.csv", "timed_trials_template.csv",
              "obstruction_truth_template.csv", "README.txt"):
        print("  ", n)
    print("Copy each *_template.csv to the same name without '_template', then fill it in.")


# ------------------------------------------------------------------ demo (synthetic)
def write_demo(items, out_dir, seed=7):
    """Writes SYNTHETIC filled-in sheets so you can see what the report looks like.
    The ratings, times and truth lists are generated by this script. They are NOT
    validation data and must never be reported as results."""
    import random
    rnd = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(items)
    with open(out / "expert_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reviewer", "revision", "component", "ease_1_to_10",
                    "safety_concern_Y_N", "comment"])
        for rv in ("R1", "R2", "R3"):
            for rev, comp in keys:
                d = items[(rev, comp)]
                e = max(1, min(10, round(d["tool_score"] / 10 + rnd.uniform(-2, 2))))
                w.writerow([rv, rev, comp, e, "Y" if d["gate"] else "N", "SYNTHETIC"])
    with open(out / "timed_trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["revision", "component", "trial", "tester", "minutes", "notes"])
        for rev, comp in keys:
            for t in range(1, 4):
                est = items[(rev, comp)]["est_min"] or 5
                w.writerow([rev, comp, t, "synthetic", round(est * rnd.uniform(0.8, 1.3), 2), "SYNTHETIC"])
    with open(out / "obstruction_truth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["revision", "component", "part", "tag"])
        for i, (rev, comp) in enumerate(keys):
            for p in sorted(items[(rev, comp)]["required_parts"]):
                w.writerow([rev, comp, p, "blind_fastener" if "BRACKET_SCREW" in p else ""])
            if i == 0:
                w.writerow([rev, comp, "SYNTHETIC_MISSED_PART", "tight_gap"])


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validation templates and analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("templates", "analyze", "demo"):
        p = sub.add_parser(name)
        p.add_argument("--score-a", required=True)
        p.add_argument("--score-b", required=True)
        p.add_argument("--label-a", default="A")
        p.add_argument("--label-b", default="B")
        if name == "templates":
            p.add_argument("--out-dir", default="validation")
        elif name == "demo":
            p.add_argument("--out-dir", default="validation_demo")
        else:
            p.add_argument("--experts")
            p.add_argument("--trials")
            p.add_argument("--truth")
            p.add_argument("--out", default=None)
    args = ap.parse_args()

    items = load_items({args.label_a: args.score_a, args.label_b: args.score_b})
    if args.cmd == "templates":
        write_templates(items, args.out_dir)
    elif args.cmd == "demo":
        write_demo(items, args.out_dir)
        d = Path(args.out_dir)
        rep = {"SYNTHETIC": True, "warning": "generated by validate.py demo; not validation data",
               "items": len(items),
               "experts": analyze_experts(items, _rows(d / "expert_scores.csv")),
               "trials": analyze_trials(items, _rows(d / "timed_trials.csv")),
               "truth": analyze_truth(items, _rows(d / "obstruction_truth.csv"))}
        print("\n" + "*" * 66)
        print("*  DEMO: every rating, time and truth row below was GENERATED BY  *")
        print("*  THIS SCRIPT. It only shows what a report looks like.           *")
        print("*  It is NOT a validation result. Never quote these numbers.      *")
        print("*" * 66)
        print_report(rep)
        (d / "demo_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        print(f"\nSynthetic sheets and report are in {d}. Your real sheets in 'validation' are untouched.")
    else:
        rep = {"items": len(items)}
        if args.experts:
            rep["experts"] = analyze_experts(items, _rows(args.experts))
        if args.trials:
            rep["trials"] = analyze_trials(items, _rows(args.trials))
        if args.truth:
            rep["truth"] = analyze_truth(items, _rows(args.truth))
        print_report(rep)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
            print(f"\nReport written to {args.out}")