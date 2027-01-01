"""
A test of the tool against people: first the predictions are frozen, then ratings, observations and times come in.

freeze()   writes predictions.json once: scores, times and removal lists with the hashes of the program, the rules, the
           CAD file and the parts list. A digest shows when the file was changed afterwards; someone who recomputes the
           digest is only found out when the first one was given to another person
add()      checks the rows of a form and appends them to the csv files core/validate.py reads
analyse()  compares both

  python -m core.study freeze runs/AB/A runs/AB/B --out studies/first
  python -m core.study freeze runs/AB/A+runs/AB/B runs/P2 runs/P3 --out studies/three     (+ joins versions of one product)
  python -m core.study report studies/first
  python -m core.study rehearse runs/AB/A+runs/AB/B runs/P2 runs/P3 --out rehearsal/one    (invented people and numbers)
"""
import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from core import validate
from core.viewer import blind

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FITS = ("time_factor.json", "access_term.json", "time_model.pkl")      # learned from trials; they change the times
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NONE = "(none)"                       # the component comes straight out: observed, and nothing was in the way
FILES = {"ratings": "expert_scores.csv", "trials": "timed_trials.csv", "steps": "steps.csv", "truth": "obstruction_truth.csv",
         "checklist": "checklist.csv"}
COLUMNS = {"ratings": ["reviewer", "revision", "component", "ease_1_to_10", "safety_concern_y_n", "comment", "date"],
           "trials": ["revision", "component", "trial", "tester", "minutes", "notes", "video_date", "date", "experience", "order", "errors", "damage", "video"],
           "steps": ["revision", "component", "trial", "tester", "step", "start_s", "end_s", "seconds"],
           "truth": ["observer", "revision", "component", "part", "tag", "date", "outsider"],
           "checklist": ["person", "revision", "component", "screws", "other_parts", "tools", "date"]}
FORMULA = ("=", "+", "-", "@")
FAKE = "FAKE"                         # the names in a rehearsal start with this; nowhere else may they
PERSON = {"ratings": "reviewer", "trials": "tester", "truth": "observer", "checklist": "person"}


@lru_cache(maxsize=1)
def code_sha():
    """Hash of the program files that decide a result, whatever their line endings."""
    h = hashlib.sha256()
    for f in sorted((ROOT / "core").glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def model_hashes(names=FITS):
    """{file: hash} of what was learned from people and is in use."""
    return {n: hashlib.sha256((MODELS / n).read_bytes()).hexdigest() for n in names if (MODELS / n).is_file()}


def _fits():
    """{file: {sha256, fitted_on}}. fitted_on is None when the file does not say what it was learned from."""
    out = {}
    for n, sha in model_hashes().items():
        try:
            raw = (MODELS / n).read_bytes()
            seen = json.loads(raw).get("fitted_on") if n.endswith(".json") else pickle.loads(raw)["report"].get("fitted_on")
        except (ValueError, KeyError, TypeError, AttributeError, pickle.UnpicklingError, ImportError, EOFError):
            seen = None
        out[n] = {"sha256": sha, "fitted_on": seen}
    return out


def _commit():
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return run("rev-parse", "HEAD") + (" with changes" if run("status", "--porcelain", "core", "rules") else "")
    except (OSError, subprocess.SubprocessError):
        return None


def _digest(d):
    return hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ predictions
def freeze(runs, out, products=None, rehearsal=False):
    """runs: {version label: folder of a finished run}. products: {version label: number}, the same number for versions of one
    product (default: all are). rehearsal: only invented data may go in. Returns the folder of the study."""
    out = Path(out)
    if (out / "predictions.json").exists():
        raise ValueError("predictions are already frozen here; use a new folder")
    versions, metas, views, fits = {}, [], {}, _fits()
    for label, folder in runs.items():
        folder = Path(folder)
        f = folder / "summary.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if s.get("status") != "done":
            raise ValueError(f"version {label} has no finished result")
        rep = json.loads((folder / s["files"]["score"]).read_text(encoding="utf-8"))
        nodes = json.loads((folder / f"{Path(s['input']).stem}_contacts.json").read_text(encoding="utf-8"))["nodes"]
        if not rep["meta"].get("code_sha256"):
            raise ValueError(f"version {label} was analysed by an older program; analyse it again first")
        metas.append(rep["meta"])
        if rep["meta"].get("models_sha256", model_hashes()) != model_hashes():
            raise ValueError(f"the time corrections in the models folder were changed after version {label} was analysed; analyse it again first")
        found = {}
        for name, i in validate.report_items(label, rep).items():
            p = rep["parts"][name]
            found[name] = {"score": i["tool_score"], "band": p["band"], "safety": p.get("safety"), "gate": i["gate"],
                           "seconds": round(i["est_min"] * 60, 1) if i["est_min"] else None, "n_steps": i["n_steps"],
                           "edim_s": round(i["edim_min"] * 60, 1) if i["edim_min"] else None, "second_name": i["second_name"],
                           "second_s": round(i["second_min"] * 60, 1) if i["second_min"] else None,
                           "range_s": p["metrics"].get("range_s"), "access": ((p.get("time") or {}).get("access") or {}).get("measured"),
                           "n_fasteners": i["n_fasteners"], "required_parts": sorted(i["required_parts"])}
        if not found:
            raise ValueError(f"version {label} has no component with a score")
        views[label] = blind((folder / s["files"]["viewer"]).read_text(encoding="utf-8"))
        versions[label] = {"product_no": (products or {}).get(label, 1), "step_file": s["input"], "step_sha256": rep["meta"]["step_sha256"],
                           "bom_sha256": hashlib.sha256((folder / s["files"]["bom"]).read_bytes()).hexdigest(),
                           "seen_in_fit": next((x for x in (validate.used_for_fitting(rep, m["fitted_on"]) for m in fits.values() if m["fitted_on"]) if x), None),
                           "product": {"score": rep["product"]["final_score"], "safety": rep["product"].get("safety")},
                           "parts": sorted(n["id"] for n in nodes if n["id"] not in s["fixed"]), "components": found}
    for key, what in (("rules_sha256", "rules"), ("code_sha256", "program version")):
        if len({m[key] for m in metas}) > 1:
            raise ValueError(f"the versions were not analysed with the same {what}; analyse both again")
    d = {"format": 1, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_sha256": metas[0]["code_sha256"],
         "git_commit": _commit(), "rules_sha256": metas[0]["rules_sha256"], "rule_version": metas[0].get("rule_version"),
         "models": {**fits, **{n: {"sha256": h} for n, h in model_hashes(("learned_parts.json",)).items()}}, "versions": versions}
    if rehearsal:
        d["rehearsal"] = True
    d["digest"] = _digest(d)
    out.mkdir(parents=True, exist_ok=True)
    for label, page in views.items():                  # the forms still work when the run is deleted
        (out / f"view_{label}.html").write_text(page, encoding="utf-8")
    with open(out / "predictions.json", "x", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return out


def load(folder):
    f = Path(folder) / "predictions.json"
    if not f.is_file():
        raise ValueError(f"there are no frozen predictions in {folder}")
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("digest") != _digest(d):
        raise ValueError("predictions.json was changed after it was frozen, so it proves nothing. Freeze again and repeat the test")
    return d


def items(d):
    """The predictions in the form core/validate.py compares."""
    out = {}
    for label, v in d["versions"].items():
        for name, c in v["components"].items():
            out[validate._k(label, name)] = {
                "product": v.get("product_no", 1), "tool_score": c["score"], "n_steps": c["n_steps"], "n_fasteners": c["n_fasteners"], "gate": c["gate"],
                "est_min": c["seconds"] / 60 if c["seconds"] else None, "required_parts": set(c["required_parts"]),
                "edim_min": c["edim_s"] / 60 if c.get("edim_s") else None, "second_name": c.get("second_name"),
                "second_min": c["second_s"] / 60 if c.get("second_s") else None,
                "baseline_score": -(c["n_fasteners"] + c["n_steps"])}
    return out


# ------------------------------------------------------------------ what people fill in
def rows(folder, kind):
    f = Path(folder) / FILES[kind]
    if not f.is_file():
        return []
    return [{k: v[1:] if v[:1] == "'" and v[1:2] in FORMULA else v for k, v in r.items()} for r in validate._rows(f)]


def _plain(x):
    return " ".join(str(x if x is not None else "").split())[:300]


def _cell(x):
    """Text that a spreadsheet does not take for a formula. rows() takes the mark off again."""
    x = str(x if x is not None else "")
    return "'" + x if x[:1] in FORMULA else x


def _number(x):
    x = validate._num(x)
    return x if x is not None and math.isfinite(x) else None


def add(folder, kind, new):
    """Check the rows of one form and keep all of them, or raise ValueError and keep none."""
    folder, d = Path(folder), load(folder)
    if kind not in PERSON or not isinstance(new, list) or not new or not all(isinstance(r, dict) for r in new):
        raise ValueError("nothing to save")
    now, who, old = datetime.now(timezone.utc).isoformat(timespec="seconds"), PERSON[kind], rows(folder, kind)
    key = lambda r: tuple(str(r.get(k, "")).strip().upper() for k in (who, "revision", "component"))
    done, out, steps = {key(r) for r in old}, [], []
    for r in new:
        r = {**{k: "" for k in COLUMNS[kind]}, **r, who: _plain(r.get(who)), "date": now}
        r.update({k: _plain(r[k]) for k in ("comment", "notes") if k in r})
        v = d["versions"].get(r["revision"])
        if not r[who]:
            raise ValueError("enter a name first")
        if r[who].upper().startswith(FAKE) != bool(d.get("rehearsal")):
            raise ValueError(f"this is a rehearsal: names must start with {FAKE}" if d.get("rehearsal") else "fake data does not belong in a real test")
        if not v or r["component"] not in v["components"]:
            raise ValueError(f"version {r['revision']} has no component {r['component']}")
        where = f"{r['revision']}, {r['component']}"
        if kind != "trials" and key(r) in done:
            raise ValueError(f"{r[who]} has already answered for {where}")
        if kind == "ratings":
            n = validate._num(r["ease_1_to_10"])
            if n is None or not 1 <= n <= 10:
                raise ValueError(f"{where}: the rating must be from 1 to 10")
            if r["safety_concern_y_n"] not in ("Y", "N", ""):
                raise ValueError(f"{where}: the safety answer must be Y or N")
        elif kind == "truth":
            if r["part"] != NONE and (r["part"] not in v["parts"] or r["part"] == r["component"]):
                raise ValueError(f"version {r['revision']} has no other part {r['part']}")
            if r["tag"] not in ("", "blind_fastener", "tight_gap"):
                raise ValueError(f"{where}: unknown tag")
            if r["outsider"] not in ("Y", "N", ""):
                raise ValueError(f"{where}: outsider must be Y or N")
        elif kind == "checklist":
            for k in ("screws", "other_parts", "tools"):
                n = _number(r[k])
                if n is None or n < 0 or n != int(n):
                    raise ValueError(f"{where}: {k.replace('_', ' ')} must be a whole number")
        else:
            if not (_number(r["minutes"]) or 0) > 0:
                raise ValueError(f"{where}: the time must be above 0")
            r["minutes"] = round(_number(r["minutes"]), 4)
            r["experience"] = _plain(r["experience"]).lower()
            if r["experience"] not in ("", "first", "practised"):
                raise ValueError(f"{where}: the experience must be first or practised")
            if str(r["errors"]).strip():
                n = _number(r["errors"])
                if n is None or n < 0 or n != int(n):
                    raise ValueError(f"{where}: errors must be a whole number")
                r["errors"] = int(n)
            r["damage"], r["video"] = _plain(r["damage"]), _plain(r["video"])
            r["order"] = 1 + sum(str(x["tester"]).strip().upper() == r[who].upper() for x in [*old, *out])
            r["trial"] = 1 + max([int(validate._num(x.get("trial")) or 0) for x in [*old, *out]
                                  if validate._k(x["revision"], x["component"]) == validate._k(r["revision"], r["component"])], default=0)
            last = 0.0
            for s in r.get("steps") or []:
                a, b = _number(s.get("start_s")), _number(s.get("end_s"))
                if a is None or b is None or not last - 1e-6 <= a < b:
                    raise ValueError(f"{where}: every step must end after it starts")
                last = b
                steps.append({**r, "step": _plain(s.get("step")), "start_s": round(a, 2), "end_s": round(b, 2), "seconds": round(b - a, 2)})
        out.append(r)
    _append(folder, kind, out)
    if steps:
        _append(folder, "steps", steps)


def _append(folder, kind, new):
    f, names = folder / FILES[kind], COLUMNS[kind]
    fresh = not f.is_file()
    if not fresh:
        with open(f, newline="", encoding="utf-8-sig") as h:
            old = csv.DictReader(h)
            have, kept = old.fieldnames or [], list(old)
        names = have + [c for c in names if c not in have]
        if names != have:                              # written by an older version: add the new columns
            part = f.with_suffix(".tmp")
            with open(part, "w", newline="", encoding="utf-8-sig") as h:
                w = csv.DictWriter(h, fieldnames=names, restval="", extrasaction="ignore")
                w.writeheader()
                w.writerows(kept)
            part.replace(f)
    with open(f, "a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as h:
        w = csv.DictWriter(h, fieldnames=names, restval="", extrasaction="ignore")
        if fresh:
            w.writeheader()
        w.writerows({k: _cell(v) for k, v in r.items()} for r in new)


# ------------------------------------------------------------------ result
def analyse(folder):
    """(frozen predictions, report, claims, warnings)."""
    d = load(folder)
    got = {k: rows(folder, k) for k in FILES}
    rep = validate.analyze(items(d), experts=got["ratings"], trials=got["trials"], truth=got["truth"], checklist=got["checklist"])
    notes = []
    early = lambda t: _time(t) and _time(t) < _time(d["frozen_at"])
    n = sum(bool(early(r.get("date"))) for k in PERSON for r in got[k])
    if n:
        notes.append(f"{n} rows are older than the frozen predictions, so they do not come from a blind test")
    n = sum(bool(early(r.get("video_date"))) for r in got["trials"])
    if n:
        notes.append(f"{n} videos are older than the frozen predictions")
    found = validate.claims(rep)
    seen = {v: x["seen_in_fit"] for v, x in d["versions"].items() if x.get("seen_in_fit")}
    if seen:
        said = " and ".join(f"version {v} ({how})" for v, how in seen.items())
        notes.append(f"the times were fitted on {said}. A test of the times needs another product")
        for c in found:
            if c["id"] in ("time", "saving", "tables") and c["verdict"] != "NO DATA":
                c.update(verdict="NOT A TEST", note=f"The times were fitted on {said}")
    elif any(n in FITS and not m.get("fitted_on") for n, m in d.get("models", {}).items()):
        notes.append("a time correction is in use that does not say what it was learned from. Trials that were used for it cannot prove that the times are right")
    if code_sha() != d["code_sha256"]:
        notes.append("the program was changed after the predictions were frozen. The frozen predictions are still the ones that are tested")
    t = rep.get("trials") or {}
    if t.get("first_attempts"):
        notes.append(f"{t['first_attempts']} first attempts are kept but not compared: the estimate is for someone who knows the product")
    if t.get("damaged"):
        notes.append(f"in {t['damaged']} trials something was damaged")
    if d.get("rehearsal"):
        notes.insert(0, "this is a rehearsal. Every person and every number is invented, so it proves nothing about the tool")
        for c in found:
            c["verdict"] = f"FAKE DATA: {c['verdict']}"
    return d, rep, found, notes


def rehearse(folder, seed=1):
    """Fills every form of a rehearsal with invented people and numbers, the same way the web page does."""
    d, rnd = load(folder), random.Random(seed)
    if not d.get("rehearsal"):
        raise ValueError("only a test frozen as a rehearsal may be filled with fake data")
    every = [(v, c, p) for v, x in d["versions"].items() for c, p in x["components"].items()]
    for n in range(1, 4):
        add(folder, "ratings", [dict(reviewer=f"{FAKE} expert {n}", revision=v, component=c, ease_1_to_10=rnd.randint(1, 10),
                                     safety_concern_y_n=rnd.choice("YN"), comment="invented") for v, c, _ in every])
    add(folder, "checklist", [dict(person=f"{FAKE} helper", revision=v, component=c, screws=rnd.randint(0, 12), other_parts=rnd.randint(0, 5),
                                   tools=rnd.randint(1, 3)) for v, c, _ in every])
    for n in range(3):
        add(folder, "trials", [dict(tester=f"{FAKE} tester", revision=v, component=c, minutes=rnd.uniform(0.3, 3), experience="practised", errors=rnd.randint(0, 2),
                                    notes="invented") for v, c, _ in every])
    for v, c, _ in every:
        others = [p for p in d["versions"][v]["parts"] if p != c]
        add(folder, "truth", [dict(observer=f"{FAKE} outsider", outsider="Y", revision=v, component=c, part=p, tag="")
                              for p in rnd.sample(others, min(len(others), rnd.randint(1, 6)))])


def _time(text):
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Freeze predictions and compare them with people")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "rehearse"):
        p = sub.add_parser(name)
        p.add_argument("runs", nargs="+", help="folders of finished runs, one per product; + joins versions of one product, older one first")
        p.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("folder")
    args = ap.parse_args()
    try:
        if args.cmd != "report":
            runs = dict(zip(LABELS, ((f, n) for n, r in enumerate(args.runs, 1) for f in r.split("+"))))
            out = freeze({k: f for k, (f, _) in runs.items()}, args.out, {k: n for k, (_, n) in runs.items()}, args.cmd == "rehearse")
            print("Frozen:", out / "predictions.json")
            if args.cmd == "rehearse":
                rehearse(out)
                args.folder = args.out
        if args.cmd != "freeze":
            d, rep, found, notes = analyse(args.folder)
            print(f"Predictions frozen at {d['frozen_at']}, program {d['code_sha256'][:12]}, rules {d['rules_sha256'][:12]}")
            for c in found:
                print(f"\n{c['claim']}\n  target {c['target']}, result {c['result']}, 95% interval {c['interval']}, data: {c['data']}\n"
                      f"  {c['verdict']}{'. ' + c['note'] if c['note'] else ''}")
            print()
            for line in [validate.alike_line(rep["alike"]), *validate.figure_lines(rep.get("figures") or {})]:
                print(line)
            for b in rep.get("baselines") or []:
                print(f"{b['label']:<40} rank correlation {'-' if b['rho'] is None else b['rho']}, time error "
                      f"{'-' if b['time_error_pct'] is None else str(b['time_error_pct']) + '%'}{'. ' + b['note'] if b['note'] else ''}")
            for n in notes:
                print("\nNote:", n)
    except ValueError as e:
        raise SystemExit(str(e))
