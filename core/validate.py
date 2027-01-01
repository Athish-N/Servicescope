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
# Below this much data there is no verdict. These minimums are the team's own choice, not a published standard.
MINIMUM = {"reviewers": 3, "rated": 10, "timed": 6, "trials": 3, "truth": 10}
NAN = float("nan")


def _k(revision, component):
    """Case-insensitive key for (revision, component)."""
    return (str(revision).strip().upper(), str(component).strip().upper())


def _same(items, keys):
    """For every key what it is, whatever its version: (product, component). Two versions of one battery are one component."""
    return [(items[k].get("product", 1), k[1]) for k in keys]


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


def _draws(n_items, groups, n, seed):
    """Random samples of the items. groups: items of one group (one component in two versions) are drawn together."""
    rng, names = np.random.default_rng(seed), list(dict.fromkeys(groups or []))
    if not names or len(names) == n_items:
        return (rng.integers(0, n_items, n_items) for _ in range(n))
    members = [np.array([i for i, g in enumerate(groups) if g == name]) for name in names]
    return (np.concatenate([members[j] for j in rng.integers(0, len(names), len(names))]) for _ in range(n))


def bootstrap_ci(x, y, n=2000, seed=0, groups=None):
    """95 % interval of Spearman rho by resampling the items."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    vals = []
    for idx in _draws(len(x), groups, n, seed):
        r = spearman(x[idx], y[idx])
        if not np.isnan(r):
            vals.append(r)
    if len(vals) < 100:
        return (NAN, NAN)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def bootstrap(n_items, value, n=2000, seed=0, groups=None):
    """95 % interval of value(indices) by resampling the items."""
    vals = []
    for idx in _draws(n_items, groups, n, seed):
        v = value(idx)
        if not np.isnan(v):
            vals.append(v)
    return (NAN, NAN) if len(vals) < 100 else tuple(float(np.percentile(vals, q)) for q in (2.5, 97.5))


def wilson(hit, n, z=1.959964):
    """95 % interval of a share (Wilson)."""
    if not n:
        return (NAN, NAN)
    p, d = hit / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0, mid - half)), float(min(1, mid + half)))


def kendall_w(table):
    """Agreement of several people who rated the same items: 0 = none, 1 = the same order. With ties."""
    R = np.array([rankdata(r) for r in table])
    m, n = R.shape
    if m < 2 or n < 3:
        return NAN
    ties = sum(float((c ** 3 - c).sum()) for r in R for c in [np.unique(r, return_counts=True)[1].astype(float)])
    s = float(((R.sum(0) - m * (n + 1) / 2) ** 2).sum())
    low = m * m * (n ** 3 - n) - m * ties
    return 12 * s / low if low > 0 else NAN


def icc(table):
    """Agreement of raters on the same scale, two-way random effects, absolute agreement (Shrout and Fleiss 1979): one rater
    alone = ICC(2,1), the mean of all = ICC(2,k). table: one row per rater."""
    x = np.asarray(table, float).T                     # items x raters
    n, k = x.shape
    if n < 3 or k < 2:
        return NAN, NAN
    m = x.mean()
    rows, cols = k * ((x.mean(1) - m) ** 2).sum(), n * ((x.mean(0) - m) ** 2).sum()
    bms, jms = rows / (n - 1), cols / (k - 1)
    ems = (((x - m) ** 2).sum() - rows - cols) / ((n - 1) * (k - 1))
    one, mean = bms + (k - 1) * ems + k * (jms - ems) / n, bms + (jms - ems) / n
    return (float((bms - ems) / one) if one else NAN, float((bms - ems) / mean) if mean else NAN)


def kappa(a, b):
    """Cohen's kappa of two people who sorted the same things into classes."""
    n = len(a)
    same = sum(x == y for x, y in zip(a, b)) / n
    chance = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in set(a) | set(b))
    return 1.0 if chance == 1 else (same - chance) / (1 - chance)


def agreement(est, obs):
    """How far estimates are from measurements. Bland-Altman: mean difference and the limits that hold 95 % of the differences.
    R2 is taken against the line estimate = measured, not against a fitted line, which would hide a constant error."""
    est, obs = np.asarray(est, float), np.asarray(obs, float)
    d = est - obs
    sd = float(d.std(ddof=1)) if len(d) > 1 else NAN
    total = float(((obs - obs.mean()) ** 2).sum())
    return {"n": len(d), "mape": float(100 * np.mean(np.abs(d) / obs)), "bias": float(d.mean()), "sd": sd,
            "limits": (float(d.mean() - 1.96 * sd), float(d.mean() + 1.96 * sd)), "r2": 1 - float((d ** 2).sum()) / total if total else NAN}


def practised(rows):
    """Trials that may be compared with the estimate: eDiM times are for someone who knows the product. No entry counts as practised."""
    return [r for r in rows if (r.get("experience") or "").strip().lower() != "first"]


# ------------------------------------------------------------------ fitting products and test products
def _names(rep):
    return sorted({str(x).upper() for n, p in rep["parts"].items() for x in (n, *(y for s in p["steps"] for y in (s["part"], *s.get("with", []))))})


def fitted_on(reports):
    """What a fit has seen, so that the same product cannot be used as a test later."""
    return [{"file": r["meta"].get("step_file"), "step_sha256": r["meta"].get("step_sha256"), "names": _names(r)} for r in reports]


SAME_PRODUCT = 0.7           # share of common part names; two different products of this project share up to 0.62


def used_for_fitting(rep, used):
    """"same file", "same product" (most part names are the same, so it is a version of it) or None."""
    if any(u["step_sha256"] == rep["meta"].get("step_sha256") for u in used):
        return "same file"
    mine = set(_names(rep))
    return "same product" if any(len(mine & set(u["names"])) >= SAME_PRODUCT * len(mine | set(u["names"])) for u in used if mine or u["names"]) else None


# ------------------------------------------------------------------ loading
def load_items(score_paths):
    """score_paths: {label: path}. Returns {(label, component): dict}."""
    items = {}
    for label, path in score_paths.items():
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
        items.update({_k(label, comp): i for comp, i in report_items(label, rep).items()})
    return items


def report_items(label, rep):
    """{component: what is compared} of one score report."""
    items = {}
    for comp, p in rep["parts"].items():
        if p["final_score"] is None:
            continue                       # not analysed: nothing to compare
        m = p["metrics"]
        second = (p.get("time") or {}).get("second") or {}
        steps = p["steps"]
        required = {s["part"] for s in steps[:-1]}
        for s in steps[:-1]:
            required.update(s.get("with", []))
        items[comp] = {
            "tool_score": p["final_score"],
            "n_steps": m.get("n_steps", 0),
            "n_fasteners": m.get("n_fasteners", 0),
            "est_min": m["scored_s"] / 60 if m.get("scored_s") else m.get("estimated_repair_min"),
            "edim_min": p["time"]["removal_s"] / 60 if p.get("time") else None,
            "second_min": second["removal_s"] / 60 if second.get("removal_s") else None, "second_name": second.get("name"),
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
    by_rev, filled, unmatched, outside = {}, 0, [], 0
    for r in rows:
        v = _num(r.get("ease_1_to_10"))
        key = _k(r.get("revision", ""), r.get("component", ""))
        if v is None:
            continue
        filled += 1
        if not 1 <= v <= 10:
            outside += 1
            continue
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

    out = {"reviewers": {}, "n_reviewers": len(by_rev), "out_of_range": outside}
    for rv, scores in by_rev.items():
        keys = sorted(scores)
        t = [items[k]["tool_score"] for k in keys]
        e = [scores[k] for k in keys]
        b = [items[k]["baseline_score"] for k in keys]
        out["reviewers"][rv] = {
            "n_items": len(keys), "rho_tool": spearman(t, e), "rho_baseline": spearman(b, e),
            "ci95_tool": bootstrap_ci(t, e)}

    keys = sorted({k for s in by_rev.values() for k in s})
    enough = lambda some: len(set(_same(items, [k for k in some if sum(k in s for s in by_rev.values()) >= MINIMUM["reviewers"]])))
    out["n_rated_by_enough"], out["n_different"] = enough(keys), len(set(_same(items, keys)))
    out["n_products"] = len({p for p, _ in _same(items, keys)})
    cons = {k: float(np.mean([s[k] for s in by_rev.values() if k in s])) for k in keys}
    t = [items[k]["tool_score"] for k in keys]
    c = [cons[k] for k in keys]
    b = [items[k]["baseline_score"] for k in keys]
    out["consensus"] = {"n_items": len(keys), "rho_tool": spearman(t, c),
                        "rho_baseline": spearman(b, c), "ci95_tool": bootstrap_ci(t, c, groups=_same(items, keys))}

    both = [k for k in keys if all(k in s for s in by_rev.values())]
    out["kendall_w"], out["n_rated_by_all"] = kendall_w([[s[k] for k in both] for s in by_rev.values()]) if len(both) >= 3 else NAN, len(set(_same(items, both)))
    hand = [k for k in keys if items[k].get("checklist") is not None]      # counted by a person, not by the tool
    h, ht, hc = ([f(k) for k in hand] for f in (lambda k: items[k]["checklist"], lambda k: items[k]["tool_score"], lambda k: cons[k]))
    at = lambda v, i: np.asarray(v, float)[i]
    out["checklist"] = {"n_items": len(hand), "rho_checklist": spearman(h, hc), "rho_tool": spearman(ht, hc),
                        "n_rated_by_enough": enough(hand),
                        "ci95_better": bootstrap(len(hand), lambda i: spearman(at(ht, i), at(hc, i)) - spearman(at(h, i), at(hc, i)), groups=_same(items, hand)) if len(hand) >= 3 else (NAN, NAN)}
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
    obs, given = {}, [r for r in rows if _num(r.get("minutes"))]
    rows = practised(given)
    for r in rows:
        v = _num(r.get("minutes"))
        key = _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and key in items and items[key]["est_min"]:
            obs.setdefault(key, []).append(v)
    if not obs:
        return {"error": "only first attempts were timed; practised trials are needed" if given and not rows else "no timed trials found"}
    per, errs = [], []
    for k in sorted(obs):
        mean = float(np.mean(obs[k]))
        est = float(items[k]["est_min"])
        err = abs(est - mean) / mean
        errs.append(err)
        per.append({"revision": k[0], "component": k[1], "trials": len(obs[k]),
                    "observed_min": round(mean, 2), "estimated_min": round(est, 2),
                    "error_pct": round(100 * err, 1)})
    return {"items": per, "ci95_pct": bootstrap(len(errs), lambda i: 100 * float(np.mean(np.asarray(errs)[i])), groups=_same(items, sorted(obs))) if len(errs) >= 3 else (NAN, NAN),
            "bias_pct": round(100 * float(np.mean([(d["estimated_min"] - d["observed_min"]) / d["observed_min"] for d in per])), 1),
            "mean_abs_pct_error": round(100 * float(np.mean(errs)), 1),
            "share_within_target": round(float(np.mean([e < TARGETS["time_err"] for e in errs])), 2),
            "first_attempts": len(given) - len(rows), "damaged": sum(bool((r.get("damage") or "").strip()) for r in given),
            "n_items": len(per), "n_timed_enough": len(set(_same(items, [k for k in obs if len(obs[k]) >= MINIMUM["trials"]])))}


def analyze_tables(items, rows):
    """Which time table fits the trials better, on the parts both can time? None without a second table."""
    names = [i["second_name"] for i in items.values() if i.get("second_min")]
    if not names:
        return None
    obs = {}
    for r in rows:
        v, key = _num(r.get("minutes")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and items.get(key, {}).get("second_min") and items[key].get("edim_min"):
            obs.setdefault(key, []).append(v)
    good = {k: float(np.mean(v)) for k, v in obs.items() if len(v) >= MINIMUM["trials"]}
    out = {"n_items": len(good), "better": None, "error_pct": {}, "ci95_difference": (NAN, NAN)}
    err = {}
    for name, col in (("eDiM", "edim_min"), (names[0], "second_min")):
        err[name] = np.array([100 * abs(items[k][col] - v) / v for k, v in good.items()])
        out["error_pct"][name] = round(float(err[name].mean()), 1) if len(good) else None
    if len(good) < MINIMUM["timed"]:
        return {**out, "verdict": f"TOO LITTLE DATA ({len(good)} of at least {MINIMUM['timed']} parts timed {MINIMUM['trials']} times)"}
    gap = err["eDiM"] - err[names[0]]
    lo, hi = out["ci95_difference"] = bootstrap(len(gap), lambda i: float(gap[i].mean()))
    out["better"] = "eDiM" if hi < 0 else names[0] if lo > 0 else None
    return {**out, "verdict": f"{out['better']} FITS BETTER" if out["better"] else "NO CLEAR DIFFERENCE"}


def analyze_savings(items, rows):
    """Is the second version really quicker to take apart, component by component? Welch interval of the difference."""
    from scipy import stats
    obs = {}
    for r in rows:
        v, key = _num(r.get("minutes")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and key in items and items[key]["est_min"]:
            obs.setdefault(key, []).append(60 * v)
    versions, pairs, out = {}, {}, []                      # the first two versions of every product
    for (label, comp), i in sorted(items.items()):
        versions.setdefault(i.get("product", 1), {})[label] = 1
    pairs = [list(v)[:2] for _, v in sorted(versions.items()) if len(v) >= 2]
    for labels, comp in [(p, c) for p in pairs for c in sorted({k[1] for k in obs})]:
        (ka, kb) = ((l, comp) for l in labels)
        if ka not in obs or kb not in obs:
            continue
        a, b = np.array(obs[ka]), np.array(obs[kb])
        d = {"component": comp, "versions": labels, "predicted_s": round(60 * (items[ka]["est_min"] - items[kb]["est_min"]), 1),
             "measured_s": round(float(a.mean() - b.mean()), 1), "trials": [len(a), len(b)], "ci95_s": (NAN, NAN)}
        if min(len(a), len(b)) >= 2:
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            if va + vb > 0:
                df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
                half = float(stats.t.ppf(0.975, df) * np.sqrt(va + vb))
            else:
                half = 0.0
            d["ci95_s"] = (round(d["measured_s"] - half, 1), round(d["measured_s"] + half, 1))
        lo, hi = d["ci95_s"]
        if min(len(a), len(b)) < MINIMUM["trials"]:
            d["verdict"] = f"TOO LITTLE DATA ({min(len(a), len(b))} of at least {MINIMUM['trials']} trials of each version)"
        elif lo <= 0 <= hi or abs(d["predicted_s"]) < 0.05:
            d["verdict"] = "NOT SHOWN"
        else:
            d["verdict"] = "CONFIRMED" if (lo > 0) == (d["predicted_s"] > 0) else "CONTRADICTED"
        out.append(d)
    return {"versions": pairs[0], "items": out} if out else {"error": "no component was timed in both versions"}


METHODS = {"steps": "Step count", "checklist": "Checklist by hand", "edim": "Plain eDiM time", "access": "eDiM with what was learned from trials",
           "score": "ServiceScope score"}


def baselines(items, experts, trials):
    """Every simpler method against the same people and the same stopwatch. A count becomes a time with one number of seconds per item,
    taken from the other components, so no component helps to predict itself."""
    rated, timed = {}, {}
    for r in experts:
        v, key = _num(r.get("ease_1_to_10")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and 1 <= v <= 10 and key in items:
            rated.setdefault(key, []).append(v)
    for r in practised(trials):
        v, key = _num(r.get("minutes")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and items.get(key, {}).get("edim_min"):
            timed.setdefault(key, []).append(v)
    counted = {k for k, i in items.items() if i.get("checklist") is not None}
    learned = any(i.get("edim_min") and i.get("est_min") and abs(i["est_min"] - i["edim_min"]) > 1e-3 * i["edim_min"] for i in items.values())
    amount = {"steps": lambda i: i["n_steps"], "checklist": lambda i: -i["checklist"], "edim": lambda i: i["edim_min"], "access": lambda i: i["est_min"],
              "score": lambda i: -i["tool_score"]}
    use = lambda have: sorted(set(have) & counted if len(set(have) & counted) >= 3 else have)      # the same components for every method
    R, T, out = use(rated), use(timed), []
    for m, get in amount.items():
        x = {"method": m, "label": METHODS[m], "rho": None, "n_rank": 0, "time_error_pct": None, "n_time": 0, "note": ""}
        off = "nobody counted by hand" if m == "checklist" and not counted else "not fitted, so the same as plain eDiM" if m == "access" and not learned else None
        if off:
            out.append({**x, "note": off})
            continue
        if len(R) >= 3 and all(get(items[k]) is not None for k in R) and (m != "checklist" or set(R) <= counted):
            r = spearman([-get(items[k]) for k in R], [np.mean(rated[k]) for k in R])
            x.update(rho=None if np.isnan(r) else round(r, 3), n_rank=len(R))
        if len(T) >= 3 and m != "score" and (m != "checklist" or set(T) <= counted):
            a, obs = np.array([get(items[k]) for k in T], float), np.array([np.mean(timed[k]) for k in T])
            if m in ("steps", "checklist"):
                rest = lambda v: v.sum() - v
                a = a * rest(a * obs) / np.maximum(rest(a * a), 1e-12)
                x["note"] = "one time per item, learned from the other components"
            x.update(time_error_pct=round(float(100 * np.mean(np.abs(a - obs) / obs)), 1), n_time=len(T))
        out.append(x)
    return out


def figures(items, experts, trials):
    """Figures without a target: they describe the data and are no claims."""
    timed, by = {}, {}
    for r in practised(trials):
        v, key = _num(r.get("minutes")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and v > 0 and items.get(key, {}).get("est_min"):
            timed.setdefault(key, []).append(60 * v)
    for r in experts:
        v, key = _num(r.get("ease_1_to_10")), _k(r.get("revision", ""), r.get("component", ""))
        if v is not None and 1 <= v <= 10 and key in items:
            by.setdefault(r.get("reviewer", "?"), {})[key] = v
    keys, out = sorted(timed), {}
    if len(keys) >= 3:
        out["time"] = {**agreement([60 * items[k]["est_min"] for k in keys], [np.mean(timed[k]) for k in keys]),
                       "enough": sum(len(v) >= MINIMUM["trials"] for v in timed.values()) >= MINIMUM["timed"]}
    both = [k for k in sorted(items) if by and all(k in s for s in by.values())]
    if len(by) >= 2 and len(both) >= 3:
        one, mean = icc([[s[k] for k in both] for s in by.values()])
        out["icc"] = {"one": one, "mean": mean, "raters": len(by), "n": len(both), "enough": len(by) >= MINIMUM["reviewers"] and len(both) >= MINIMUM["rated"]}
    return out


def alike(items):
    """How much the score ranks the components like the simple methods do (rank correlation). 1 = it adds nothing to them."""
    keys = [k for k, i in sorted(items.items()) if i.get("edim_min")]
    near = lambda get: round(r, 3) if not np.isnan(r := spearman([items[k]["tool_score"] for k in keys], [-get(items[k]) for k in keys])) else None
    return {"n": len(keys), "steps": near(lambda i: i["n_steps"]), "edim": near(lambda i: i["edim_min"])}


def alike_line(a):
    said = [f"{'-' if a[k] is None else format(a[k], '.2f')} with {name}" for k, name in (("steps", "counting steps"), ("edim", "the plain eDiM time"))]
    return (f"Without people: the score ranks {a['n']} components like the simple methods to this degree (rank correlation): {', '.join(said)}. "
            "1 would mean that it adds nothing to them. Which of them is right only the experts can show")


def analyze_truth(items, rows):
    """Lists made by people outside the team count alone as soon as there are any."""
    outside = [r for r in rows if r.get("outsider", "").upper() == "Y"]
    rows, truth = outside or rows, {}
    for r in rows:
        key = _k(r.get("revision", ""), r.get("component", ""))
        if key in items and r.get("part", "").strip().lower() == "(none)":
            truth.setdefault(key, {})                  # looked at: nothing has to come off first
        elif key in items and r.get("part"):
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
    return {"outsiders": len({r.get("observer", "").strip().upper() for r in outside}), "recall": round(hit / tot, 3) if tot else NAN,
            "recall_hard_cases": round(hit_h / tot_h, 3) if tot_h else NAN,
            "ci95_recall": wilson(hit, tot), "ci95_precision": wilson(tool_hit, tool_total), "n_listed_by_tool": tool_total,
            "n_rows": tot, "n_hard": tot_h, "precision": round(tool_hit / tool_total, 3) if tool_total else NAN,
            "items": per}


def analyze(items, experts=(), trials=(), truth=(), checklist=()):
    """Everything that can be compared, from rows as read by _rows()."""
    items = {k: dict(v) for k, v in items.items()}
    counts = {}
    for r in checklist:
        n = [_num(r.get(c)) for c in ("screws", "other_parts", "tools")]
        key = _k(r.get("revision", ""), r.get("component", ""))
        if key in items and None not in n:
            counts.setdefault(key, []).append(sum(n))
    for k, n in counts.items():
        items[k]["checklist"] = -float(np.mean(n))
    rep = {"items": len(items), "alike": alike(items)}
    if experts or trials:
        rep["baselines"], rep["figures"] = baselines(items, experts, trials), figures(items, experts, trials)
    for name, given, work in (("experts", experts, analyze_experts), ("trials", trials, analyze_trials),
                              ("savings", practised(trials), analyze_savings), ("truth", truth, analyze_truth)):
        if given:
            rep[name] = work(items, given)
    tables = analyze_tables(items, practised(trials)) if trials else None
    if tables:
        rep["tables"] = tables
    return rep


def claims(rep):
    """What may be said, one entry per claim. Without enough data there is no verdict; when the target lies
    inside the interval the result is called not certain."""
    out = []
    good = lambda k: (rep.get(k) or {"error": 1}) if "error" not in (rep.get(k) or {"error": 1}) else None

    def say(id, claim, target, value=None, ci=(NAN, NAN), data="none", have=0, need=1, what="", met=None, certain=True, unit="", note=""):
        f = lambda x: "-" if x is None or np.isnan(x) else f"{x:.0f}{unit}" if unit else f"{x:.2f}"
        if value is None or np.isnan(value):
            verdict = "NO DATA" if data == "none" else f"TOO LITTLE DATA ({have} of at least {need} {what})"
        elif have < need:
            verdict = f"TOO LITTLE DATA ({have} of at least {need} {what})"
        elif met is None:
            verdict = "MEASURED"
        else:
            verdict = "NOT MET" if not met else "MET" if certain else "MET, NOT CERTAIN"
            if met and not certain:
                note = (note + ". " if note else "") + "The target lies inside the interval: more data could still change the verdict"
        out.append({"id": id, "claim": claim, "target": target, "result": f(value), "interval": "-" if np.isnan(ci[0]) else f"{f(ci[0])} to {f(ci[1])}",
                    "data": data, "verdict": verdict, "note": note})
    e, t, o, s = good("experts"), good("trials"), good("truth"), good("savings")
    people = (f"{e['n_reviewers']} reviewers, {e['consensus']['n_items']} components ({e['n_different']} different, {e['n_products']} product{'s' * (e['n_products'] != 1)})"
              if e else "none")
    rated = dict(have=e["n_rated_by_enough"] if e else 0, need=MINIMUM["rated"], what=f"different components rated by {MINIMUM['reviewers']} reviewers")
    c = e["consensus"] if e else {"rho_tool": None, "ci95_tool": (NAN, NAN)}
    say("experts", "The scores rank components as experts do (rank correlation)", f"{TARGETS['rho']:g} or more", c["rho_tool"], c["ci95_tool"], people, **rated,
        met=bool(e) and c["rho_tool"] >= TARGETS["rho"], certain=c["ci95_tool"][0] >= TARGETS["rho"],
        note="Components of one product are not independent, so the interval is too narrow" if e else "")
    say("agreement", "The experts agree with each other (Kendall's W)", "none; the tool cannot be expected to do better", e["kendall_w"] if e else None,
        data=people, have=e["n_rated_by_all"] if e else 0, need=MINIMUM["rated"], what="different components rated by everyone")
    k = e["checklist"] if e else None
    say("checklist", "The scores are closer to the experts than a checklist filled in by hand (difference in rank correlation)", "above 0",
        k["rho_tool"] - k["rho_checklist"] if k else None, k["ci95_better"] if k else (NAN, NAN),
        f"{k['n_items']} components counted by hand" if k and k["n_items"] else people if e else "none", have=k["n_rated_by_enough"] if k else 0, need=MINIMUM["rated"],
        what="different components both rated and counted by hand", met=bool(k) and k["ci95_better"][0] > 0, note="Met only when the whole interval is above 0" if k else "")
    say("time", "The removal times are right (mean error)", f"under {100 * TARGETS['time_err']:.0f}%", t["mean_abs_pct_error"] if t else None,
        t["ci95_pct"] if t else (NAN, NAN), f"{t['n_items']} components, {sum(d['trials'] for d in t['items'])} trials" if t else "none",
        t["n_timed_enough"] if t else 0, MINIMUM["timed"], f"different components timed {MINIMUM['trials']} times", met=bool(t) and t["mean_abs_pct_error"] < 100 * TARGETS["time_err"],
        certain=bool(t) and t["ci95_pct"][1] < 100 * TARGETS["time_err"], unit="%",
        note=f"On average the tool is {abs(t['bias_pct']):.0f}% too {'slow' if t['bias_pct'] > 0 else 'quick'}" if t else "")
    b = rep.get("tables")
    if b:
        say("tables", f"Which time table fits better: {' or '.join(b['error_pct'])}", "none; the smaller error")
        low, high = b["ci95_difference"]
        out[-1].update(result=", ".join(f"{k} {v}%" for k, v in b["error_pct"].items() if v is not None) or "-", data=f"{b['n_items']} components",
                       interval="-" if np.isnan(low) else f"{low:.1f} to {high:.1f}", verdict=b["verdict"], note="The interval is the difference of the two errors in points")
    seen = f"{o['n_rows']} parts seen by people, {len(o['items'])} components" if o else "none"
    say("recall", "The parts that have to come off first are found (recall)", f"above {100 * TARGETS['recall']:.0f}%", 100 * o["recall"] if o else None,
        tuple(100 * x for x in o["ci95_recall"]) if o else (NAN, NAN), seen, o["n_rows"] if o else 0, MINIMUM["truth"], "parts seen by people",
        met=bool(o) and o["recall"] > TARGETS["recall"], certain=bool(o) and o["ci95_recall"][0] > TARGETS["recall"], unit="%",
        note="Not independent: no list came from someone outside the team" if o and not o["outsiders"] else "")
    say("precision", "The parts named by the tool really have to come off (precision)", "none set", 100 * o["precision"] if o else None,
        tuple(100 * x for x in o["ci95_precision"]) if o else (NAN, NAN), seen, o["n_listed_by_tool"] if o else 0, MINIMUM["truth"], "parts named by the tool", unit="%")
    say("saving", "The second version is as much quicker as predicted", "same direction, interval without 0")
    if s:
        words = [d["verdict"].split(" (")[0] for d in s["items"]]
        out[-1].update(data=f"{len(s['items'])} components timed in both versions", verdict=", ".join(f"{words.count(w)} {w}" for w in dict.fromkeys(words)),
                       note="; ".join(f"{d['component']}: predicted {d['predicted_s']:g} s, measured {d['measured_s']:g} s" for d in s["items"]))
    return out


# ------------------------------------------------------------------ report
def _verdict(ok, have=1, need=1, what=""):
    if have < need:
        return f"TOO LITTLE DATA ({have} of at least {need} {what})"
    return "MET" if ok else "NOT MET"


def figure_lines(f):
    """The figures in words."""
    out, few = [], " (below the smallest amount of data)"
    t, i = f.get("time"), f.get("icc")
    if t:
        out.append(f"Times of {t['n']} components: mean error {t['mape']:.0f}% (MAPE), bias {t['bias']:+.1f} s, 95% of the differences between "
                   f"{t['limits'][0]:.1f} and {t['limits'][1]:.1f} s (Bland-Altman), R2 {t['r2']:.2f} against estimate = measured{'' if t['enough'] else few}")
    if i:
        out.append(f"Agreement of {i['raters']} experts on {i['n']} components: ICC {i['one']:.2f} for one expert, {i['mean']:.2f} for their mean{'' if i['enough'] else few}")
    return out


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
                  f"   baseline rho = {c['rho_baseline']:.2f}   -> "
                  + _verdict(c["rho_tool"] >= TARGETS["rho"], e["n_rated_by_enough"], MINIMUM["rated"],
                             f"components rated by {MINIMUM['reviewers']} reviewers"))
            if e["out_of_range"]:
                print(f"   {e['out_of_range']} ratings are not between 1 and 10 and were left out")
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
                  f"-> {_verdict(t['mean_abs_pct_error'] < 100 * TARGETS['time_err'], t['n_timed_enough'], MINIMUM['timed'], 'components timed ' + str(MINIMUM['trials']) + ' times')}   "
                  f"({int(100 * t['share_within_target'])}% of items under target)")
    o = rep.get("truth")
    if o:
        print("\n3) OBSTRUCTION RECALL   (target: above %d%%)" % (TARGETS["recall"] * 100))
        if "error" in o:
            print("  ", o["error"])
        else:
            print(f"   recall = {100 * o['recall']:.1f}%   -> {_verdict(o['recall'] > TARGETS['recall'], o['n_rows'], MINIMUM['truth'], 'listed parts')}")
            if o["n_hard"]:
                print(f"   recall on hard cases (blind fasteners, tight gaps, n = {o['n_hard']}) = "
                      f"{100 * o['recall_hard_cases']:.1f}%   -> {_verdict(o['recall_hard_cases'] > TARGETS['recall'], o['n_hard'], MINIMUM['truth'], 'hard cases')}")
            else:
                print("   no rows are tagged blind_fastener or tight_gap, so the hard-case recall is not measured")
            print(f"   precision = {100 * o['precision']:.1f}%")
            for d in o["items"]:
                if d["missed"] or d["extra"]:
                    print(f"   {d['revision']}/{d['component']}: missed {d['missed'] or '-'}  extra {d['extra'] or '-'}")
    f = rep.get("figures") or {}
    for line in figure_lines(f):
        print("  ", line)
    if rep.get("baselines"):
        print("\n4) SIMPLER METHODS, on the same components")
        for b in rep["baselines"]:
            print(f"   {b['label']:<40} rank correlation {'-' if b['rho'] is None else b['rho']}   time error "
                  f"{'-' if b['time_error_pct'] is None else str(b['time_error_pct']) + '%'}   {b['note']}")
    print("\nNOTE: with this few items the numbers are indicative, not proof. Report n and the intervals.")


# ------------------------------------------------------------------ templates
PROTOCOL = Path(__file__).resolve().parent.parent / "validation" / "README.txt"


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
        w.writerow(["revision", "component", "trial", "tester", "minutes", "notes", "experience", "order", "errors", "damage", "video"])
        for rev, comp in keys:
            for t in range(1, trials + 1):
                w.writerow([rev, comp, t, *[""] * 8])

    with open(out / "obstruction_truth_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["revision", "component", "part", "tag"])
        w.writerow(["EXAMPLE", "BATTERY", "SOME_PART_NAME", "blind_fastener"])
        w.writerow(["EXAMPLE", "BATTERY", "ANOTHER_PART", ""])

    if (out / "README.txt").resolve() != PROTOCOL:
        (out / "README.txt").write_bytes(PROTOCOL.read_bytes())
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
            p.add_argument("--checklist", help="screws, other parts and tools counted by hand")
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
        rep = analyze(items, **{k: _rows(v) for k, v in (("experts", args.experts), ("trials", args.trials), ("truth", args.truth),
                                                         ("checklist", args.checklist)) if v})
        print_report(rep)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
            print(f"\nReport written to {args.out}")