"""
ServiceScope step 11 - learned correction of the repair-time estimate.

The rule engine estimates repair minutes from the number of steps, fasteners and so on.
This module learns, from your TIMED disassembly trials, how far that estimate is off and
corrects it with a gradient-boosted model. It only CORRECTS: the model predicts the error of
the rule estimate, and the correction is limited to +/-40 % of the rule estimate.

Guards (the model refuses to run when the data cannot support it):
  - at least 12 timed items are needed (items = revision x component with trials)
  - leave-one-out error must beat the rule-only error by 5 %, otherwise nothing is saved
  - optional hold-out: train on some revisions, test on another (the honest check)

Needs:  pip install scikit-learn

Train (hold-out: learn from revision A, test on B):
  python -m core.timemodel train --score A=assemblies/output/score_revA.json ^
      --score B=assemblies/output/score_revB.json --trials validation/timed_trials.csv ^
      --train-revs A --test-revs B --model models/time_model.pkl
Apply to one revision (then pass the json to core.scoring --time-corrections):
  python -m core.timemodel apply --score assemblies/output/score_revA.json ^
      --model models/time_model.pkl --out assemblies/output/time_corr_revA.json
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from core.edim import VERSION
from core.validate import MINIMUM, _k, _num, _rows, fitted_on, practised

FEATURES = ["n_steps", "n_fasteners", "reach_depth_mm", "n_tools", "n_obstructing",
            "n_adhesive", "rule_min"]
MIN_ITEMS = 12
MIN_GAIN = 0.05
MAX_CORRECTION = 0.40


def features_of(part):
    """One feature row from a score-report part."""
    m = part["metrics"]
    return [m.get("n_steps", 0), m.get("n_fasteners", 0), m.get("reach_depth_mm", 0),
            len(m.get("tools", [])), len(m.get("obstructing_parts", [])),
            sum(len(s.get("with", [])) for s in part.get("steps", [])),
            m.get("estimated_repair_min") or 0.0]


def build_table(score_paths, trial_rows):
    """Returns keys, X, observed, rule (arrays). Items without timed trials are dropped."""
    obs = {}
    for r in trial_rows:
        v = _num(r.get("minutes"))
        if v and v > 0:
            obs.setdefault(_k(r.get("revision", ""), r.get("component", "")), []).append(v)
    keys, X, y, rule = [], [], [], []
    for label, path in score_paths.items():
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
        for comp, part in rep["parts"].items():
            k = _k(label, comp)
            if k in obs and part["metrics"].get("estimated_repair_min"):
                keys.append(k)
                X.append(features_of(part))
                y.append(float(np.mean(obs[k])))
                rule.append(float(part["metrics"]["estimated_repair_min"]))
    return keys, np.array(X, float), np.array(y, float), np.array(rule, float)


def _fit(X, resid):
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.08,
                                     subsample=0.8, min_samples_leaf=2, random_state=0).fit(X, resid)


def correct(rule_min, predicted_residual, frac=MAX_CORRECTION):
    return rule_min + float(np.clip(predicted_residual, -frac * rule_min, frac * rule_min))


def mape(est, obs):
    return float(np.mean(np.abs(np.asarray(est) - np.asarray(obs)) / np.asarray(obs)))


def loo_error(X, y, rule):
    out = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        m = _fit(X[keep], y[keep] - rule[keep])
        out.append(correct(rule[i], float(m.predict(X[i:i + 1])[0])))
    return mape(out, y)


def train(keys, X, y, rule, train_revs=None, test_revs=None, min_items=MIN_ITEMS):
    """Returns (model or None, report dict)."""
    revs = np.array([k[0] for k in keys])
    test = np.isin(revs, [r.upper() for r in test_revs or []])
    tr = (np.isin(revs, [r.upper() for r in train_revs]) if train_revs else np.ones(len(keys), bool)) & ~test
    rep = {"items_total": len(keys), "items_train": int(tr.sum()),
           "rule_mape_train": mape(rule[tr], y[tr]) if tr.any() else None}
    if tr.sum() < min_items:
        rep["status"] = (f"NOT TRAINED: only {int(tr.sum())} timed items, {min_items} are needed. "
                         "The rule-based estimate stays in use.")
        return None, rep
    rep["rule_mape_loo_baseline"] = rep["rule_mape_train"]
    rep["model_mape_loo"] = loo_error(X[tr], y[tr], rule[tr])
    gain = 1 - rep["model_mape_loo"] / max(rep["rule_mape_train"], 1e-9)
    rep["loo_gain"] = gain
    if gain < MIN_GAIN:
        rep["status"] = (f"NOT SAVED: leave-one-out error improves only {100 * gain:.1f}% "
                         f"(need {100 * MIN_GAIN:.0f}%). The rule-based estimate stays in use.")
        return None, rep
    model = _fit(X[tr], y[tr] - rule[tr])
    rep["status"] = "TRAINED"
    if test_revs:
        te = test
        if te.any():
            corr = [correct(rule[i], float(model.predict(X[i:i + 1])[0])) for i in np.where(te)[0]]
            rep["holdout_items"] = int(te.sum())
            rep["holdout_rule_mape"] = mape(rule[te], y[te])
            rep["holdout_model_mape"] = mape(corr, y[te])
    return model, rep


def usable(bundle):
    """None when a saved correction passed its data checks, else the reason why it stays off."""
    rep = bundle.get("report") or {}
    if bundle.get("estimate") != VERSION:
        return "it was learned from an older time estimate, train it again"
    if rep.get("status") != "TRAINED" or rep.get("items_train", 0) < MIN_ITEMS or not rep.get("loo_gain", 0) >= MIN_GAIN:
        return "it did not pass its data checks"
    if "holdout_items" in rep and rep["holdout_model_mape"] >= rep["holdout_rule_mape"]:
        return "it was no better on parts it had not seen"
    return None


# ------------------------------------------------------------------ one factor for all times
def fit_factor(table):
    """One factor between measured and estimated times. table: [(name, estimated min, [measured min, ...])].
    Only with enough trials, and only when it helps on parts that were left out of the fit."""
    good = [(e, float(np.mean(m))) for _, e, m in table if e and len(m) >= MINIMUM["trials"]]
    out = {"factor": None, "estimate": VERSION, "items_train": len(good)}
    if len(good) < MINIMUM["timed"]:
        return {**out, "status": f"NOT FITTED: {len(good)} of at least {MINIMUM['timed']} parts timed {MINIMUM['trials']} times each"}
    est, obs = np.array(good).T
    ratio = obs / est
    left_out = [float(np.median(np.delete(ratio, i))) * est[i] for i in range(len(est))]
    before, after = mape(est, obs), mape(left_out, obs)
    out.update(error_before=before, error_after=after, loo_gain=1 - after / max(before, 1e-9))
    if out["loo_gain"] < MIN_GAIN:
        return {**out, "status": "NOT FITTED: one factor does not make the times better"}
    return {**out, "factor": round(float(np.median(ratio)), 3), "status": "FITTED"}


def usable_factor(f):
    if f.get("estimate") != VERSION:
        return "it was made for an older time estimate, calibrate again"
    if (f.get("status") != "FITTED" or f.get("items_train", 0) < MINIMUM["timed"] or not f.get("loo_gain", 0) >= MIN_GAIN
            or not isinstance(f.get("factor"), (int, float)) or not 0 < f["factor"] < 100):
        return "it did not pass its data checks"
    return None


def print_report(rep):
    pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
    print(f"\nTIME MODEL: {rep['status']}")
    print(f"  timed items: {rep['items_total']} (used for training: {rep['items_train']})")
    if rep.get("rule_mape_train") is not None:
        print(f"  rule estimate error on training items: {pc(rep['rule_mape_train'])}")
    if "model_mape_loo" in rep:
        print(f"  with the model, leave-one-out error:   {pc(rep['model_mape_loo'])}")
    if "holdout_items" in rep:
        print(f"  HOLD-OUT ({rep['holdout_items']} items never seen in training): "
              f"rule {pc(rep['holdout_rule_mape'])} -> model {pc(rep['holdout_model_mape'])}")
        print("  Report the hold-out numbers, not the training numbers.")


def apply_model(score_report, model_bundle):
    corrected = {}
    for comp, part in score_report["parts"].items():
        rule_min = part["metrics"].get("estimated_repair_min")
        if not rule_min:
            continue
        pred = float(model_bundle["model"].predict(np.array([features_of(part)], float))[0])
        corrected[comp] = round(correct(rule_min, pred, model_bundle["max_correction"]), 2)
    return corrected


# ------------------------------------------------------------------ CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Learn a correction for the repair-time estimate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--score", action="append", required=True, metavar="LABEL=PATH")
    t.add_argument("--trials", required=True)
    t.add_argument("--train-revs", nargs="*", default=None)
    t.add_argument("--test-revs", nargs="*", default=None)
    t.add_argument("--min-items", type=int, default=MIN_ITEMS)
    t.add_argument("--model", default="models/time_model.pkl")
    c = sub.add_parser("calibrate", help="one factor for all times, from timed trials")
    c.add_argument("--score", action="append", required=True, metavar="LABEL=PATH")
    c.add_argument("--trials", required=True)
    c.add_argument("--out", default="models/time_factor.json")
    a = sub.add_parser("apply")
    a.add_argument("--score", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "calibrate":
        times = {}
        for r in practised(_rows(args.trials)):
            v = _num(r.get("minutes"))
            if v and v > 0:
                times.setdefault(_k(r.get("revision", ""), r.get("component", "")), []).append(v)
        reports = {k: json.loads(Path(p).read_text(encoding="utf-8")) for k, p in (s.split("=", 1) for s in args.score)}
        fit = fit_factor([(n, part["metrics"].get("estimated_repair_min"), times.get(_k(label, n), []))
                          for label, rep in reports.items() for n, part in rep["parts"].items()])
        fit["fitted_on"] = fitted_on(reports.values())
        print(fit["status"])
        if fit["factor"]:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(fit, indent=1), encoding="utf-8")
            print(f"Factor {fit['factor']}, error {100 * fit['error_before']:.0f}% -> {100 * fit['error_after']:.0f}% on parts left out. "
                  f"Written to {args.out}; it is used from now on. Delete the file to switch it off.")
    elif args.cmd == "train":
        paths = dict(s.split("=", 1) for s in args.score)
        keys, X, y, rule = build_table(paths, practised(_rows(args.trials)))
        if len(keys) == 0:
            raise SystemExit("No timed trials match the score reports. Check revision/component names.")
        model, rep = train(keys, X, y, rule, args.train_revs, args.test_revs, args.min_items)
        rep["fitted_on"] = fitted_on([json.loads(Path(p).read_text(encoding="utf-8")) for k, p in paths.items()
                                      if k.upper() not in {r.upper() for r in args.test_revs or []}])
        print_report(rep)
        if model is not None:
            Path(args.model).parent.mkdir(parents=True, exist_ok=True)
            with open(args.model, "wb") as f:
                pickle.dump({"model": model, "estimate": VERSION, "features": FEATURES, "max_correction": MAX_CORRECTION,
                             "report": rep}, f)
            print(f"\nModel saved to {args.model}")
    else:
        with open(args.model, "rb") as f:
            bundle = pickle.load(f)
        rep = json.loads(Path(args.score).read_text(encoding="utf-8"))
        corr = apply_model(rep, bundle)
        Path(args.out).write_text(json.dumps({"corrected_min": corr, "model_report": bundle["report"]},
                                             indent=2, default=str), encoding="utf-8")
        print("Corrected minutes:", corr)
        print(f"Written to {args.out}. Use it with: core.scoring --time-corrections {args.out}")
