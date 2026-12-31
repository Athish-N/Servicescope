"""
Limited access as a time term of its own. The published task times (core/edim.py) take it that every fastener can be
reached freely. This module measures how far that is wrong from the CAD file, per component:

  tool   fasteners with little or no room beside the screwdriver
  hand   places without room for the hand or the fingers
  depth  how deep the fasteners sit below the opening, added up, in cm
  sight  fasteners that cannot be seen from outside

Nobody has published seconds for these, so the term is 0 until it is fitted on stopwatch trials:
  python -m core.access --score fan/A=runs/fan/x_score.json --score kettle/A=... --trials trials.csv
The name before the slash is the product, the one after it the revision in the trials file. The fit is kept only when it
predicts products it has not seen better than the task times alone, and better than the task times with one factor.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from core.edim import VERSION
from core.validate import MINIMUM

FEATURES = {"tool": "fasteners with little room for the tool", "hand": "places with little room for the hand",
            "depth": "cm of depth below the opening, all fasteners added up", "sight": "fasteners out of sight"}
MIN_PRODUCTS = 3            # team choice: two to learn from and one to test on
MIN_PARTS = 12              # as in core/timemodel.py
MIN_GAIN = 0.05
FILE = Path(__file__).resolve().parents[1] / "models" / "access_term.json"


def measure(name, steps, info, room, clearance, opening):
    """{feature: amount} for one component, or None without a clearance check."""
    if not clearance or "fasteners" not in clearance:
        return None
    out = dict.fromkeys(FEATURES, 0)
    for s in steps:
        if info[s["part"]]["category"] != "fastener":
            continue
        r = room.get(s["part"], {})
        out["tool"] += r.get("shaft_status", "ok") != "ok"
        out["hand"] += r.get("hand_status") == "blocked"
        k, up = "XYZ".index(s["direction"][1]), s["direction"][0] == "+"
        gap = opening[1][k] - info[s["part"]]["bounds"][1][k] if up else info[s["part"]]["bounds"][0][k] - opening[0][k]
        out["depth"] += max(0.0, gap) / 10
    out["hand"] += len(clearance.get("reach", {}).get(name, []))
    out["sight"] = len(clearance.get("out_of_sight", {}).get(name, []))
    out["depth"] = round(out["depth"], 2)
    return out


def term(measured, fit):
    """What the report shows: the measurements and the seconds they add."""
    if measured is None:
        return {"measured": None, "s": 0.0, "note": "not measured"}
    if not fit:
        return {"measured": measured, "s": 0.0, "note": "measured, but not used: no stopwatch trials have shown yet how many seconds it costs"}
    return {"measured": measured, "s": round(sum(fit["seconds"][k] * v for k, v in measured.items()), 2),
            "note": f"fitted on {fit['items_train']} timed parts of {fit['products']} products"}


# ------------------------------------------------------------------ the fit
def _solve(A, y):
    """Factors of 0 or more with the smallest relative error."""
    from scipy.optimize import nnls
    return nnls(A / y[:, None], np.ones(len(y)))[0]


def _error(est, obs):
    return float(np.mean(np.abs(est - obs) / obs))


def fit(rows):
    """rows: [{product, part, edim_s, x: amounts in the order of FEATURES, trials_s: [seconds]}]."""
    rows = [r for r in rows if r["edim_s"] and len(r["trials_s"]) >= MINIMUM["trials"]]
    names = np.array([r["product"] for r in rows])
    out = {"estimate": VERSION, "items_train": len(rows), "products": len(set(names)), "seconds": None, "scale": None}
    if out["products"] < MIN_PRODUCTS or len(rows) < MIN_PARTS:
        return {**out, "status": f"NOT FITTED: {len(rows)} parts of {out['products']} products timed {MINIMUM['trials']} times each. "
                                 f"At least {MIN_PARTS} parts of {MIN_PRODUCTS} products are needed"}
    est = np.array([r["edim_s"] for r in rows], float)
    obs = np.array([np.mean(r["trials_s"]) for r in rows], float)
    full = np.column_stack([est, np.array([r["x"] for r in rows], float)])
    scaled, access = np.empty(len(rows)), np.empty(len(rows))
    for p in set(names):                               # every product is predicted by a fit on the others
        t, rest = names == p, names != p
        scaled[t] = full[t, :1] @ _solve(full[rest, :1], obs[rest])
        access[t] = full[t] @ _solve(full[rest], obs[rest])
    out.update(error_plain=_error(est, obs), error_scaled=_error(scaled, obs), error_access=_error(access, obs))
    out["error_best_without"] = min(out["error_plain"], out["error_scaled"])
    out["gain"] = 1 - out["error_access"] / max(out["error_best_without"], 1e-9)
    if out["gain"] < MIN_GAIN:
        return {**out, "status": "NOT FITTED: the access term does not predict unseen products better"}
    b = _solve(full, obs)
    if not b[0] > 0 or not b[1:].any():
        return {**out, "status": "NOT FITTED: the trials do not support an access term"}
    return {**out, "status": "FITTED", "scale": round(float(b[0]), 4), "seconds": {k: round(float(v), 4) for k, v in zip(FEATURES, b[1:])}}


def usable(f):
    """None when a saved fit passed its checks, else the reason why it stays off."""
    if f.get("estimate") != VERSION:
        return "it was made for an older time estimate, fit it again"
    good = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
    s = f.get("seconds") or {}
    if (f.get("status") != "FITTED" or set(s) != set(FEATURES) or not all(map(good, s.values())) or not good(f.get("scale")) or not f["scale"]
            or f.get("products", 0) < MIN_PRODUCTS or f.get("items_train", 0) < MIN_PARTS or not f.get("gain", 0) >= MIN_GAIN
            or not good(f.get("error_access"))):
        return "it did not pass its data checks"
    return None


def main():
    from core.validate import _k, _num, _rows, fitted_on, practised
    ap = argparse.ArgumentParser(description="Fit the seconds that limited access costs")
    ap.add_argument("--score", action="append", required=True, metavar="PRODUCT/REVISION=PATH")
    ap.add_argument("--trials", required=True)
    ap.add_argument("--out", default=str(FILE))
    a = ap.parse_args()
    times, rows = {}, []
    for r in practised(_rows(a.trials)):
        v = _num(r.get("minutes"))
        if v and v > 0:
            times.setdefault(_k(r.get("revision", ""), r.get("component", "")), []).append(60 * v)
    seen, reports = set(), []
    for given in a.score:
        label, _, path = given.partition("=")
        product, slash, rev = label.partition("/")
        if not slash or not product or not rev or not path:
            raise SystemExit(f"{given}: write PRODUCT/REVISION=PATH, for example appliance/A=runs/x/a_score.json")
        if rev.upper() in seen:
            raise SystemExit(f"revision {rev} is given twice. Every file needs its own revision name in the trials file")
        seen.add(rev.upper())
        reports.append(json.loads(Path(path).read_text(encoding="utf-8")))
        for n, p in reports[-1]["parts"].items():
            t = p.get("time")
            if t and (t.get("access") or {}).get("measured"):
                rows.append({"product": product.upper(), "part": n, "edim_s": t["removal_s"],
                             "x": [t["access"]["measured"][k] for k in FEATURES], "trials_s": times.get(_k(rev, n), [])})
    f = {**fit(rows), "fitted_on": fitted_on(reports)}
    print(f["status"])
    if "gain" in f:
        print(f"Error on products left out: task times alone {100 * f['error_plain']:.0f}%, with one factor {100 * f['error_scaled']:.0f}%, "
              f"with the access term {100 * f['error_access']:.0f}%")
    if usable(f) is None:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(f, indent=1), encoding="utf-8")
        print(f"Written to {a.out}; it is used from now on. Delete the file to switch it off.")


if __name__ == "__main__":
    main()
