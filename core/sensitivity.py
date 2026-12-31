"""
How much the result depends on the team's own numbers. Every weight is changed by half up and down (the others
fill up to 1 again), all times by half up and down, and the repair frequency is switched off. The same report
always gives the same cases.
"""
CHANGE = 0.5
CASES = ("Each of the 8 weights 50% lower and higher, all times 50% lower and higher, all parts repaired equally often")


def cases(rep, rules):
    """[{label, product, parts}], the unchanged result first."""
    W = rules["criteria_weights"]
    target = rules["repair_time"]["target_max_min"] * 60
    cap = rules["safety"]["gate"]["cap"]
    top = (rep["product"].get("capped") or {}).get("cap", 100.0)
    ok = {n: p for n, p in rep["parts"].items() if p["final_score"] is not None and p["criteria"]}

    def run(label, weights=W, time=1.0, equal=False):
        total = sum(weights.values())
        parts = {}
        for n, p in ok.items():
            points = {c: k["score"] for c, k in p["criteria"].items()}
            if time != 1:
                points["repair_time"] = max(0.0, min(100.0, 100 * (1 - time * p["metrics"]["scored_s"] / target)))
            x = sum(weights[c] / total * points[c] for c in weights)
            parts[n] = round(min(x, cap) if p["gate_triggered"] else x, 1)
        share = {n: 1 if equal else p["repair"]["weight"] for n, p in ok.items()}
        whole = sum(share.values())
        return {"label": label, "parts": parts,
                "product": min(float(top), round(sum(share[n] * parts[n] for n in ok) / whole, 1)) if whole else None}
    out = [run("as rated")]
    for c in W:
        for sign, word in ((-1, "lower"), (1, "higher")):
            out.append(run(f"weight of {c.replace('_', ' ')} 50% {word}", {**W, c: W[c] * (1 + sign * CHANGE)}))
    for sign, word in ((-1, "shorter"), (1, "longer")):
        out.append(run(f"all times 50% {word}", time=1 + sign * CHANGE))
    out.append(run("all parts repaired equally often", equal=True))
    return out


def report(rep, rules):
    """Range of the scores over all cases, and in how many of them two components change places."""
    base, *rest = cases(rep, rules)
    names = list(base["parts"])
    if not names:
        return None
    pairs = [(a, b) for a in names for b in names if base["parts"][a] < base["parts"][b]]
    flips = [c for c in rest if any(c["parts"][a] > c["parts"][b] for a, b in pairs)]
    known = rep["product"]["final_score"] is not None and base["product"] is not None
    far = max(rest, key=lambda c: abs((c["product"] or 0) - (base["product"] or 0)))
    seen = [base, *rest]
    return {"low": min(c["product"] for c in seen) if known else None, "high": max(c["product"] for c in seen) if known else None,
            "cases": len(rest), "order_changed": len(flips), "largest": far["label"] if known else None, "what": CASES,
            "parts": {n: [min(c["parts"][n] for c in seen), max(c["parts"][n] for c in seen)] for n in names}}


def winner(a, b, rules):
    """In how many cases the second version scores higher, or None when one has no product score."""
    if a["product"]["final_score"] is None or b["product"]["final_score"] is None:
        return None
    pairs = list(zip(cases(a, rules)[1:], cases(b, rules)[1:]))
    return {"cases": len(pairs), "b_better": sum(y["product"] > x["product"] for x, y in pairs),
            "a_better": sum(y["product"] < x["product"] for x, y in pairs)}
