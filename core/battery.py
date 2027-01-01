"""
Can an end user take the battery out and put one back, with tools anyone can buy, without heat or solvent, without damage?
Answers yes, no or unknown from the removal plan. It is shown beside the score and never changes it.

Based on Article 11 of Regulation (EU) 2023/1542 (batteries), the exemptions of Delegated Regulation (EU) 2026/1770 and the
guidance C/2025/214 of the Commission, which is not binding. Read on 1 January 2027 on EUR-Lex. It is a design pre-check:
what the CAD file does not show is "unknown", never "yes".
"""
from core.edim import glue_joints
from core.loader import names_battery
from core.standards import BASIC

LABEL = "Design pre-check, not a compliance test"
SOURCE = ("Regulation (EU) 2023/1542, Article 11, applies from 18 February 2027; exemptions: Delegated Regulation (EU) 2026/1770; "
          "guidance: Commission Notice C/2025/214")
LIMIT_KG = 5.0                          # Article 3(9): a portable battery weighs 5 kg or less
# 2026/1770 replaces Article 11(2): here it is enough that an independent professional can remove the battery
EXEMPTIONS = [
    "appliances made for wet use that are washable or rinseable, also wearable ones",
    "professional medical imaging, radiotherapy and in vitro diagnostic devices",
    "wearables that are too small for it or rely on a compact sealed housing",
    "electric toys with rechargeable batteries, until 31 July 2030",
    "wireless food thermometer probes",
    "equipment for explosive atmospheres (Directive 2014/34/EU)",
    "medicine delivery systems worn on the body",
    "telematics units on the roof of agricultural or construction machines",
    "products that need continuous power and a permanent connection for safety, or to keep collected data intact (Article 11(3), no removal needed)"]
NOT_CHECKED = ["whether one of the exemptions applies", "instructions and safety information for the user, permanently online",
               "spare batteries for at least 5 years", "software that blocks another battery", "whether another compatible battery exists"]


def is_battery(name, part):
    return part["category"] == "component" and (part["bom"].get("material") == "Li-ion" or names_battery(name))


def _few(names, n=3):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def _questions(name, plan, info, adj, unreliable):
    from core.scoring import _is_glue, unconfirmed
    ask = lambda q, answer, why: {"question": q, "answer": answer, "why": why}
    if not plan["ok"]:
        return [ask("Can come out", "unknown", f"no way out was found in the CAD file: {plan.get('error') or 'no removal sequence'}")]
    steps = plan["steps"]
    guessed = unconfirmed(info, steps, name)
    if guessed:
        return [ask("Can come out", "unknown", f"{_few(guessed)} was named by AI and nobody has confirmed it")]
    out = [ask("Can come out", "unknown", f"the file is probably not complete: {unreliable[0]}") if unreliable else
           ask("Can come out", "yes", f"{len(steps)} step{'s' * (len(steps) != 1)}")]
    bom = lambda n: info[n]["bom"]
    held = [s["part"] for s in steps if info[s["part"]]["category"] == "fastener" and bom(s["part"]).get("fastener_type") != "plug"]
    rivets = [n for n in held if bom(n).get("fastener_type") == "rivet"]
    screws = [n for n in held if n not in rivets and bom(n).get("fastener_type") not in ("clip", "snap")]
    odd = [n for n in screws if bom(n).get("drive") not in BASIC and bom(n).get("fastener_type") != "nut"]
    guess = [n for n in screws if n not in odd and "ASSUMED" in (bom(n).get("reason") or "")]
    glued = [n for _, n in glue_joints(steps, info, adj)]
    real = [n for n in glued if _is_glue(n, info[n])]
    snaps = [s["part"] for s in steps if s.get("snap")]

    if odd:
        out.append(ask("With tools anyone can buy", "unknown", f"the drive of {_few(odd)} is special or not stated"))
    elif guess:
        out.append(ask("With tools anyone can buy", "unknown", f"the CAD file does not state the drive of {_few(guess)}"))
    else:
        tools = sorted({bom(n).get("drive") or "spanner" for n in screws})
        out.append(ask("With tools anyone can buy", "yes", f"only ordinary drives: {', '.join(tools)}" if tools else "no tool needed"))

    plugged = any(name in s.get("plug", []) for s in steps) or bool(steps[-1].get("unplug"))
    if real:
        out.append(ask("Without heat or solvent", "unknown", f"{_few(real)} is glue: whether it comes off without heat or solvent is not in the CAD file"))
    elif not plugged:
        out.append(ask("Without heat or solvent", "unknown", "the CAD file does not show how the battery is connected; a soldered battery would need heat"))
    else:
        out.append(ask("Without heat or solvent", "yes", "it is plugged in, and no glue has to come off" if not glued else
                       f"it is plugged in; {_few(glued)} is a pad, label or tape"))

    unsure = [f"{_few(snaps)} is taken to be a snap fit"] * bool(snaps) + [f"nobody has said whether {_few(glued)} survives it"] * bool(glued)
    held_in = next((s["held_in"] for s in steps if s.get("held_in")), None)
    if held_in:
        unsure.append(f"it is gripped by {held_in}, the force is not known")
    if rivets:
        out.append(ask("Without damage", "no", f"{_few(rivets)} must be drilled out"))
    elif unsure:
        out.append(ask("Without damage", "unknown", "; ".join(unsure)))
    else:
        out.append(ask("Without damage", "yes", "nothing in the plan has to be broken"))
    if rivets:
        out.append(ask("Can be put back", "no", "a drilled rivet cannot be used again"))
    elif real:
        out.append(ask("Can be put back", "unknown", "new glue would be needed"))
    else:
        out.append(ask("Can be put back", "yes" if out[0]["answer"] == "yes" else "unknown", "every fastener can be used again" if out[0]["answer"] == "yes"
                       else "not every part is known"))
    return out


def check(info, plans, adj, masses, unreliable):
    """[{battery, answer, why, questions}]. info: edim.part_info, masses: {name: (lightest, heaviest) in kg}, unreliable: see scoring.doubt."""
    out = []
    for name, plan in plans.items():
        if not is_battery(name, info[name]):
            continue
        low, high = masses.get(name) or (0.0, None)
        if low > LIMIT_KG:
            out.append({"battery": name, "answer": "does not apply", "questions": [],
                        "why": f"heavier than {LIMIT_KG:g} kg, so not a portable battery"})
            continue
        qs = _questions(name, plan, info, adj, [x for x in unreliable if "missing" in x])
        answers = {q["answer"] for q in qs}
        answer = next(a for a in ("no", "unknown", "yes") if a in answers)
        why = "; ".join(q["why"] for q in qs if q["answer"] == answer) if answer != "yes" else "every question is answered with yes, as far as the CAD file shows"
        if high is not None and high > LIMIT_KG and answer == "yes":
            answer, why = "unknown", f"its weight is not in the CAD file; above {LIMIT_KG:g} kg it is not a portable battery"
        out.append({"battery": name, "answer": answer, "why": why, "questions": qs})
    return out


def report(batteries):
    return {"label": LABEL, "source": SOURCE, "batteries": batteries, "exemptions": EXEMPTIONS, "not_checked": NOT_CHECKED} if batteries else None


def lines(x):
    """The check as text, one line each."""
    out = []
    for b in x["batteries"]:
        out.append(f"{b['battery']}: {b['answer'].upper()}. {b['why'][:1].upper()}{b['why'][1:]}")
        out += [f"  {q['question']}: {q['answer']}, {q['why']}" for q in b["questions"]]
    return [*out, "Not checked: " + "; ".join(x["not_checked"]), "Exempt, a professional may do it instead: " + "; ".join(x["exemptions"]), x["source"]]
