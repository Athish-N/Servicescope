"""
ServiceScope step 4b - disassembly planner (pure Python, no CAD libraries).

Input  : blocking matrix  {part: {direction: [parts that block it]}}
         fixed parts      (the housing/base, never removed)
         attached parts   {small part: host}  (labels, pads: leave together with the host)
         locking          {part: [fasteners that hold it]}
Output : an ordered list of removal steps that frees a target part.

Rules
  1. A part can leave only after every fastener holding it is removed.
  2. A part leaves along a direction where all its blockers are already removed.
  3. A direction blocked by the fixed base is impossible.
  4. Among possible directions, the one giving the fewest total steps is chosen.
  5. Parts that lock each other in (a battery in its holder) come out together as one unit.
"""

AXES = {"+X": (0, 1), "-X": (0, -1), "+Y": (1, 1), "-Y": (1, -1),
        "+Z": (2, 1), "-Z": (2, -1)}

# When two directions cost the same number of steps, prefer lifting straight up/down.
PREFERRED = ["+Z", "-Z", "+X", "-X", "+Y", "-Y"]


def _clone(state):
    return {"gone": set(state["gone"]), "steps": list(state["steps"]), "error": None,
            "cycle": state["cycle"]}


class Planner:
    def __init__(self, matrix, fixed, attached, locking, centers):
        self.matrix = matrix
        self.fixed = set(fixed)
        self.host = dict(attached)
        self.locking = locking
        self.centers = centers
        self.units = {}
        self.with_ = {}
        for a, h in self.host.items():
            self.with_.setdefault(h, []).append(a)

    def effective_blockers(self, name, direction):
        """Blockers after mapping attached parts to their host."""
        out = set()
        for q in self.matrix[name][direction]:
            t = self.host.get(q, q)
            if t != name:
                out.add(t)
        return out

    def _remove(self, name, state, stack):
        if name in state["gone"]:
            return True
        if name in self.fixed:
            state["error"] = f"{name} is the fixed base and cannot be removed"
            return False
        if name in stack:
            state["cycle"] = set(stack[stack.index(name):])
            state["error"] = "circular dependency: " + " -> ".join(stack + (name,))
            return False
        if name not in self.matrix:
            state["error"] = f"{name} has no removal data"
            return False
        stack = stack + (name,)

        # 1. fasteners holding this part come off first
        for f in self.locking.get(name, []):
            if f not in state["gone"] and not self._remove(f, state, stack):
                return False

        # 2. try every possible direction, keep the cheapest
        best, errors = None, []
        for d in sorted(self.matrix[name], key=PREFERRED.index):
            blockers = self.effective_blockers(name, d)
            if blockers & self.fixed:
                continue
            trial = _clone(state)
            ax, sg = AXES[d]
            todo = sorted(blockers - trial["gone"], key=lambda n: -sg * self.centers[n][ax])
            ok = True
            for b in todo:
                if b not in trial["gone"] and not self._remove(b, trial, stack):
                    errors.append((trial["error"], trial["cycle"]))
                    ok = False
                    break
            if ok and (best is None or len(trial["steps"]) < best[0]):
                best = (len(trial["steps"]), d, trial, blockers)

        if best is None:
            loops = [e for e in errors if e[1]]
            state["error"], state["cycle"] = (loops or errors or [
                (f"{name}: every direction is blocked by the fixed base", None)])[0]
            return False

        _, d, trial, blockers = best
        state["gone"], state["steps"] = trial["gone"], trial["steps"]
        state["gone"].add(name)
        state["gone"].update(self.with_.get(name, []))
        state["steps"].append({
            "part": name,
            "direction": d,
            "with": list(self.with_.get(name, [])),
            "was_blocked_by": sorted(blockers),
        })
        return True

    def _merged(self, members, lead):
        """A planner in which `members` move as one unit called `lead`."""
        dirs = set.intersection(*(set(self.matrix[m]) for m in members))
        unit = {d: sorted(set().union(*(self.effective_blockers(m, d) for m in members)) - members)
                for d in dirs}
        matrix = {n: v for n, v in self.matrix.items() if n not in members}
        matrix[lead] = unit
        locking = dict(self.locking)
        locking[lead] = sorted(set().union(*(self.locking.get(m, []) for m in members)) - members)
        host = {a: (lead if h in members else h) for a, h in self.host.items()}
        host.update({m: lead for m in members if m != lead})
        p = Planner(matrix, self.fixed, host, locking, self.centers)
        p.units = {n: set(m) for n, m in self.units.items() if n not in members}
        p.units[lead] = set().union(*(self.units.get(m, {m}) for m in members))
        return p

    def plan(self, target):
        planner = self
        for _ in range(8):                     # each round merges one more locked group
            state = {"gone": set(), "steps": [], "error": None, "cycle": None}
            ok = planner._remove(target, state, ())
            if ok or not state["cycle"] or len(state["cycle"]) < 2:
                break
            group = set(state["cycle"])
            lead = target if target in group else max(
                group, key=lambda n: (len(planner.locking.get(n, [])), n))
            planner = planner._merged(group, lead)
        steps = []
        for i, s in enumerate(state["steps"], 1):
            s = dict(s, n=i)
            unit = planner.units.get(s["part"], set()) - {s["part"]}
            if unit:
                s["unit"] = sorted(unit)       # lifted out together, then separated by hand
            steps.append(s)
        return {"target": target, "ok": ok, "steps": steps if ok else [],
                "error": None if ok else state["error"]}
