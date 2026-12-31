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
  5. Parts that lock each other in (a battery in its holder) come out together as one unit:
     the smallest group that can move in one direction without hitting anything that stays.

Method: parts are settled in order of how many steps they need (Knuth's version of Dijkstra's
shortest path), so every part gets a plan in one pass and large assemblies stay fast.
"""
import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

AXES = {"+X": (0, 1), "-X": (0, -1), "+Y": (1, 1), "-Y": (1, -1),
        "+Z": (2, 1), "-Z": (2, -1)}
# When two directions cost the same number of steps, prefer lifting straight up/down.
PREFERRED = ["+Z", "-Z", "+X", "-X", "+Y", "-Y"]
MAX_UNIT = 12      # a bigger group is a module, not a part: its members get no plan of their own


class Planner:
    def __init__(self, matrix, fixed, attached, locking, centers, carried=None, plugged=None):
        """carried: like matrix but with all six directions, for parts that are carried along
        inside a group (a screw may only leave along its axis, but can ride along anywhere).
        plugged: {part: [cables that touch it]}. A cable bends out of the way: it never blocks,
        but it has to be unplugged before the part it is connected to comes off."""
        self.matrix, self.fixed = matrix, set(fixed)
        self.opened = {}          # (members, base) -> planner for a module on the bench
        self.host, self.locking, self.centers = dict(attached), locking, centers
        self.carried = carried or matrix
        self.plugged = plugged or {}
        self.cables = {c for cs in self.plugged.values() for c in cs}
        self.with_ = {}
        for a, h in self.host.items():
            self.with_.setdefault(h, []).append(a)
        self.choice = {}          # part -> (direction, blockers, fasteners, members of its group)
        self._solve()

    def _blockers(self, table, name, d):
        """Blockers after mapping attached parts to their host. None = the way is shut for good."""
        # a cable bends aside, also one that belongs to a part; so does a label on a cable
        out = {self.host.get(q, q) for q in table[name][d] if q not in self.cables} - self.cables - {name}
        return None if any(q in self.fixed or q not in self.matrix for q in out) else out

    def _solve(self):
        names = sorted(self.matrix)
        bit = {n: 1 << i for i, n in enumerate(names)}
        locks = {n: {f for f in self.locking.get(n, []) if f in self.matrix and f != n} for n in names}
        stuck = {n for n in names if any(f not in self.matrix for f in self.locking.get(n, []))}
        reach, waiting, options, heap = {}, {}, [], []      # reach: everything removed so far, as bits

        def ready(o):
            n, d, blk = options[o][:3]
            need = bit[n]
            for q in blk | locks[n]:
                need |= reach[q]
            heapq.heappush(heap, (need.bit_count(), PREFERRED.index(d), n, o, need))

        for n in names:
            for d in self.matrix[n]:
                blk = self._blockers(self.matrix, n, d)
                if blk is None or n in stuck:
                    continue
                o, deps = len(options), blk | locks[n]
                options.append([n, d, blk, len(deps)])
                for q in deps:
                    waiting.setdefault(q, []).append(o)
                if not deps:
                    ready(o)

        def settle(n, need):
            reach[n] = need
            for o in waiting.pop(n, []):
                options[o][3] -= 1
                if options[o][3] == 0 and options[o][0] not in reach:
                    ready(o)

        while True:
            while heap:
                _, _, n, o, need = heapq.heappop(heap)
                if n not in reach:
                    self.choice[n] = (options[o][1], options[o][2], locks[n], (n,))
                    settle(n, need)
            groups = self._groups([n for n in names if n not in reach], locks, stuck)
            if not groups:
                return
            for d, members in groups:
                inside = set(members)
                blk = set().union(*(self._blockers(self.carried, m, d) for m in members)) - inside
                held = set().union(*(locks[m] for m in members)) - inside
                need = 0
                for q in blk | held:
                    need |= reach[q]
                for m in members:
                    need |= bit[m]
                for m in members:
                    self.choice[m] = (d, blk, held, members)
                    reach[m] = need
                for m in members:
                    settle(m, need)

    def _groups(self, left, locks, stuck):
        """The smallest sets of parts that can only move together, with their direction."""
        if not left:
            return []
        at, best = {n: i for i, n in enumerate(left)}, []
        shut = len(left)                                   # extra node: cannot move this way
        for d in PREFERRED:
            row, col = [], []
            for n in left:
                blk = self._blockers(self.carried, n, d) if d in self.carried[n] and n not in stuck else None
                to = [shut] if blk is None else [at[q] for q in blk | locks[n] if q in at]
                row += [at[n]] * len(to)
                col += to
            graph = csr_matrix((np.ones(len(row), np.int8), (row, col)), shape=(shut + 1, shut + 1))
            count, label = connected_components(graph, directed=True, connection="strong")
            open_end = np.ones(count, bool)                # groups that depend on nothing else
            r, c = label[np.array(row, int)], label[np.array(col, int)]
            open_end[r[r != c]] = False
            open_end[label[shut]] = False
            size = np.bincount(label, minlength=count)
            if open_end.any():
                least = size[open_end].min()
                best.append((int(least), d, label, np.flatnonzero(open_end & (size == least))))
        if not best:
            return []
        least, d, label, which = min(best, key=lambda x: x[0])
        return [(d, tuple(left[i] for i in np.flatnonzero(label[:-1] == g))) for g in which]

    def _bench(self, members, base):
        """Planner for a module that has been lifted out: only its own parts are in the way."""
        key = (members, base)
        if key not in self.opened:
            m = set(members)
            host = {a: h for a, h in self.host.items() if h in m}
            inside = m | set(host)
            cut = lambda table: {n: {d: [q for q in qs if q in inside] for d, qs in table[n].items()}
                                 for n in members if n != base}
            held = {n: [f for f in self.locking.get(n, []) if f in m] for n in members}
            self.opened[key] = Planner(cut(self.matrix), {base} | {a for a, h in host.items() if h == base},
                                       {a: h for a, h in host.items() if h != base}, held, self.centers,
                                       cut(self.carried), {n: c for n, c in self.plugged.items() if n in m})
        return self.opened[key]

    def _open_module(self, target, members):
        """Steps that free target inside a module, and the part of the module that is held meanwhile."""
        rest = [m for m in members if m != target]
        for base in sorted(rest, key=lambda m: (-len(self.locking.get(m, [])), m))[:3]:
            plan = self._bench(members, base).plan(target)
            if plan["ok"]:
                return base, plan["steps"]
        return None, None

    def plan(self, target):
        fail = lambda why: {"target": target, "ok": False, "steps": [], "error": why}
        if target in self.fixed:
            return fail(f"{target} is the fixed base and cannot be removed")
        if target not in self.matrix:
            return fail(f"{target} has no removal data")
        if target not in self.choice:
            return fail(f"{target}: every direction is blocked by the fixed base")
        inner, base = None, None
        if len(self.choice[target][3]) > MAX_UNIT:         # lift the module out, then open it on the bench
            base, inner = self._open_module(target, self.choice[target][3])
        if len(self.choice[target][3]) > MAX_UNIT and not inner:
            mates = [m for m in self.choice[target][3] if m != target]
            return {**fail(f"{target} and {len(mates)} other parts hold each other in place ({', '.join(mates[:3])} ...). "
                           "If one of them is a cable, mark it as a cable in the part list"), "group": sorted(mates)}
        steps, done, todo, loose = [], set(), [(target, False)], {target}
        while todo:                                        # depth first: fasteners, then covering parts
            n, opened = todo.pop()
            if n in done:
                continue
            d, blk, held, members = self.choice[n]
            if not opened:
                ax, sg = AXES[d]
                # keep the order in which the fasteners are listed for each part
                screws = [f for m in members for f in self.locking.get(m, []) if f in held]
                cover = sorted(blk, key=lambda q: (-sg * self.centers[q][ax], q))
                todo.append((n, True))
                todo += [(q, False) for q in reversed(list(dict.fromkeys(screws + cover))) if q not in done]
                continue
            lead = target if target in members else max(members, key=lambda m: (len(self.locking.get(m, [])), m))
            if inner and target in members:
                steps.append({"part": base, "direction": d, "was_blocked_by": sorted(blk), "n": len(steps) + 1,
                              "with": [], "module": sorted(members)})
                # cables that lead out of the module are unplugged before it is lifted
                out = list(dict.fromkeys(c for m in members for c in self.plugged.get(m, [])
                                         if c not in loose and c not in members))
                if out:
                    steps[-1]["unplug"] = out
                    loose |= set(out)
                for s in inner:
                    s = {**s, "n": len(steps) + 1}
                    left = [c for c in s.pop("unplug", []) if c not in loose]
                    steps.append({**s, "unplug": left} if left else s)
                done |= set(members)
                continue
            rest = sorted(set(members) - {lead})
            step = {"part": lead, "direction": d, "was_blocked_by": sorted(blk), "n": len(steps) + 1,
                    "with": [a for m in members for a in self.with_.get(m, [])] + rest}
            if rest:
                step["unit"] = rest                        # lifted out together, then separated by hand
            unplug = [c for m in members for c in self.plugged.get(m, []) if c not in loose]
            if unplug:
                step["unplug"] = list(dict.fromkeys(unplug))
                loose |= set(unplug)
            steps.append(step)
            done |= set(members)
        return {"target": target, "ok": True, "steps": steps, "error": None}
