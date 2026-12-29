"""
Recognise a part from its shape and surroundings, without using its name.

Every rule needs measurable evidence and states it as the reason:
  standard sizes   screws, nuts, washers, bearings, battery cells, fans, stepper motors, profiles
  surfaces         round surfaces on one axis (shank + head, body + shaft), hex sides, sockets
  surroundings     what it touches, how many copies there are, where it sits in the product
Confidence: high   the shape and size are specific to this kind of part
            medium several facts agree
            low    a suggestion only: the user is asked to confirm it
Parts without enough evidence stay "unknown". A plain box can be a battery or a switch: no rule
pretends to know which.
"""
import numpy as np

METRIC = (1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
HEX_FLATS = {2.0: 4.0, 2.5: 5.0, 3.0: 5.5, 4.0: 7.0, 5.0: 8.0, 6.0: 10.0, 8.0: 13.0, 10.0: 17.0, 12.0: 19.0}
# inner diameter, outer diameter, width
BEARINGS = {(3, 10, 4): "623", (4, 13, 5): "624", (5, 16, 5): "625", (6, 19, 6): "626", (7, 19, 6): "607",
            (7, 22, 7): "627", (8, 22, 7): "608", (9, 24, 7): "609", (8, 16, 5): "688", (5, 13, 4): "695",
            (5, 14, 5): "605", (6, 15, 5): "696", (6, 13, 5): "686", (5, 11, 5): "685", (4, 11, 4): "694",
            (4, 9, 4): "684", (3, 8, 4): "693", (3, 6, 2.5): "MR63", (4, 7, 2.5): "MR74", (5, 8, 2.5): "MR85",
            (5, 10, 4): "MR105", (6, 10, 3): "MR106", (6, 12, 4): "MR126", (8, 12, 3.5): "MR128",
            (8, 14, 4): "MR148", (10, 26, 8): "6000", (12, 28, 8): "6001", (15, 32, 9): "6002",
            (17, 35, 10): "6003", (20, 42, 12): "6004", (10, 30, 9): "6200", (12, 32, 10): "6201",
            (10, 19, 5): "6800", (12, 21, 5): "6801", (15, 24, 5): "6802", (20, 32, 7): "6804",
            (25, 37, 7): "6805", (10, 22, 6): "6900", (12, 24, 6): "6901", (15, 28, 7): "6902",
            (8, 16, 4): "688", (4, 9, 2.5): "684", (6, 13, 3.5): "686",
            (4, 8, 2): "MR84", (4, 8, 3): "MR84ZZ", (3, 7, 2): "683", (3, 7, 3): "683ZZ",
            (2, 5, 2.5): "682ZZ", (2, 6, 2.5): "692ZZ", (5, 9, 3): "MR95", (5, 8, 2): "MR85", (25, 32, 4): "61705",
            (20, 27, 4): "61704", (20, 25, 4): "ET2520", (30, 37, 4): "61706", (30, 42, 7): "6806", (17, 26, 5): "6803",
            (17, 30, 7): "6903", (20, 37, 9): "6904", (25, 42, 9): "6905", (15, 35, 11): "6202", (17, 40, 12): "6203",
            (20, 47, 14): "6204", (25, 47, 12): "6005", (25, 52, 15): "6205", (8, 15, 24): "LM8UU", (10, 19, 29): "LM10UU", (12, 21, 30): "LM12UU", (6, 12, 19): "LM6UU"}
CELLS = {(18.4, 65.2): "18650", (21.2, 70.2): "21700", (26.2, 65.4): "26650", (14.3, 50.0): "14500",
         (16.2, 34.2): "16340"}
FAN_SIDES = (20, 25, 30, 35, 40, 50, 60, 70, 80, 92, 120, 140)
FAN_DEPTHS = (6, 7, 8, 10, 11, 12, 15, 20, 25, 28, 32, 38)
STEPPERS = {20: "NEMA 8", 28: "NEMA 11", 35.2: "NEMA 14", 39.3: "NEMA 16", 42.2: "NEMA 17", 56.4: "NEMA 23",
            60: "NEMA 24", 86: "NEMA 34"}
PROFILES = ((15, 15), (20, 20), (20, 40), (20, 60), (30, 30), (30, 60), (40, 40), (40, 80), (45, 45))
RAILS = {(7, 5): "MGN7", (9, 6.5): "MGN9", (12, 8): "MGN12", (15, 10): "MGN15"}
MANY_CHIPS = 20             # a plate with this many chip-sized parts is a circuit board
BOARD_MM = (0.6, 0.8, 1.0, 1.2, 1.6, 2.0)

_EMPTY = {"cyl": np.empty((0, 10)), "plane": np.empty((0, 4)), "n_faces": 0}


def _is(x, values, tol):
    return next((v for v in values if abs(x - v) <= tol), None)


class Shape:
    """Facts about one shape, measured in the frame it was drawn in."""
    def __init__(self, verts, volume, surf=None):
        v = np.asarray(verts, float)
        self.surf = surf or _EMPTY
        size = v.max(axis=0) - v.min(axis=0)
        self.dims = np.sort(size)[::-1]                # longest first
        self.fill = float(volume) / max(float(np.prod(np.maximum(size, 1e-6))), 1e-9)
        self.volume, self.n_faces = float(volume), self.surf["n_faces"]
        self.stack, self.length = [], 0.0              # round surfaces on the main axis: (radius, length, hole)
        self.axis = None
        self.nearly = []                               # like bosses, but with a flat (D shaped shafts)
        c = self.surf["cyl"]
        if len(c) > 1200:                              # the biggest ones say enough
            c = c[np.argsort(-c[:, 7])[:1200]]
        if len(c):
            same = (np.abs(c[:, 1:4] @ c[:, 1:4].T) > 0.9998)
            d = c[:, None, 4:7] - c[None, :, 4:7]
            off = np.linalg.norm(d - np.einsum("ijk,ik->ij", d, c[:, 1:4])[..., None] * c[:, None, 1:4], axis=2)
            line = same & (off < 0.05)
            best = int(np.argmax(line @ c[:, 7]))
            self.axis = c[best, 1:4]
            rows = c[line[best]]
            for r in np.unique(rows[:, 0].round(2)):
                for hole in (0.0, 1.0):
                    x = rows[(np.abs(rows[:, 0] - r) < 0.011) & (rows[:, 9] == hole)]
                    # at least three quarters of the way round, or it is only a rounded corner
                    if not len(x) or r <= 0 or x[:, 8].max() <= 0:
                        continue
                    round_share = x[:, 7].sum() / (2 * np.pi * r * x[:, 8].max())
                    if round_share >= 0.75:
                        self.stack.append((float(r), float(x[:, 8].max()), bool(hole)))
                    elif round_share >= 0.55 and not hole:
                        self.nearly.append((float(r), float(x[:, 8].max())))
            h = v @ self.axis
            self.length = float(h.max() - h.min())
        self.bosses = sorted((r, l) for r, l, hole in self.stack if not hole)
        self.holes = sorted((r, l) for r, l, hole in self.stack if hole)
        self.hex = self._hex()
        self.side_holes, self.hole_d = self._screw_holes(c)
        self.teeth = self._teeth(c)
        self.screw = self._threaded(v)

    @staticmethod
    def _screw_holes(c):
        """Number of separate round holes of screw size, and the diameter when there is one."""
        h = c[(c[:, 9] == 1) & (c[:, 0] >= 0.7) & (c[:, 0] < 6)] if len(c) else c
        lines = []
        for x in h:
            for y in lines:
                d = x[4:7] - y[0][4:7]
                if abs(x[1:4] @ y[0][1:4]) > 0.999 and np.linalg.norm(d - (d @ x[1:4]) * x[1:4]) < 0.1:
                    y.append(x)
                    break
            else:
                lines.append([x])
        full = [y for y in lines if sum(x[7] / (2 * np.pi * x[0] * max(x[8], 1e-6)) for x in y) >= 0.75]
        return len(full), 2 * min(x[0] for x in full[0]) if len(full) == 1 else 0.0

    def _teeth(self, c):
        """Equal round flanks at equal distance around the main axis: a gear, pulley or knurl."""
        if self.axis is None or len(c) < 12:
            return 0
        c = c[np.abs(c[:, 1:4] @ self.axis) > 0.999]
        if len(c) < 12:
            return 0
        main = c[np.argmax(c[:, 7])]
        d = c[:, 4:7] - main[4:7]
        far = np.linalg.norm(d - np.outer(d @ self.axis, self.axis), axis=1)
        keys, n = np.unique(np.stack([c[:, 0].round(2), far.round(1)], axis=1)[far > 1], axis=0, return_counts=True)
        return int(n.max()) if len(n) else 0

    def _threaded(self, v):
        """(shank diameter, head diameter) of a screw drawn with its thread, or None."""
        k = int(np.argmax(np.ptp(v, axis=0)))
        o = [i for i in range(3) if i != k]
        lo, hi = v.min(axis=0), v.max(axis=0)
        if abs((hi - lo)[o[0]] - (hi - lo)[o[1]]) > 0.08 * (hi - lo)[o].max():
            return None
        r = np.hypot(*(v[:, o] - (lo + hi)[o] / 2).T)
        z = (v[:, k] - lo[k]) / max(hi[k] - lo[k], 1e-9)
        for z in (z, 1 - z):                           # the head can be at either end
            shank, head = z < 0.5, z > 0.7
            if shank.sum() < 40 or not head.any():
                continue
            a, b = 2 * float(r[shank].max()), 2 * float(r[head].max())
            ring = shank & (r > 0.45 * a)
            angle = np.arctan2(*(v[ring][:, o] - (lo + hi)[o] / 2).T)
            if 1.35 * a <= b <= 2.6 * a and len(np.unique((angle * 4).round())) >= 20 and len(np.unique(z[ring].round(2))) >= 8:
                return a, b
        return None

    def _hex(self):
        """Distance across flats of six equal sides around the main axis, or 0."""
        p = self.surf["plane"]
        if self.axis is None or len(p) < 6:
            return 0.0
        p = p[np.abs(p[:, :3] @ self.axis) < 0.01]
        for q in p:
            turn = np.degrees(np.arccos(np.clip(p[:, :3] @ q[:3], -1, 1)))
            alike = np.abs(p[:, 3] - q[3]) < 0.05 * q[3]
            if [int((alike & (np.abs(turn - a) < 2)).sum()) for a in (0, 60, 120, 180)] == [1, 2, 2, 1]:
                height = self.length if not self.bosses else max(0.1, self.length)
                return float(q[3] / height * np.sqrt(3))
        return 0.0


def _says(category, confidence, label, reason, **more):
    return {"category": category, "confidence": confidence, "label": label, "reason": reason,
            "fastener_type": "", "fastener_size": "", "drive": "", "material": "", **more}


def _metric(d, tol=0.2):
    m = min(METRIC, key=lambda x: abs(x - d))
    return m if abs(m - d) <= tol else None


# ---------------------------------------------------------------- shape alone
def by_shape(s):
    """What the shape alone proves, or None."""
    L, W, T = s.dims
    outer = s.bosses[-1][0] * 2 if s.bosses else 0.0
    inner = s.holes[0][0] * 2 if s.holes else 0.0
    through = s.holes and s.holes[0][1] >= 0.5 * s.length

    # battery cells: diameter and length are both standard
    if s.bosses and s.fill > 0.7 and not s.holes:
        for (d, h), kind in CELLS.items():
            if abs(outer - d) <= 0.5 and abs(L - h) <= 1.5:
                return _says("component", "high", f"{kind} battery cell", f"round, {outer:.1f} x {L:.1f} mm: "
                             f"the size of a {kind} cell", material="Li-ion")
    # bearings
    if through and outer:
        for (i, o, w), kind in BEARINGS.items():
            if abs(inner - i) <= 0.15 and abs(s.length - w) <= 0.2 and W <= o + 3 \
                    and any(abs(2 * r - o) <= 0.15 for r, _ in s.bosses):
                return _says("component", "high", f"{kind} bearing",
                             f"ring {i} x {o} x {w} mm: the size of a {kind} bearing")
    # screws: a shank and a wider, shorter head on one axis
    if s.bosses and len(s.bosses) <= 6 and L <= 150:
        shank = max(s.bosses, key=lambda b: b[1])
        d = 2 * shank[0]
        head = max([2 * r for r, _ in s.bosses if r > shank[0] * 1.25] + [s.hex if s.hex > 1.4 * d else 0.0])
        if head == 0 and 1.35 * d <= W <= 2.6 * d and abs(W - T) < 0.12 * W:
            head = W                                   # countersunk, domed or modelled without a cylinder
        size = _metric(d) or _metric(d * 1.2, 0.25)    # threads drawn at their core diameter
        rest = s.length - shank[1]
        if size and 1.35 * d <= head <= 2.7 * d and W <= 2.8 * d and rest <= 2.4 * d + 0.5 and not through:
            socket = s.hex and s.hex < 0.85 * head
            outside = s.hex and s.hex >= 0.95 * W * 0.86 and s.hex > 1.4 * d
            drive = "Hex" if socket or outside else ""
            return _says("fastener", "high", f"M{size:g} screw",
                         f"round {d:.1f} mm shank with a {head:.1f} mm head on the same axis", fastener_type="screw",
                         fastener_size=f"M{size:g}", drive=drive)
    if s.screw and 2 <= L <= 100 and s.fill < 0.75:
        size = _metric(s.screw[0], 0.25)
        if size:
            return _says("fastener", "medium", f"M{size:g} screw", f"threaded {s.screw[0]:.1f} mm shank with a "
                         f"{s.screw[1]:.1f} mm head", fastener_type="screw", fastener_size=f"M{size:g}")
    # nuts and hex spacers
    if s.hex and s.holes:
        size = _metric(inner, 0.25) or _metric(inner * 1.2, 0.25)
        flats = HEX_FLATS.get(size, 0)
        # chamfers make the measured sides a little too small: then the outline has to fit as well
        fits = abs(s.hex - flats) <= 0.35 if through else 0.88 * flats <= s.hex <= 1.06 * flats
        if size and fits and (through or (s.side_holes == 1 and flats * 0.98 <= L <= 1.17 * flats)):
            if s.length <= 1.25 * size + 0.3:
                return _says("fastener", "high", f"M{size:g} nut", f"six sides, {s.hex:.1f} mm across, with a "
                             f"{inner:.1f} mm hole: the size of an M{size:g} nut", fastener_type="nut",
                             fastener_size=f"M{size:g}", drive="none")
            return _says("structure", "high", "Hex spacer", f"six-sided tube, {s.hex:.1f} mm across, {s.length:.0f} mm long")
    # square nuts: DIN 562 and DIN 557
    if s.holes and s.side_holes == 1 and abs(L - W) < 0.15 and s.n_faces <= 24 and s.fill > 0.6 and through:
        size = _metric(2 * s.holes[-1][0], 0.25) or _metric(inner * 1.2, 0.25)
        if size and abs(W - HEX_FLATS.get(size, 0)) <= 0.3 and 0.4 * size <= T <= 0.95 * size:
            return _says("fastener", "high", f"M{size:g} square nut", f"{W:.1f} mm square, {T:.1f} mm thick, with one "
                         f"M{size:g} hole: a standard square nut", fastener_type="nut", fastener_size=f"M{size:g}", drive="none")
    # set screws: a plain threaded pin with a hex socket in its end
    if s.bosses and not s.holes and outer >= 0.97 * W and s.length >= 0.98 * L and 0 < s.hex <= 0.7 * outer \
            and s.length <= 8 * outer:
        size = _metric(outer, 0.1)
        if size:
            return _says("fastener", "high", f"M{size:g} set screw", f"{outer:.1f} mm pin without a head, with a hex socket",
                         fastener_type="screw", fastener_size=f"M{size:g}", drive="Hex")
    # rings
    if through and outer and W <= outer * 1.03 and s.n_faces <= 14:
        size = _metric(inner, 0.6)
        if size and s.length <= 0.25 * outer and s.length <= 3 and 1.5 <= outer / inner <= 3.5:
            return _says("fastener", "high", f"M{size:g} washer", f"flat ring {inner:.1f} x {outer:.1f} x {s.length:.1f} mm",
                         fastener_type="washer", fastener_size=f"M{size:g}", drive="none")
    if s.holes and outer and 2 <= inner <= 6.5 and outer <= 1.8 * inner + 0.6 and s.length <= 13 and s.n_faces > 14 \
            and W <= 1.8 * inner + 1.5 and s.side_holes <= 1 and (through or s.n_faces >= 100):
        return _says("other", "medium" if s.length <= 1.3 * outer else "low", "Threaded insert", f"short ribbed sleeve with a {inner:.1f} mm hole, pressed into its host",
                     fastener_type="pressed")
    # stepper motors: standard square flange with a round shaft
    if abs(L - W) < 0.5 or abs(W - T) < 0.5:
        side, depth = (W, L) if abs(W - T) < 0.5 else (W, T)
        n = _is(side, STEPPERS, 0.6)
        shafts = [r for r, _ in sorted(s.bosses + s.nearly) if 1.9 <= r <= 0.2 * side]
        if n and shafts and depth >= 0.35 * side and s.fill > 0.25:
            return _says("component", "high", f"{STEPPERS[n]} motor", f"{side:.1f} mm square body with a "
                         f"{2 * shafts[0]:.0f} mm shaft: the size of a {STEPPERS[n]} motor")
    # fans: standard frame with a round opening
    if abs(L - W) < 0.6:
        side, depth = _is(L, FAN_SIDES, 0.6), _is(T, FAN_DEPTHS, 0.6)
        if side and depth and T < 0.6 * L and s.holes and s.holes[-1][0] * 2 > 0.8 * L:
            return _says("component", "high", f"{side} mm fan", f"{L:.0f} x {W:.0f} x {T:.0f} mm frame with a round "
                         f"opening: a standard fan size")
    # motors: a round body with a thin shaft on its axis
    if len(s.bosses) >= 2 and not through:
        shaft, body = s.bosses[0], s.bosses[-1]
        if (body[0] >= 5 and 0.5 <= shaft[0] <= 0.35 * body[0] and shaft[1] >= 1.5 and body[1] >= 0.6 * body[0]
                and s.fill > 0.4 and W <= 2.3 * body[0]):
            return _says("component", "medium", "Motor", f"round {2 * body[0]:.0f} mm body with a {2 * shaft[0]:.1f} mm shaft on its axis")
    # aluminium profiles
    sides = next(((a, b) for a, b in PROFILES if abs(T - a) < 0.3 and abs(W - b) < 0.3), None)
    if sides and L > 2.5 * W and s.fill < 0.75 and s.n_faces >= 16:
        return _says("structure", "high", "Aluminium profile", f"{sides[0]} x {sides[1]} mm slotted profile, {L:.0f} mm long")
    rail = next((k for (a, b), k in RAILS.items() if abs(W - a) < 0.1 and abs(T - b) < 0.1), None)
    if rail and L > 6 * W and s.side_holes >= 2:
        return _says("component", "high", f"{rail} linear rail", f"{W:.1f} x {T:.1f} mm rail with {s.side_holes} screw holes")
    if s.teeth >= 12 and W > 0.8 * L and s.dims[0] >= 5:
        return _says("component", "low", "Toothed wheel", f"{s.teeth} equal teeth around one axis: a gear, a pulley or a knurled knob?")
    # rods, tubes and spacers
    if s.bosses and len(s.bosses) == 1 and outer >= 0.97 * W and s.length >= 0.98 * L and s.n_faces <= 8:
        if inner and s.fill < 0.78 and outer <= 1.8 * inner and outer <= 16 and s.length <= 2 * outer:
            return _says("structure", "low", "Spacer", f"plain sleeve, {inner:.1f} x {outer:.1f} x {L:.1f} mm: a spacer or a needle bearing?")
        if inner and s.fill < 0.78:
            return _says("structure", "medium", "Spacer", f"plain sleeve, {outer:.1f} mm across, {L:.0f} mm long")
        if L > 8 * outer and outer >= 2:
            return _says("structure", "medium", "Rod", f"plain round bar, {outer:.1f} x {L:.0f} mm")
        if 2 <= outer <= 8 and L >= 1.5 * outer:
            return _says("structure", "medium", "Post", f"plain round post, {outer:.1f} x {L:.0f} mm, without a head")
    # cables: thin round sections that change direction
    c = s.surf["cyl"]
    if len(c) >= 2 and s.fill < 0.35:
        thin = c[(c[:, 0] <= 4) & (c[:, 9] == 0) & (c[:, 8] > 4 * c[:, 0])]
        if len(thin) >= 2 and np.ptp(thin[:, 0]) < 0.05 and np.abs(thin[:, 1:4] @ thin[0, 1:4]).min() < 0.9 \
                and thin[:, 7].sum() > 0.6 * (c[:, 7].sum() + s.surf["plane"][:, 3].sum()):
            return _says("component", "medium", "Cable", f"thin {2 * thin[0, 0]:.1f} mm round section that changes direction")
    return None


# ---------------------------------------------------------------- with the surroundings
def recognise(parts, neighbours, housing, known=None):
    """parts: [{name, verts, volume, bounds, surf, geom_id, local}], neighbours: {name: [touching parts]}.
    known: {name: category} for parts that are already certain. Returns {name: result or None}."""
    known = known or {}
    P = {p["name"]: p for p in parts}
    memo, S = {}, {}
    for p in parts:
        key = p.get("geom_id") or p["name"]
        if key not in memo:
            s = Shape(p.get("local", p["verts"]), p["volume"], p.get("surf"))
            memo[key] = (s, by_shape(s))
        S[p["name"]] = memo[key]
    out = {n: (dict(r) if r else None) for n, (_, r) in S.items()}
    box = {n: np.asarray(p["bounds"], float) for n, p in P.items()}
    size = {n: b[1] - b[0] for n, b in box.items()}
    lo, hi = np.min([b[0] for b in box.values()], axis=0), np.max([b[1] for b in box.values()], axis=0)
    span = np.maximum(hi - lo, 1e-9)
    cat = lambda n: known.get(n) or (out[n]["category"] if out[n] and out[n]["confidence"] != "low" else None)
    near = lambda n, c=None: [q for q in neighbours.get(n, []) if c is None or cat(q) == c]
    same = {}
    for n in P:
        same.setdefault((tuple(S[n][0].dims.round(1)), round(S[n][0].volume, -1)), []).append(n)
    twins = {n: g for g in same.values() for n in g}

    mids = {n: b.mean(axis=0) for n, b in box.items()}
    for n in P:                                        # with a screw through it, a sleeve is a spacer
        if out[n] and out[n]["label"] == "Spacer" and out[n]["confidence"] == "low":
            r = S[n][0].dims[0] / 4
            if any(np.sum(np.abs(mids[q] - mids[n]) < r) >= 2 for q in near(n, "fastener")):
                out[n].update(confidence="medium", reason=out[n]["reason"].split(":")[0] + ", with a screw through it")
    if not out.get(housing) and not known.get(housing) and S[housing][0].fill > 0.02:
        mid = np.array([box[q].mean(axis=0) for q in P if q != housing]).reshape(-1, 3)
        holds = np.all((mid > box[housing][0]) & (mid < box[housing][1]), axis=1).mean() if len(mid) else 0.0
        out[housing] = _says("structure", "medium" if holds >= 0.3 else "low", "Housing", "largest part of the product"
                             + ("" if holds >= 0.3 else ", but few parts are inside it"))
    base = np.sort(size[housing])[::-1]
    todo = [n for n in P if out[n] is None or (out[n]["confidence"] == "low" and (n != housing or out[n]["label"] == "Housing"))]
    hold = {n: out[n] for n in todo}
    out.update({n: None for n in todo})

    # a plain pin inside a wheel, a bearing or a small arm is a shaft or a dowel, not a post
    for n in P:
        if n in known or not out[n] or out[n]["label"] not in ("Post", "Rod") or out[n]["confidence"] == "low":
            continue
        k = int(np.argmax(size[n]))
        o = [i for i in range(3) if i != k]
        around = [q for q in near(n) if q != housing and np.all(box[q][0][o] < mids[n][o]) and np.all(box[q][1][o] > mids[n][o])]
        inside = np.zeros(20, bool)
        at = np.linspace(box[n][0][k], box[n][1][k], 22)[1:-1]
        for q in around:
            inside |= (at > box[q][0][k]) & (at < box[q][1][k])
        if inside.mean() >= 0.5 and S[n][0].dims[0] <= 60:
            out[n] = _says("component", "low", "Shaft or pin", f"plain {S[n][0].dims[1]:.1f} mm pin inside {around[0]}: a shaft or a dowel pin?")

    for n in todo:                                     # large thin or hollow parts: the enclosure
        s = S[n][0]
        L, W, T = s.dims
        if n == housing:
            continue
        if L >= 0.8 * base[0] and W >= 0.8 * base[1]:
            if s.fill < 0.25 and T <= 3 and s.n_faces <= 40:
                out[n] = _says("other", "medium", "Gasket", "thin frame that follows the outline of the housing",
                               fastener_type="adhesive")
            else:
                if s.fill < 0.06:                      # a belt or a wire loop, not a cover
                    continue
                # a plate of board thickness can be the main board: decided below, or by the user
                board = _is(T, BOARD_MM, 0.06) and s.fill >= 0.5
                out[n] = _says("structure", "low" if board else "medium", "Cover",
                               f"flat {T:.1f} mm plate as large as the housing: a cover or a circuit board?" if board
                               else "same outline as the housing")
        elif s.fill < 0.25 and L >= 0.4 * float(span.max()):
            mid = np.array([box[q].mean(axis=0) for q in P if q != n])
            inside = int(np.all((mid > box[n][0]) & (mid < box[n][1]), axis=1).sum())
            sure = inside >= 3 and L >= 0.6 * float(span.max())
            out[n] = _says("structure", "medium" if sure else "low", "Shell or frame",
                           f"large hollow part around {inside} other parts" if sure else "hollow part: a frame, a fan or a filter?")

    for n in todo:                                     # circuit boards
        if out[n] and out[n]["confidence"] != "low":
            continue
        s = S[n][0]
        L, W, T = s.dims
        t = _is(T, BOARD_MM, 0.06)
        planes = s.surf["plane"][:, 3]
        tiny = sum(S[q][0].dims[0] <= 16 and S[q][0].dims[2] <= 3 for q in near(n))
        crowded = tiny >= MANY_CHIPS and 0.3 <= T <= 2.5      # copper and paint can be drawn on top: any thickness
        if not (t or crowded) or W < 10 or s.fill < 0.5 or not len(planes) or np.sort(planes)[-2:].sum() < 0.75 * planes.sum():
            continue
        riders = [q for q in near(n) if S[q][0].dims[0] < 30 and cat(q) != "fastener" and S[q][0].volume < s.volume]
        screws = near(n, "fastener")
        flat = int(np.argmin(size[n]))
        posts = [q for q in near(n, "structure") if size[q][flat] < 40 and S[q][0].dims[0] < 45]
        facts = []
        if t == 1.6:
            facts.append("1.6 mm thick, the usual board thickness")
        if crowded:
            facts += [f"carries {tiny} chip-sized parts"] * 3
        elif len(riders) >= 4:
            facts += [f"carries {len(riders)} small parts"] * 2
        if len(screws) >= 3:
            facts.append(f"held by {len(screws)} screws")
        if len(posts) >= 3:
            facts.append(f"stands on {len(posts)} posts")
        if len(facts) >= 2:
            out[n] = _says("component", "high" if len(facts) >= 3 else "medium", "Circuit board",
                           f"flat plate, {', '.join(dict.fromkeys(facts))}", material="FR4")

    for n in todo:                                     # stuck-on parts
        if out[n]:
            continue
        s = S[n][0]
        L, W, T = s.dims
        touch = [q for q in near(n) if cat(q) != "fastener"]
        thin = s.volume / max(0.5 * _area(P[n]), 1e-9)       # real thickness, also for curved labels
        ends = [k for k in range(3) if abs(box[n][0][k] - lo[k]) < 0.1 or abs(box[n][1][k] - hi[k]) < 0.1]
        flat = int(np.argmin(size[n]))
        board = touch[0] if len(touch) == 1 and out[touch[0]] and out[touch[0]]["label"] == "Circuit board" else None
        chip = lambda q: S[q][0].dims[0] <= 16 and S[q][0].dims[2] <= 3
        # taller things on a board (switch, port, sensor) may be plugged in: not decided here
        if board and chip(n) and sum(chip(q) for q in near(board)) >= 8 and not near(n, "fastener"):
            out[n] = _says("other", "medium", "Soldered part", f"small part that sits only on the board {board}",
                           fastener_type="soldered")
        elif thin <= 0.5 and 6 <= L < 120 and T <= 0.5 * W and s.fill > 0.1 and s.n_faces <= 12 and not s.side_holes and not near(n, "fastener"):
            out[n] = _says("other", "medium", "Label", f"only {thin:.1f} mm thick", fastener_type="adhesive")
        elif len(twins[n]) >= 3 and flat in ends and L <= 40 and T <= 15 and len(touch) == 1:
            out[n] = _says("other", "medium", "Foot", f"one of {len(twins[n])} equal pads on the outside of the product",
                           fastener_type="adhesive")
        elif T <= 2.05 and T / W < 0.15 and L <= 60 and s.n_faces <= 10 and s.fill > 0.9 and not s.side_holes and 1 <= len(touch) <= 2 and not near(n, "fastener") \
                and any(cat(q) == "component" for q in touch):
            out[n] = _says("other", "medium", "Thermal pad", f"{T:.0f} mm sheet on a component, not screwed",
                           fastener_type="adhesive")

    # chips drawn as several bodies: small parts that touch nothing but a crowded board and each other
    chip = lambda q: S[q][0].dims[0] <= 16 and S[q][0].dims[2] <= 3
    for b in [n for n in P if out[n] and out[n]["label"] == "Circuit board"]:
        on = [q for q in near(b) if chip(q)]
        if len(on) < MANY_CHIPS:
            continue
        group, queue = set(on), list(on)
        while queue:
            for q in near(queue.pop()):
                if q not in group and q != b and chip(q) and q not in known:
                    group.add(q)
                    queue.append(q)
        for q in group:
            if q in todo and (not out[q] or out[q]["confidence"] == "low" or out[q]["label"] == "Thermal pad") \
                    and all(x == b or x in group for x in near(q)):
                out[q] = _says("other", "medium", "Soldered part", f"small part that sits only on the board {b}",
                               fastener_type="soldered")

    for n in todo:                                     # things that need a human eye
        if out[n]:
            continue
        s = S[n][0]
        L, W, T = s.dims
        side, depth = _is(L, FAN_SIDES, 0.3), _is(T, FAN_DEPTHS, 0.3)
        screws, touch = near(n, "fastener"), [q for q in near(n) if cat(q) != "fastener"]
        slot = any(out[q] and out[q]["label"] == "Aluminium profile" for q in near(n))
        bolt = _metric(s.hole_d, 0.25) or _metric(s.hole_d * 1.2, 0.25)
        if slot and s.side_holes == 1 and bolt and L <= 25 and T >= 1.5 and s.fill > 0.35:
            out[n] = _says("other", "medium", f"M{bolt:g} slot nut", f"small block with one {s.hole_d:.1f} mm hole in the "
                           "slot of a profile, where it stays", fastener_type="pressed")
        elif L > 9 * W and W <= 8 and not s.side_holes:
            out[n] = _says("component", "low", "Cable", "long and thin: a cable or a bar?")
        elif abs(L - W) < 0.3 and side and depth and T < 0.6 * L and screws:
            out[n] = _says("component", "medium" if len(screws) >= 3 else "low", f"{side} mm fan",
                           f"block of {L:.0f} x {W:.0f} x {T:.0f} mm, a standard fan size"
                           + (f", held by {len(screws)} screws" if len(screws) >= 3 else ""))
        elif len(screws) >= 2 and (s.side_holes >= 2 or T <= 4):
            out[n] = _says("structure", "low", "Bracket or plate",
                           f"held by {len(screws)} fasteners")
        elif s.fill > 0.6 and T >= 3 and L >= 9 and s.volume >= 200 and L < 0.7 * base[0] and len(touch) <= 3:
            out[n] = hold[n] or _says("component", "low", "Functional unit", "solid block inside the product; the shape does not show what it is")
    for n in todo:                                     # small parts that a cable runs through
        L, W, T = S[n][0].dims
        if (out[n] and out[n]["label"] != "Functional unit") or L > 25:
            continue
        for q in near(n):
            k = int(np.argmax(size[q]))
            if out[q] and out[q]["label"] == "Cable" and box[q][0][k] < box[n][0][k] - 1 and box[q][1][k] > box[n][1][k] + 1:
                out[n] = _says("fastener", "low", "Cable clip", f"small part around {q}, which runs through it: a clip?",
                               fastener_type="clip", drive="none")
                break
    for n, r in hold.items():
        out[n] = out[n] or r
    return out


def _area(p):
    f, v = np.asarray(p["faces"]), np.asarray(p["verts"])
    t = v[f]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)
