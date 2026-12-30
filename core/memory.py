"""
Remembers what the user said a part is, and recognises the same shape in later files.

A shape is stored as a few measurements that do not depend on its name, position or rotation.
Only answers confirmed by a person are stored, in models/learned_parts.json on this computer.

A detailed shape (a connector, a clip with a hook) is as good as a fingerprint: the answer is
used. A plain block is not, because a battery and a spacer can have the same size: there the
earlier answer is only suggested and the user is asked again.
"""
import json
import os
import threading
import time
import uuid
from datetime import date
from pathlib import Path

import numpy as np

STORE = Path(__file__).resolve().parent.parent / "models" / "learned_parts.json"
FIELDS = ("category", "fastener_type", "fastener_size", "drive", "material")
LOCK = threading.RLock()    # one change at a time
DISTINCT_FACES = 16         # fewer surfaces than this could be many different things
SIZE_TOL, SHARE_TOL = 0.05, 0.005      # mm on each side; share of volume and area


def measure(part):
    """{size, volume, area, faces, radii} of a part, the same however it is turned."""
    geom = part.geom
    v = np.asarray(geom["verts"] if geom else part.mesh.vertices, float)
    surf = geom["surf"] if geom else None
    radii = sorted(set(np.round(surf["cyl"][:, 0], 1).tolist())) if surf and len(surf["cyl"]) else []
    return {"size": np.sort(np.ptp(v, axis=0))[::-1].round(3).tolist(), "volume": round(float(part.volume), 3),
            "area": round(float(part.mesh.area), 3), "faces": int(surf["n_faces"]) if surf else 0, "radii": radii[:12]}


def same(a, b):
    close = lambda x, y: abs(x - y) <= SHARE_TOL * max(abs(x), abs(y), 1e-6)
    return (a["faces"] == b["faces"] and max(abs(x - y) for x, y in zip(a["size"], b["size"])) <= SIZE_TOL
            and close(a["volume"], b["volume"]) and close(a["area"], b["area"])
            and len(a["radii"]) == len(b["radii"])
            and all(abs(x - y) <= 0.11 for x, y in zip(a["radii"], b["radii"])))


def load(path=None):
    path = Path(path or STORE)
    with LOCK:
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        except ValueError:                             # damaged file: start again, keep the old one
            path.replace(path.with_suffix(".damaged.json"))
            return []


def learn(parts_and_rows, source, path=None):
    """Store confirmed answers. A newer answer for the same shape replaces the older one."""
    with LOCK:
        return _learn(parts_and_rows, source, Path(path or STORE))


def _learn(parts_and_rows, source, path):
    known, new = load(path), 0
    for part, row in parts_and_rows:
        if (row.get("category") or "unknown") == "unknown":
            continue
        m = measure(part)
        if m["volume"] <= 0:
            continue
        known = [k for k in known if not same(k["shape"], m)]
        known.append({"shape": m, "name": part.name, "file": source, "date": date.today().isoformat(),
                      **{f: row.get(f) or "" for f in FIELDS}})
        new += 1
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        temp.write_text(json.dumps(known, indent=1, ensure_ascii=False), encoding="utf-8")
        for wait in (0.05, 0.1, 0.2, 0.4, None):
            try:
                os.replace(temp, path)
                break
            except PermissionError:                    # Windows: another program is reading the file
                if wait is None:
                    temp.unlink(missing_ok=True)
                    raise
                time.sleep(wait)
    return new


def recall(parts, path=None):
    """{part name: earlier answer} with "sure" True for shapes detailed enough to be told apart."""
    known, out, memo = load(path), {}, {}
    if not known:
        return out
    by_faces = {}
    for k in known:
        by_faces.setdefault(k["shape"]["faces"], []).append(k)
    for p in parts:
        key = id(p.geom) if p.geom else p.name
        if key not in memo:
            m = measure(p)
            memo[key] = next((k for k in by_faces.get(m["faces"], []) if same(k["shape"], m)), None)
        if memo[key]:
            out[p.name] = {**memo[key], "sure": memo[key]["shape"]["faces"] >= DISTINCT_FACES}
    return out


def apply(rows, found, source):
    """Put the earlier answers into the part list. A clear name that says otherwise is not overruled."""
    used = 0
    for r in rows:
        k = found.get(r["instance"])
        if not k or r.get("source") == "bom":
            continue
        lithium = lambda x: x.get("material") == "Li-ion"       # decides whether the safety rules apply
        agrees = r["category"] == k["category"] and (r.get("fastener_type") or "") == k["fastener_type"] \
            and lithium(r) == lithium(k)
        where = f"you said so for the same shape ({k['name']} in {k['file']})"
        if agrees:
            if r["review"] and k["sure"]:
                r.update(review="", confidence="high", source="memory", reason=where)
                used += 1
            continue
        named = r.get("source") == "name" and not r["review"] and (r["instance"] != k["name"] or k["file"] != source)
        if named:
            r.update(review="yes", confidence="low",
                     reason=f"{r['reason']}, but the same shape was {k['category']} before ({k['name']} in {k['file']})")
            continue
        r.update({f: k[f] for f in FIELDS}, source="memory", ai_label="")
        if k["sure"] or (r["instance"] == k["name"] and k["file"] == source):       # or the same file again
            r.update(review="", confidence="high", reason=where)
        else:
            r.update(review="yes", confidence="low",
                     reason=f"a plain shape of this size was {k['category']} before ({k['name']} in {k['file']})")
        used += 1
    return used
