"""
ServiceScope web page (runs on this computer only).

  python app.py      then open http://127.0.0.1:5000

Upload a CAD assembly, check the parts the tool was unsure about, get the score.
Results are kept in the 'runs' folder.
"""
import json
import os
import re
import subprocess
import sys
import threading
import traceback
import uuid
from pathlib import Path
from urllib.parse import quote

import yaml
from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from core import memory, pipeline
from core.dashboard import build_dashboard
from core.design import locked_by_row, repair_rates
from core.pdf_report import build_pdf

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
LEARNED = memory.STORE           # what the user said about earlier parts
LIMITS = yaml.safe_load(pipeline.LIMITS.read_text(encoding="utf-8"))
SERVICE, PARTNER = "service_records.csv", "compare_with.txt"
KEEP_LOADED = 4                 # assemblies kept in memory so the part list can be edited again
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
JOBS = {}

# choices in the part list -> BOM fields
TYPES = {
    "component": ("Component to score", {"category": "component", "fastener_type": ""}),
    "battery": ("Lithium battery", {"category": "component", "fastener_type": "", "material": "Li-ion"}),
    "cable": ("Cable to score", {"category": "component", "fastener_type": "cable"}),
    "structure": ("Housing or bracket", {"category": "structure", "fastener_type": ""}),
    "screw": ("Screw", {"category": "fastener", "fastener_type": "screw"}),
    "nut": ("Nut", {"category": "fastener", "fastener_type": "nut"}),
    "washer": ("Washer", {"category": "fastener", "fastener_type": "washer"}),
    "clip": ("Clip", {"category": "fastener", "fastener_type": "clip"}),
    "rivet": ("Rivet", {"category": "fastener", "fastener_type": "rivet"}),
    "adhesive": ("Glued item", {"category": "other", "fastener_type": "adhesive"}),
    "soldered": ("Soldered to a board", {"category": "other", "fastener_type": "soldered"}),
    "pressed": ("Pressed-in insert", {"category": "other", "fastener_type": "pressed"}),
    "other": ("Other loose part", {"category": "other", "fastener_type": ""}),
    "unknown": ("Not sure", {"category": "unknown", "fastener_type": ""}),
}


def _type_of(row):
    cat, ft = row.get("category") or "unknown", row.get("fastener_type") or ""
    if cat == "component":
        if ft == "cable":
            return ft
        return "battery" if row.get("material") == "Li-ion" else "component"
    if ft in TYPES and TYPES[ft][1]["category"] == cat:
        return ft
    return "screw" if cat == "fastener" else (cat if cat in TYPES else "unknown")


def _folder(job_id):
    if not re.fullmatch(r"[0-9a-f]{10}", job_id):
        abort(404)
    return RUNS / job_id


def _start(job_id, work):
    """Run work(progress) in the background and keep the job's state up to date."""
    job = JOBS[job_id]
    job.update(state="running", error=None)

    def progress(stage, pct, msg):
        job.update(pct=pct, message=msg)

    def go():
        try:
            work(progress)
        except pipeline.PipelineError as e:
            job.update(state="error", error=e.message)
        except Exception as e:                       # show the reason, keep the trace in the console
            traceback.print_exc()
            job.update(state="error", error=str(e) or type(e).__name__)

    threading.Thread(target=go, daemon=True).start()


def _score(job_id, fixed=None):
    job, folder = JOBS[job_id], _folder(job_id)

    def work(progress):
        summary = pipeline.analyse(job["prep"], folder, fixed=fixed, progress=progress,
                                   service_path=folder / SERVICE if (folder / SERVICE).is_file() else None)
        job.update(state="done", pct=100, summary=summary)
    _start(job_id, work)


def _finished(job_id):
    """The summary of a scored run, or None."""
    if not re.fullmatch(r"[0-9a-f]{10}", job_id):
        return None
    saved = RUNS / job_id / "summary.json"
    s = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    return s if s.get("status") == "done" and s["product"]["final_score"] is not None else None


def _partner(job_id):
    """The earlier version this run is compared with: {id, name, score} or None."""
    f = _folder(job_id) / PARTNER
    other = f.read_text(encoding="utf-8") if f.is_file() else ""
    s = _finished(other)
    return {"id": other, "name": s["input"], "score": s["product"]["final_score"]} if s else None


def _forget_old():
    loaded = [j for j in JOBS.values() if j.get("prep")]
    for j in loaded[:-KEEP_LOADED]:
        if j["state"] != "running":
            j["prep"] = None


@app.get("/")
def index():
    against = request.args.get("against", "")
    first = _finished(against)
    return render_template("index.html", limits=LIMITS["parts"], error=None, against=against if first else "",
                           first=first)


@app.post("/run")
def run():
    f, against = request.files.get("step"), request.form.get("against", "")
    first = _finished(against)
    ext = Path(f.filename).suffix.lower() if f and f.filename else ""
    if ext not in LIMITS["file"]["allowed_extensions"]:
        return render_template("index.html", limits=LIMITS["parts"],
                               error="Choose a STEP file (.step or .stp).",
                               against=against if first else "", first=first), 400
    job_id = uuid.uuid4().hex[:10]
    folder = _folder(job_id)
    folder.mkdir(parents=True)
    step = folder / (secure_filename(Path(f.filename).stem) or "model")
    step = step.with_name(step.name + ext)
    f.save(step)
    bom = None
    if request.files.get("bom") and request.files["bom"].filename:
        bom = folder / "uploaded_bom.csv"
        request.files["bom"].save(bom)
    if request.files.get("service") and request.files["service"].filename:
        request.files["service"].save(folder / SERVICE)
    if first:
        (folder / PARTNER).write_text(against, encoding="utf-8")
    use_ai = bool(request.form.get("ai"))
    job = JOBS[job_id] = {"state": "running", "pct": 1, "message": "Starting", "name": step.name}

    def work(progress):
        prep = job["prep"] = pipeline.prepare(step, folder, bom, use_ai, progress=progress, learned=LEARNED)
        _forget_old()
        if prep.ai_error or any(r["review"] for r in prep.rows) or not any(
                r["category"] == "component" for r in prep.rows):
            job.update(state="review")
        else:
            _score(job_id)
    _start(job_id, work)
    return redirect(f"/job/{job_id}")


@app.get("/job/<job_id>")
def job_page(job_id):
    if job_id not in JOBS and not _folder(job_id).is_dir():
        abort(404)
    return render_template("job.html", job_id=job_id, types={k: v[0] for k, v in TYPES.items()})


@app.get("/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if job is None:                               # server restarted: read the saved summary
        saved = _folder(job_id) / "summary.json"
        if not saved.is_file():
            return jsonify(state="error", error="This run was interrupted. Upload the file again.")
        summary = json.loads(saved.read_text(encoding="utf-8"))
        return jsonify(state="done", name=summary["input"], summary=summary, editable=False,
                       partner=_partner(job_id))
    shown = {k: v for k, v in job.items() if k != "prep"}
    return jsonify({**shown, "editable": bool(job.get("prep")), "partner": _partner(job_id)})


@app.get("/parts/<job_id>")
def parts(job_id):
    """The part list, with identical parts of the same type on one line."""
    prep = (JOBS.get(job_id) or {}).get("prep")
    if not prep:
        abort(404)
    row_of = {r["instance"]: r for r in prep.rows}
    size_of = {p.name: [round(float(x), 1) for x in sorted(p.size, reverse=True)] for p in prep.parts}
    lines = {}
    for gid, members in prep.groups.items():
        for m in members:
            r = row_of[m]
            key = (gid, _type_of(r), bool(r["review"]))
            line = lines.setdefault(key, {"parts": [], "type": key[1], "unsure": key[2],
                                          "reason": r["reason"], "size": size_of[m],
                                          "label": r.get("ai_label", "")})
            line["parts"].append(m)
    comps = [r for r in prep.rows if r["category"] == "component"]
    rules = yaml.safe_load(pipeline.RULES.read_text(encoding="utf-8"))
    rates = repair_rates({r["instance"]: {**r, "repair": ""} for r in comps}, rules)
    settings = [{"name": r["instance"], "repair": r.get("repair") or "", "position": r.get("position") or "",
                 "keep_near": [n for n in re.split(r"\s*;\s*", r.get("keep_near") or "") if n],
                 "assumed": rates[r["instance"]]["level"],
                 "locked": bool(locked_by_row(r["instance"], {**r, "position": ""}, rules))} for r in comps]
    return jsonify(settings=settings, lines=sorted(lines.values(), key=lambda x: -max(x["size"])), ai_error=prep.ai_error,
                   fixed=prep.housing, names=sorted(size_of, key=lambda n: -max(size_of[n])))


@app.post("/confirm/<job_id>")
def confirm(job_id):
    job = JOBS.get(job_id)
    if not job or not job.get("prep"):
        return jsonify(error="This file is no longer loaded. Upload it again."), 409
    if job["state"] == "running":
        return jsonify(error="Still working on this file."), 409
    data = request.get_json()
    if not isinstance(data, dict) or not isinstance(data.get("types") or {}, dict):
        abort(400)
    edits, row_of = {}, {r["instance"]: r for r in job["prep"].rows}
    for name, t in (data.get("types") or {}).items():
        if not isinstance(t, str) or t not in TYPES or name not in row_of:
            continue
        now = row_of[name]
        if t == _type_of(now) and t != "unknown":      # confirmed as it is: keep every detail
            edits[name] = {k: now.get(k) or "" for k in TYPES[t][1]}
        else:
            edits[name] = dict(TYPES[t][1])
            if now.get("material") == "Li-ion" and t != "battery":
                edits[name]["material"] = "not lithium"
    pipeline.apply_edits(job["prep"], edits, _folder(job_id), LEARNED)
    settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
    pipeline.apply_settings(job["prep"], {n: v for n, v in settings.items() if isinstance(v, dict)}, _folder(job_id))
    fixed = data.get("fixed")
    _score(job_id, fixed if fixed in {p.name for p in job["prep"].parts} else None)
    return jsonify(ok=True)


@app.get("/files/<job_id>/<path:name>")
def files(job_id, name):
    return send_from_directory(_folder(job_id), name)


@app.get("/report/<job_id>")
def report(job_id):
    """The result as a PDF to download."""
    saved = _folder(job_id) / "summary.json"
    s = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    if s.get("status") != "done" or not s.get("confidence"):
        abort(404)
    name = f"{Path(s['input']).stem}_report.pdf"
    build_pdf(s, saved.with_name(name))
    return send_from_directory(saved.parent, name, as_attachment=True)


@app.get("/compare/<job_a>/<job_b>")
def compare(job_a, job_b):
    """Two scored versions side by side."""
    runs = [(j, _finished(j)) for j in (job_a, job_b)]
    if not all(s for _, s in runs):
        abort(404)
    reports = [json.loads((_folder(j) / s["files"]["score"]).read_text(encoding="utf-8")) for j, s in runs]
    return build_dashboard(*reports, *(f"/files/{j}/{quote(s['files']['viewer'])}" for j, s in runs))


@app.get("/fix/<job_id>")
def fix(job_id):
    """Try moving the parts that are in the way, make the moves that help and compare before and after."""
    folder = _folder(job_id)
    if not (folder / "summary.json").is_file():
        abort(404)
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") == "rejected" or "fixed" not in s:
        abort(404)
    step, bom, fixes = folder / s["input"], folder / s["files"]["bom"], folder / "autofix.json"
    common = [step, "--bom", bom, "--fixed", s["fixed"][0]]
    if (folder / SERVICE).is_file():
        common += ["--service", folder / SERVICE]
    for cmd in (["core.autofix", *common, "--out", fixes],
                ["core.applyfix", *common, "--fixes", fixes, "--out", folder / "fix"]):
        r = subprocess.run([sys.executable, "-m", *map(str, cmd)], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            last = (r.stderr.strip().splitlines() or ["it failed"])[-1]
            return "Auto-fix: " + last, 200, {"Content-Type": "text/plain"}
    return redirect(f"/files/{job_id}/fix/dashboard.html")


if __name__ == "__main__":
    print("ServiceScope is running at http://127.0.0.1:5000 (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
