"""
ServiceScope web page (runs on this computer only).

  python app.py      then open http://127.0.0.1:5000

Upload a CAD assembly, check the parts the tool was unsure about, get the score.
Results are kept in the 'runs' folder.
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import yaml
from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from core import cancel, constraints, loader, memory, pipeline, study
from core.validate import alike_line, figure_lines
from core.dashboard import build_dashboard
from core.design import locked_by_row, repair_rates
from core.pdf_report import build_pdf
from core.scoring import limit_for, rated

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
STUDIES = ROOT / "studies"         # frozen predictions and what people measured; never cleaned up
LEARNED = memory.STORE           # what the user said about earlier parts
LIMITS = yaml.safe_load(pipeline.LIMITS.read_text(encoding="utf-8"))
SERVICE, PARTNER, CONSTRAINTS, LIMIT = "service_records.csv", "compare_with.txt", "constraints.yaml", "time_limit.txt"
KEEP_LOADED = 4                 # assemblies kept in memory so the part list can be edited again
app = Flask(__name__)
MAX_LIST_MB = 5                 # largest parts list or service file
UNFINISHED_DAYS = 1             # uploads without a result are removed after this time
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
JOBS = {}
FIXES = {}                      # auto-fix per run: {state, message} and url or error
BUSY = threading.Lock()         # one analysis at a time: each already uses every processor core
LOCK = threading.Lock()         # held while a run is checked and taken, so that two clicks never start two jobs
FIX_TIMEOUT = 15 * 60           # seconds for each of the two auto-fix steps
OWN_HOSTS = {"localhost", "127.0.0.1", "::1"}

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
    "plug": ("Plug, pulled by hand", {"category": "fastener", "fastener_type": "plug"}),
    "wires": ("Wires that belong to a part", {"category": "other", "fastener_type": "cable"}),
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
    if ft == "cable" and cat == "other":
        return "wires"
    if ft in TYPES and TYPES[ft][1]["category"] == cat:
        return ft
    return "screw" if cat == "fastener" else (cat if cat in TYPES else "unknown")


@app.before_request
def only_this_page():
    """Other websites open in the same browser must not be able to use this server."""
    if urlsplit("//" + request.host).hostname not in OWN_HOSTS:
        abort(403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("Origin")
        if (origin and urlsplit(origin).netloc != request.host) or request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)


DATA_PATHS = ("status", "parts", "confirm", "fix", "cancel", "delete")      # answered with JSON, also when it fails


def _problem(text, code):
    path = request.path.split("/")
    if path[1] in DATA_PATHS or path[-1] in ("data", "form") or "rows" in path or (path[1] == "study" and request.method == "POST"):
        return jsonify(error=text), code
    return render_template("message.html", text=text + "."), code


@app.errorhandler(HTTPException)
def http_problem(e):
    if e.code == 413:
        return _start_page(f"The upload is too large. The limit is {app.config['MAX_CONTENT_LENGTH'] // 2 ** 20} MB in total", 413)
    if e.code is None or e.code < 400:
        return e
    return _problem({404: "This page or result is not here. It may have been deleted", 403: "This request is not allowed",
                     400: "The request could not be read"}.get(e.code, e.name), e.code)


@app.errorhandler(Exception)
def crash(e):
    traceback.print_exc()
    return _problem(f"Something went wrong in the program: {str(e) or type(e).__name__}", 500)


def _folder(job_id):
    if not re.fullmatch(r"[0-9a-f]{10}", job_id):
        abort(404)
    return RUNS / job_id


def _start(job_id, work, stop=None):
    """Run work(progress) in the background and keep the job's state up to date. stop: ends it when set."""
    job = JOBS[job_id]
    stop = stop or threading.Event()
    job.update(state="running", error=None, stop=stop)

    def progress(stage, pct, msg):
        cancel.check()
        job.update(pct=pct, message=msg)

    def go():
        try:
            with cancel.allow(stop):
                if not BUSY.acquire(blocking=False):
                    progress("wait", 1, "Waiting for another file")
                    while not BUSY.acquire(timeout=0.3):
                        cancel.check()
                try:
                    work(progress)
                finally:
                    BUSY.release()
        except cancel.Cancelled:
            if job.get("prep"):                        # back to the part list
                job.update(state="review")
            else:
                shutil.rmtree(_folder(job_id), ignore_errors=True)
                job.update(state="error", error="Cancelled.")
        except pipeline.PipelineError as e:
            job.update(state="error", error=e.message)
        except Exception as e:                       # show the reason, keep the trace in the console
            traceback.print_exc()
            job.update(state="error", error=str(e) or type(e).__name__)

    threading.Thread(target=go, daemon=True).start()


def _limit(job_id, rules):
    """The time limit chosen for this run, or the one in rules.yaml."""
    f = _folder(job_id) / LIMIT
    try:
        return limit_for(rules, f.read_text(encoding="utf-8").strip() if f.is_file() else None)
    except ValueError:
        return limit_for(rules)


def _score(job_id, fixed=None, stop=None):
    job, folder = JOBS[job_id], _folder(job_id)

    def work(progress):
        summary = pipeline.analyse(job["prep"], folder, fixed=fixed, progress=progress,
                                   time_limit=(folder / LIMIT).read_text(encoding="utf-8").strip() if (folder / LIMIT).is_file() else None,
                                   service_path=folder / SERVICE if (folder / SERVICE).is_file() else None)
        job.update(state="done", pct=100, summary=summary)
    _start(job_id, work, stop)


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


def _start_page(error=None, code=200, against=""):
    first = _finished(against)
    return render_template("index.html", limits=LIMITS["parts"], error=error and error[0].upper() + error[1:].rstrip(".") + ".",
                           against=against if first else "", first=first, max_mb=app.config["MAX_CONTENT_LENGTH"] // 2 ** 20), code


@app.get("/")
def index():
    return _start_page(against=request.args.get("against", ""))


@app.post("/run")
def run():
    f, against = request.files.get("step"), request.form.get("against", "")
    first = _finished(against)
    ext = Path(f.filename).suffix.lower() if f and f.filename else ""
    if ext not in LIMITS["file"]["allowed_extensions"]:
        return _start_page("Choose a STEP file (.step or .stp)", 400, against)
    if shutil.disk_usage(RUNS).free < 3 * (request.content_length or 0) + 200 * 2 ** 20:
        return _start_page("The disk is almost full. Delete saved results or free some space, then try again", 507, against)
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
    problem = loader.diagnose_step(step)
    for what, table in (("parts list", bom), ("service file", folder / SERVICE)):
        if problem or not table or not table.is_file():
            continue
        if table.stat().st_size > MAX_LIST_MB * 2 ** 20:
            problem = f"the {what} is larger than {MAX_LIST_MB} MB"
        elif table == bom:
            try:
                loader.read_bom(bom)
            except ValueError as e:
                problem = str(e)
    if problem:                                        # nothing of a refused upload is kept
        shutil.rmtree(folder, ignore_errors=True)
        return _start_page(problem, 400, against)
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
            _score(job_id, stop=job["stop"])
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
        summary = rated(json.loads(saved.read_text(encoding="utf-8")))
        return jsonify(state="done", name=summary["input"], summary=summary, editable=False,
                       partner=_partner(job_id))
    shown = {k: v for k, v in job.items() if k not in ("prep", "stop")}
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
    return jsonify(time_limit=_limit(job_id, rules), settings=settings, lines=sorted(lines.values(), key=lambda x: -max(x["size"])), ai_error=prep.ai_error,
                   fixed=prep.housing, names=sorted(size_of, key=lambda n: -max(size_of[n])))


@app.post("/confirm/<job_id>")
def confirm(job_id):
    job = JOBS.get(job_id)
    if not job or not job.get("prep"):
        return jsonify(error="This file is no longer loaded. Upload it again."), 409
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
    fixed = data.get("fixed") if isinstance(data.get("fixed"), str) and data["fixed"] in row_of else None
    problem = pipeline.base_problem(job["prep"], fixed, edits.get(fixed)) if fixed else None
    if problem:
        return jsonify(error=problem + ". Choose another base."), 400
    rules = yaml.safe_load(pipeline.RULES.read_text(encoding="utf-8"))
    chosen = data.get("time_limit")
    if chosen not in (None, ""):
        try:
            chosen = limit_for(rules, chosen)["seconds"]
        except ValueError as e:
            return jsonify(error=str(e)[0].upper() + str(e)[1:] + "."), 400
    with LOCK:                                         # one job at a time works on the files of a run
        before = job["state"]
        if before == "running" or FIXES.get(job_id, {}).get("state") == "running":
            return jsonify(error="Still working on this file."), 409
        job["state"] = "running"
        FIXES.pop(job_id, None)
    try:
        _apply(job_id, job, edits, data)
        if chosen not in (None, ""):
            (_folder(job_id) / LIMIT).unlink(missing_ok=True)
            if chosen != limit_for(rules)["seconds"]:
                (_folder(job_id) / LIMIT).write_text(f"{chosen:g}", encoding="utf-8")
        _score(job_id, fixed)
    except Exception:
        job["state"] = before
        raise
    return jsonify(ok=True)


def _apply(job_id, job, edits, data):
    pipeline.apply_edits(job["prep"], edits, _folder(job_id), LEARNED)
    settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
    was = {r["instance"]: r.get("position") or "" for r in job["prep"].rows}
    pipeline.apply_settings(job["prep"], {n: v for n, v in settings.items() if isinstance(v, dict)}, _folder(job_id))
    moved = {r["instance"]: r.get("position") or "" for r in job["prep"].rows if (r.get("position") or "") != was[r["instance"]]}
    saved = _folder(job_id) / CONSTRAINTS
    if moved and saved.is_file():                      # one answer per part: the newest counts in both places
        cons = constraints.load(saved, job["prep"].parts)
        for n, p in moved.items():
            row = cons["parts"].setdefault(n, {})
            row.pop("position", None)
            if p:
                row["position"] = {"locked": "fixed", "free": "movable"}[p]
        constraints.save(constraints.check(cons, job["prep"].parts), saved)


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
    other = _partner(job_id)
    build_pdf(s, saved.with_name(name), _finished(other["id"]) if other else None)
    return send_from_directory(saved.parent, name, as_attachment=True)


@app.get("/compare/<job_a>/<job_b>")
def compare(job_a, job_b):
    """Two scored versions side by side."""
    runs = [(j, _finished(j)) for j in (job_a, job_b)]
    if not all(s for _, s in runs):
        abort(404)
    reports = [json.loads((_folder(j) / s["files"]["score"]).read_text(encoding="utf-8")) for j, s in runs]
    return build_dashboard(*reports, *(f"/files/{j}/{quote(s['files']['viewer'])}" for j, s in runs))


@app.get("/constraints/<job_id>")
def constraints_page(job_id):
    if not (_folder(job_id) / "summary.json").is_file():
        abort(404)
    return render_template("constraints.html", job_id=job_id)


@app.route("/constraints/<job_id>/data", methods=["GET", "POST"])
def constraints_data(job_id):
    """What the designer knows about the parts (constraints.yaml of this run)."""
    folder = _folder(job_id)
    f = folder / "summary.json"
    s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    contacts = folder / f"{Path(s.get('input', '')).stem}_contacts.json"
    if s.get("status") != "done" or not contacts.is_file():
        abort(404)
    graph = json.loads(contacts.read_text(encoding="utf-8"))
    kind = {n["id"]: n["category"] for n in graph["nodes"]}
    known, near = [SimpleNamespace(name=n) for n in kind], {n: [] for n in kind}
    for e in graph["edges"]:
        near[e["a"]].append(e["b"])
        near[e["b"]].append(e["a"])
    saved = folder / CONSTRAINTS
    if request.method == "POST":
        try:
            cons = constraints.check(request.get_json(), known)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        with LOCK:
            if FIXES.get(job_id, {}).get("state") == "running":
                return jsonify(error="Auto-fix is still working on this file."), 409
            constraints.save(cons, saved)
            FIXES.pop(job_id, None)                    # the old result does not know them
        return jsonify(ok=True)
    try:
        cons, problem = constraints.load(saved, known) if saved.is_file() else constraints.check({}, known), ""
    except ValueError as e:
        cons, problem = constraints.check({}, known), str(e)
    rows = [{"name": n, "structure": kind[n] == "structure", "touches": [q for q in sorted(near[n]) if kind[q] != "fastener"],
             "screws": sum(kind[q] == "fastener" for q in near[n]) if n not in s["fixed"] else 0}
            for n in kind if kind[n] in ("component", "structure")]
    return jsonify(constraints=cons, problem=problem, parts=rows, names=sorted(kind), saved=saved.is_file())


@app.route("/fix/<job_id>", methods=["GET", "POST"])
def fix(job_id):
    """POST starts auto-fix in the background: try moving the parts that are in the way, make the moves that
    help and compare before and after. ?pick=F2 makes one fix of the last result. GET tells how far it is."""
    folder = _folder(job_id)
    if not (folder / "summary.json").is_file():
        abort(404)
    if request.method == "GET":
        return jsonify(_shown(FIXES.get(job_id, {"state": "none"})))
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") == "rejected" or "fixed" not in s:
        abort(404)
    pick = request.args.get("pick")
    if pick:
        last = folder / "autofix.json"
        listed = json.loads(last.read_text(encoding="utf-8")).get("fixes", []) if last.is_file() else []
        if pick not in {f["id"] for f in listed}:
            abort(404)
    with LOCK:
        if (JOBS.get(job_id) or {}).get("state") == "running":
            return jsonify(error="Still working on this file."), 409
        if FIXES.get(job_id, {}).get("state") == "running":
            return jsonify(_shown(FIXES[job_id])), 202
        now = FIXES[job_id] = {"state": "running", "message": "Comparing before and after" if pick else "Looking for safe changes"}
    threading.Thread(target=_fix, args=(job_id, folder, s, now, pick), daemon=True).start()
    return jsonify(_shown(now)), 202


def _shown(fix):
    return {k: v for k, v in fix.items() if k not in ("process", "stopped")}


def _kill(process):
    """End a program started here together with the ones it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.kill()


@app.post("/cancel/<job_id>")
def cancel_job(job_id):
    """Stop the analysis or the auto-fix of this run."""
    _folder(job_id)
    with LOCK:
        job, fix = JOBS.get(job_id) or {}, FIXES.get(job_id, {})
        if job.get("state") == "running" and job.get("stop"):
            job["stop"].set()
            job["message"] = "Stopping"
        elif fix.get("state") == "running":
            fix.update(stopped=True, message="Stopping")
            if fix.get("process") and fix["process"].poll() is None:
                _kill(fix["process"])
        else:
            return jsonify(error="Nothing is running"), 409
    return jsonify(ok=True)


def _fix(job_id, folder, s, now, pick=None):
    fixes = folder / "autofix.json"
    common = [folder / s["input"], "--bom", folder / s["files"]["bom"], "--fixed", s["fixed"][0]]
    limit = s.get("time_limit") or {}
    if limit:
        common += ["--time-limit", limit["product_type"] or limit["seconds"]]
    if (folder / SERVICE).is_file():
        common += ["--service", folder / SERVICE]
    rules_of_part = ["--constraints", folder / CONSTRAINTS] if (folder / CONSTRAINTS).is_file() else []
    work = [("Comparing before and after", ["core.applyfix", *common, "--fixes", fixes, "--out", folder / "fix", *(["--pick", pick] if pick else [])])]
    if not pick:
        work.insert(0, ("Looking for safe changes", ["core.autofix", *common, *rules_of_part, "--out", fixes]))
    try:
        for message, cmd in work:
            with LOCK:
                if not now.get("stopped"):
                    now["message"] = message
                    now["process"] = p = subprocess.Popen([sys.executable, "-m", *map(str, cmd)], cwd=ROOT, stdout=subprocess.DEVNULL,
                                                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            err = "" if now.get("stopped") else p.communicate(timeout=FIX_TIMEOUT)[1]
            if now.get("stopped"):
                FIXES.pop(job_id, None)
                return
            if p.returncode:
                last = (err.strip().splitlines() or ["it failed"])[-1]
                now.update(error=last, state="error")
                return
        now.update(url=f"/files/{job_id}/fix/dashboard.html", state="done")
    except subprocess.TimeoutExpired:
        _kill(p)
        now.update(error=f"it took too long (more than {FIX_TIMEOUT // 60} minutes) and was stopped", state="error")
    except Exception as e:
        traceback.print_exc()
        now.update(error=str(e) or type(e).__name__, state="error")


# ---------------------------------------------------------------- saved results
def _runs():
    """The folders this page made. Folders with other names belong to the user."""
    return [d for d in RUNS.iterdir() if d.is_dir() and re.fullmatch(r"[0-9a-f]{10}", d.name)]


def tidy():
    """Remove uploads that never got a result and temporary files of a program that was closed. Results are never removed."""
    old = time.time() - UNFINISHED_DAYS * 86400
    left = [d for d in _runs() if not (d / "summary.json").exists() and d.name not in JOBS]
    for d in left + [d for d in Path(tempfile.gettempdir()).glob("servicescope_*") if d.is_dir()]:
        try:
            if d.stat().st_mtime < old:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            continue


@app.get("/results")
def results():
    rows = []
    for d in _runs():
        f = d / "summary.json"
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        score = (s.get("product") or {}).get("final_score")
        rows.append({"id": d.name, "name": s.get("input", "?"), "score": "none" if score is None else score, "at": f.stat().st_mtime,
                     "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)),
                     "mb": round(sum(x.stat().st_size for x in d.rglob("*") if x.is_file()) / 2 ** 20, 1)})
    return render_template("results.html", rows=sorted(rows, key=lambda r: -r["at"]), total=round(sum(r["mb"] for r in rows), 1))


@app.post("/delete/<job_id>")
def delete(job_id):
    folder = _folder(job_id)
    with LOCK:
        if "running" in ((JOBS.get(job_id) or {}).get("state"), FIXES.get(job_id, {}).get("state")):
            return jsonify(error="Still working on this file. Cancel it first."), 409
        if not folder.is_dir():
            abort(404)
        try:
            shutil.rmtree(folder)
        except OSError as e:
            return jsonify(error=f"A file of this result is open in another program: {e.filename}"), 409
        JOBS.pop(job_id, None)
        FIXES.pop(job_id, None)
    return jsonify(ok=True)


# ---------------------------------------------------------------- limits
STATES = [                                             # (result, state, what that means). "Validated by trial" needs trials
    ("Which parts block which", "Checked on geometry", "Right on the test appliance, whose answer is known. On downloaded models only the result was looked through"),
    ("Removal order", "Checked on geometry", "Every step is free of collisions in the model. A person may choose another order"),
    ("Room for tool and hand", "Checked on geometry", "Measured in the model with assumed sizes of screwdriver and hand"),
    ("Type of each part", "Checked on geometry", "Compared with the parts lists of four small products, all names hidden. Nobody has labelled the large models yet"),
    ("Removal time", "Implemented", "Sum of published task times and team assumptions. No repair was timed"),
    ("Score and weights", "Implemented", "The weights are the team's choice. No expert has rated a product"),
    ("Safety PASS or FAIL", "Implemented", "One rule of the team for lithium batteries that are still connected. It is no safety certificate"),
    ("Battery replaceable by the user", "Implemented", "Design pre-check after Article 11 of Regulation (EU) 2023/1542, not a compliance test. What the file does not show is unknown"),
    ("Effect of the assumptions", "Implemented", "Every number changed by 50%, one at a time. Two wrong numbers together are not tried"),
    ("Names suggested online", "Implemented", "Never run on the real service, so nothing is claimed. A suggestion counts only after a person confirmed it"),
    ("Suggested changes", "Checked on geometry", "Collisions, support, screws, walls and removal are checked again. Nothing was built"),
    ("EU view", "Implemented", "Aligned with one point of Regulation (EU) 2023/1669. It is no certificate"),
]


@app.get("/limits")
def limits_page():
    return render_template("limits.html", states=STATES, limits=LIMITS["parts"])


# ---------------------------------------------------------------- validation
FORMS = {
    "rate": ("Rating", "How easy is it to remove and replace each component in the field with ordinary tools? 1 = very hard, 10 = very easy."),
    "observe": ("Blocking parts", "Look at the real product, a printed mock-up or the 3D model. Tick every part that has to come off first, screws included."),
    "checklist": ("Checklist", "Count by hand what has to be done to get each component out. This is the simple method the tool must beat."),
    "time": ("Timing", "Mark the start of the removal, then the end of every step. Stop when the component is out."),
}


def _study(sid):
    if not re.fullmatch(r"[0-9a-f]{10}", sid) or not (STUDIES / sid / "predictions.json").is_file():
        abort(404)
    return STUDIES / sid


@app.route("/study", methods=["GET", "POST"])
def studies():
    """POST freezes the predictions of one result ("job") or of several products ("jobs"), each with the version it is compared with."""
    if request.method == "POST":
        sent = request.get_json(silent=True) or {}
        runs, products, jobs = {}, {}, sent.get("jobs") if isinstance(sent.get("jobs"), list) else [sent.get("job", "")]
        chosen = [(str(j), _partner(str(j))) for j in jobs]
        older = {p["id"] for _, p in chosen if p}
        for job, partner in chosen:
            if not _finished(job):
                return jsonify(error="There is no score to test"), 404
            if (JOBS.get(job) or {}).get("state", "done") != "done":
                return jsonify(error="The part list was changed. Calculate the score first"), 409
            if job in older:                            # it comes in with its newer version
                continue
            number = max(products.values(), default=0) + 1
            for j in ([partner["id"]] if partner else []) + [job]:
                if _folder(j) in runs.values() or len(runs) >= len(study.LABELS):
                    return jsonify(error="One result was chosen twice, or there are too many"), 400
                label = study.LABELS[len(runs)]
                runs[label], products[label] = _folder(j), number
        if not runs:
            return jsonify(error="Choose at least one result"), 400
        sid = uuid.uuid4().hex[:10]
        try:
            study.freeze(runs, STUDIES / sid, products)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(url=f"/study/{sid}")
    found = []
    for f in STUDIES.glob("*/predictions.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            found.append({"id": f.parent.name, "at": d["frozen_at"].replace("T", " ").replace("+00:00", " UTC"),
                          "name": ", ".join(v["step_file"] for v in d["versions"].values())})
        except (ValueError, KeyError):
            continue
    done = [(d.name, s) for d in _runs() if (s := _finished(d.name))]
    done = [{"id": i, "name": s["input"], "score": s["product"]["final_score"], "partner": (_partner(i) or {}).get("name"), "at": (RUNS / i / "summary.json").stat().st_mtime}
            for i, s in done]
    return render_template("study.html", studies=sorted(found, key=lambda s: s["at"], reverse=True), done=sorted(done, key=lambda r: -r["at"])[:30])


@app.get("/study/<sid>")
def study_page(sid):
    folder = _study(sid)
    try:
        d, rep, claims, notes = study.analyse(folder)
    except ValueError as e:
        return render_template("study.html", problem=str(e))
    return render_template("study.html", id=sid, d=d, claims=claims, notes=notes, lines=[alike_line(rep["alike"]), *figure_lines(rep.get("figures") or {})], baselines=rep.get("baselines"),
                           files=[f for f in study.FILES.values() if (folder / f).is_file()])


@app.get("/study/<sid>/<mode>")
def study_form(sid, mode):
    _study(sid)
    if mode == "form":                                 # only names: nobody may see a prediction before answering
        d = json.loads((_study(sid) / "predictions.json").read_text(encoding="utf-8"))
        return jsonify(versions={k: {"step_file": v["step_file"], "components": sorted(v["components"]), "parts": v["parts"]}
                                 for k, v in d["versions"].items()})
    if mode not in FORMS:
        abort(404)
    return render_template("study_form.html", id=sid, mode=mode, title=FORMS[mode][0], intro=FORMS[mode][1])


@app.get("/study/<sid>/view/<label>")
def study_view(sid, label):
    return send_from_directory(_study(sid), f"view_{label}.html")


@app.post("/study/<sid>/rows/<kind>")
def study_rows(sid, kind):
    folder = _study(sid)
    try:
        with LOCK:
            study.add(folder, kind, request.get_json(silent=True))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except PermissionError:
        return jsonify(error=f"{study.FILES[kind]} is open in another program. Close it and save again"), 409
    return jsonify(ok=True)


@app.get("/study/<sid>/files/<name>")
def study_files(sid, name):
    if name != "predictions.json" and name not in study.FILES.values():
        abort(404)
    return send_from_directory(_study(sid), name, as_attachment=True)


if __name__ == "__main__":
    import socket
    import webbrowser
    page = "http://127.0.0.1:5000"
    with socket.socket() as s:                         # a second start would silently serve nothing
        if s.connect_ex(("127.0.0.1", 5000)) == 0:
            sys.exit(f"Port 5000 is in use. ServiceScope may already be running: open {page}")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)          # the window shows problems only
    tidy()
    if "--open" in sys.argv:
        threading.Timer(1.5, webbrowser.open, [page]).start()
    print(f"ServiceScope is running at {page} (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
