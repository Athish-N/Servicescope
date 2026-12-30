"""Running the tool every day: clear errors, cancel, limits and cleaning up."""
import io
import os
import threading
import time

import pytest

import app as web
from conftest import ROOT
from core import cancel
from core.pipeline import run_pipeline
from test_web_and_ai import client, upload, wait            # noqa: F401 (client is a fixture)

STEP, BOM = "assemblies/output/appliance_revA.step", "assemblies/output/bom_revA.csv"


def send(client, step=b"", name="a.step", **files):
    data = {"step": (io.BytesIO(step), name), **{k: (io.BytesIO(v), k + ".csv") for k, v in files.items()}}
    return client.post("/run", data=data, content_type="multipart/form-data")


# ---------------------------------------------------------------- errors and limits
def test_wrong_files_are_refused_at_once_and_leave_nothing_behind(client):
    good = (ROOT / STEP).read_bytes()
    for r, says in ((send(client), "empty"), (send(client, b"solid cube"), "STEP header"), (send(client, b"x", "a.sldasm"), "STEP file"),
                    (send(client, good, bom=b"x" * (web.MAX_LIST_MB * 1024 * 1024 + 1)), "larger than"),
                    (send(client, good, bom=b"PK\x03\x04rest"), "CSV")):
        assert r.status_code == 400 and says in r.text, says
    assert not [f for f in web.RUNS.iterdir() if f.is_dir()]


def test_file_that_is_too_large(client, monkeypatch):
    monkeypatch.setitem(web.app.config, "MAX_CONTENT_LENGTH", 1000)
    r = send(client, b"ISO-10303-21;" + b" " * 5000)
    assert r.status_code == 413 and "too large" in r.text and "Analyse" in r.text


def test_full_disk_is_said_before_the_upload_is_kept(client, monkeypatch):
    monkeypatch.setattr(web.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    r = send(client, (ROOT / STEP).read_bytes())
    assert r.status_code == 507 and "disk" in r.text


def test_unknown_page_says_so_in_words(client):
    r = client.get("/job/0000000000")
    assert r.status_code == 404 and "not here" in r.text
    r = client.get("/parts/0000000000")
    assert r.status_code == 404 and "error" in r.get_json()


# ---------------------------------------------------------------- cancel
def test_check_stops_only_the_thread_that_was_cancelled():
    stop = threading.Event()
    with cancel.allow(stop):
        cancel.check()
        stop.set()
        with pytest.raises(cancel.Cancelled):
            cancel.check()
    cancel.check()


def test_analysis_stops_when_cancelled(tmp_path):
    stop, seen = threading.Event(), []

    def progress(stage, pct, msg):
        seen.append(stage)
        if stage == "removal":
            stop.set()
    with pytest.raises(cancel.Cancelled), cancel.allow(stop):
        run_pipeline(ROOT / STEP, tmp_path / "r", ROOT / BOM, progress=progress)
    assert seen[-1] == "removal" and not (tmp_path / "r" / "summary.json").exists()


def test_cancel_an_upload(client, monkeypatch):
    real, reached, go = web.pipeline.prepare, threading.Event(), threading.Event()

    def slow(*a, **k):
        reached.set()
        go.wait(20)
        return real(*a, **k)
    monkeypatch.setattr(web.pipeline, "prepare", slow)
    job = upload(client, STEP, BOM)
    assert reached.wait(20)
    assert client.post(f"/cancel/{job}").status_code == 200
    assert client.get(f"/status/{job}").get_json()["message"] == "Stopping"
    go.set()
    s = wait(client, job)
    assert s["state"] == "error" and "cancelled" in s["error"].lower()
    assert client.post(f"/cancel/{job}").status_code == 409                    # nothing is running any more
    assert not (web.RUNS / job).exists()


def test_cancelled_rescore_keeps_the_old_result(client, monkeypatch):
    job = upload(client, STEP, BOM)
    before = wait(client, job)["summary"]
    real, reached, go = web.pipeline.analyse, threading.Event(), threading.Event()

    def slow(*a, **k):
        reached.set()
        go.wait(20)
        return real(*a, **k)
    monkeypatch.setattr(web.pipeline, "analyse", slow)
    client.post(f"/confirm/{job}", json={"types": {"FAN": "other"}})
    assert reached.wait(20)
    client.post(f"/cancel/{job}")
    go.set()
    s = wait(client, job)
    assert s["state"] == "review"                                              # back to the part list, nothing is lost
    assert web._finished(job)["product"] == before["product"]


def test_cancel_auto_fix(client, monkeypatch):
    job = upload(client, STEP, BOM)
    wait(client, job)
    client.post(f"/fix/{job}")
    for _ in range(100):
        if web.FIXES[job].get("process"):
            break
        time.sleep(0.05)
    p = web.FIXES[job]["process"]
    assert client.post(f"/cancel/{job}").status_code == 200
    p.wait(20)
    for _ in range(100):
        s = client.get(f"/fix/{job}").get_json()
        if s["state"] != "running":
            break
        time.sleep(0.05)
    assert s["state"] == "none" and "process" not in s


def test_auto_fix_that_takes_too_long_is_really_ended(client, monkeypatch):
    job, started, real = upload(client, STEP, BOM), [], web.subprocess.Popen
    wait(client, job)
    monkeypatch.setattr(web, "FIX_TIMEOUT", 0.5)
    monkeypatch.setattr(web.subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    client.post(f"/fix/{job}")
    for _ in range(200):
        s = client.get(f"/fix/{job}").get_json()
        if s["state"] != "running":
            break
        time.sleep(0.05)
    assert "too long" in s["error"]
    assert started[0].wait(10) is not None                                     # raises when it still runs


def test_one_analysis_at_a_time(client, monkeypatch):
    real, now, most = web.pipeline.prepare, [], []

    def watched(*a, **k):
        now.append(1)
        most.append(len(now))
        time.sleep(0.3)
        try:
            return real(*a, **k)
        finally:
            now.pop()
    monkeypatch.setattr(web.pipeline, "prepare", watched)
    jobs = [upload(client, STEP, BOM) for _ in range(3)]
    for _ in range(20):
        said = client.get(f"/status/{jobs[-1]}").get_json()["message"]
        if "Waiting" in said:
            break
        time.sleep(0.02)
    assert "Waiting" in said
    assert all(wait(client, j)["state"] == "done" for j in jobs) and max(most) == 1


# ---------------------------------------------------------------- cleaning up
def test_only_unfinished_uploads_are_removed_by_themselves(client):
    old = time.time() - 3 * 86400
    for name, done, age in (("a" * 10, False, old), ("b" * 10, True, old), ("c" * 10, False, time.time()), ("my_own_folder", False, old)):
        d = web.RUNS / name
        d.mkdir()
        (d / "x.step").write_text("x")
        if done:
            (d / "summary.json").write_text("{}")
        for f in [*d.iterdir(), d]:
            os.utime(f, (age, age))
    web.tidy()
    assert sorted(d.name for d in web.RUNS.iterdir() if d.is_dir()) == ["b" * 10, "c" * 10, "my_own_folder"]


def test_saved_results_can_be_deleted_by_the_user(client, monkeypatch):
    job = upload(client, STEP, BOM)
    wait(client, job)
    assert "appliance_revA.step" in client.get("/results").text
    monkeypatch.setitem(web.JOBS[job], "state", "running")
    assert client.post(f"/delete/{job}").status_code == 409                    # not while it is being worked on
    monkeypatch.setitem(web.JOBS[job], "state", "done")
    assert client.post(f"/delete/{job}").status_code == 200
    assert not (web.RUNS / job).exists() and client.get(f"/job/{job}").status_code == 404
    assert client.post("/delete/my_own_folder").status_code == 404
