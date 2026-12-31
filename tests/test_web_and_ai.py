"""The web page flow, and the AI request against a local stand-in for the API."""
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import app as web
from conftest import ROOT
from core import ai_classify


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS", tmp_path)
    monkeypatch.setattr(web, "LEARNED", tmp_path / "learned_parts.json")     # never touch the real one
    return web.app.test_client()


def wait(client, job):
    for _ in range(600):
        s = client.get(f"/status/{job}").get_json()
        if s["state"] != "running":
            return s
        time.sleep(0.1)
    raise AssertionError("timed out")


def upload(client, step, bom=None, **form):
    data = {"step": (open(ROOT / step, "rb"), step.split("/")[-1]), **form}
    if bom:
        data["bom"] = (open(ROOT / bom, "rb"), "bom.csv")
    return client.post("/run", data=data, content_type="multipart/form-data").location.split("/")[-1]


def test_review_then_score(client):
    job = upload(client, "assemblies/output/appliance_revA.step")
    s = wait(client, job)
    if s["state"] == "done":                     # nothing was unclear: the list can still be edited
        assert s["editable"]
    lines = client.get(f"/parts/{job}").get_json()["lines"]
    assert sum(len(l["parts"]) for l in lines) == 41
    r = client.post(f"/confirm/{job}", json={"types": {"SWITCH": "other", "HARNESS": "structure"}, "fixed": "BASE"})
    assert r.status_code == 200
    names = {c["name"] for c in wait(client, job)["summary"]["components"]}
    assert "HARNESS" not in names and "SWITCH" not in names and "FAN" in names


def test_supplied_bom_goes_straight_to_the_score(client):
    s = wait(client, upload(client, "assemblies/output/appliance_revB.step", "assemblies/output/bom_revB.csv"))
    assert s["state"] == "done" and s["summary"]["confidence"]["level"] == "High"


def test_two_versions_are_compared(client):
    out = "assemblies/output/"
    a = upload(client, out + "appliance_revA.step", out + "bom_revA.csv")
    assert wait(client, a)["partner"] is None
    b = upload(client, out + "appliance_revB.step", out + "bom_revB.csv", against=a)
    assert wait(client, b)["partner"] == {"id": a, "name": "appliance_revA.step", "score": pytest.approx(68.0)}
    page = client.get(f"/compare/{a}/{b}")
    assert page.status_code == 200 and "68.0" in page.text and "82.5" in page.text
    assert client.get(f"/compare/{a}/0000000000").status_code == 404


def test_service_records_change_the_repair_time(client):
    out = "assemblies/output/"
    rows = b"part,minutes\nFAN,20\nFAN,21\nFAN,25\nPCB,3\n"
    s = wait(client, upload(client, out + "appliance_revB.step", out + "bom_revB.csv",
                            service=(io.BytesIO(rows), "records.csv")))["summary"]
    parts = {c["name"]: c for c in s["components"]}
    assert parts["FAN"]["minutes"] == 21                       # median of three records
    assert parts["PCB"]["minutes"] != 3                        # one record is not enough
    assert any("service records" in r for r in s["confidence"]["reasons"])


def auto_fix(client, job):
    """Starts auto-fix as the button does and waits for its page."""
    r = client.post(f"/fix/{job}")
    assert r.status_code == 202, r.text
    for _ in range(1800):
        s = client.get(f"/fix/{job}").get_json()
        if s["state"] != "running":
            break
        time.sleep(0.1)
    assert s["state"] == "done", s
    return client.get(s["url"])


def test_auto_fix_improves_revision_a(client):
    job = upload(client, "assemblies/output/appliance_revA.step", "assemblies/output/bom_revA.csv")
    wait(client, job)
    page = auto_fix(client, job)
    assert page.status_code == 200 and "Reachable with these moves" in page.text
    fixes = json.loads((web.RUNS / job / "autofix.json").read_text(encoding="utf-8"))
    after = json.loads((web.RUNS / job / "fix/after/summary.json").read_text(encoding="utf-8"))
    assert fixes["reachable"] > fixes["score"] == pytest.approx(68.0)
    assert after["product"]["final_score"] == pytest.approx(fixes["reachable"], abs=0.2)


def test_auto_fix_page_explains_when_nothing_can_move(client):
    job = upload(client, "assemblies/output/appliance_revB.step", "assemblies/output/bom_revB.csv")
    wait(client, job)
    page = auto_fix(client, job)
    assert page.status_code == 200 and "No safe move" in page.text and "would no longer hold BATTERY" in page.text


def test_repair_and_position_are_set_on_the_page(client):
    job = upload(client, "assemblies/output/appliance_revA.step", "assemblies/output/bom_revA.csv")
    wait(client, job)
    shown = {c["name"]: c for c in client.get(f"/parts/{job}").get_json()["settings"]}
    assert shown["BATTERY"]["assumed"] == "often" and shown["USB_PORT"]["locked"] and not shown["PCB"]["locked"]
    client.post(f"/confirm/{job}", json={"types": {}, "settings": {"BATTERY": {"repair": "rarely", "position": "locked", "keep_near": ["FAN", "NOPE"]},
                                                                  "FAN": {"repair": "rarely"}, "SWITCH": {"repair": "rarely"}, "PCB": 5}})
    s = wait(client, job)["summary"]
    assert s["product"]["final_score"] == pytest.approx(75.0)          # all equal: the plain average
    shown = {c["name"]: c for c in client.get(f"/parts/{job}").get_json()["settings"]}
    assert (shown["BATTERY"]["position"], shown["BATTERY"]["keep_near"], shown["BATTERY"]["assumed"]) == ("locked", ["FAN"], "often")


def test_bad_input(client):
    import io
    r = client.post("/run", data={"step": (io.BytesIO(b"x"), "a.stl")}, content_type="multipart/form-data")
    assert r.status_code == 400
    r = client.post("/run", data={"step": (io.BytesIO(b"PK123"), "a.step")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "ZIP" in r.text                # refused at once, on the upload page
    assert client.get("/files/%2e%2e/app.py").status_code == 404
    assert client.get("/job/0123456789").status_code == 404


@pytest.fixture
def fake_api(monkeypatch):
    """A local server that answers like the Messages API and records the request."""
    seen, reply = {}, {"status": 200}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.update(body=body, headers=dict(self.headers), path=self.path)
            text = json.dumps({"groups": [{"group": "G1", "category": "structure", "label": "housing",
                                           "fastener_type": "", "fastener_size": "", "drive": "", "material": "",
                                           "confidence": 0.9, "reason": "largest part"}]})
            out = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                   "content": [{"type": "text", "text": text}], "stop_reason": reply.get("stop", "end_turn"),
                   "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
            if reply["status"] != 200:
                out = {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}
            raw = json.dumps(out).encode()
            self.send_response(reply["status"])
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    yield seen, reply
    srv.shutdown()


def test_ai_request_and_reply(fake_api):
    seen, _ = fake_api
    groups = ai_classify.parse_response(ai_classify.call_claude("system text", "user text"))
    assert groups["G1"]["category"] == "structure"
    b = seen["body"]
    assert b["model"] == "claude-opus-5-6" and b["fallbacks"] == "default"
    assert b["output_config"]["effort"] == "medium" and b["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("change", [{"status": 401}, {"stop": "refusal"}])
def test_ai_failure_is_reported_not_raised_raw(fake_api, change):
    fake_api[1].update(change)
    with pytest.raises(ai_classify.AIError):
        ai_classify.call_claude("s", "u")


def test_page_falls_back_to_rules_when_ai_fails(client, fake_api):
    fake_api[1]["status"] = 401
    job = upload(client, "assemblies/output/appliance_revA.step", ai="1")
    s = wait(client, job)
    assert s["state"] in ("review", "done")


def test_corrections_are_remembered_and_the_report_is_a_pdf(client):
    first = upload(client, "assemblies/output/appliance_revA.step")
    wait(client, first)
    client.post(f"/confirm/{first}", json={"types": {"HARNESS_CLIP_1": "clip", "HARNESS": "structure"}, "fixed": "BASE"})
    assert wait(client, first)["state"] == "done"
    pdf = client.get(f"/report/{first}")
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF" and len(pdf.data) > 5000
    assert len(json.loads(web.LEARNED.read_text(encoding="utf-8"))) == 2
    again = upload(client, "assemblies/output/appliance_revA.step")
    wait(client, again)
    line = next(l for l in client.get(f"/parts/{again}").get_json()["lines"] if "HARNESS" in l["parts"])
    assert line["type"] == "structure" and "you said so" in line["reason"]


def test_constraints_are_edited_on_the_page_and_decide_the_verdict(client):
    job = upload(client, "assemblies/output/appliance_revB.step", "assemblies/output/bom_revB.csv")
    wait(client, job)
    assert client.get(f"/constraints/{job}").status_code == 200
    d = client.get(f"/constraints/{job}/data").get_json()
    assert d["constraints"]["parts"] == {} and "BASE" in next(p for p in d["parts"] if p["name"] == "BATTERY")["touches"]
    bad = client.post(f"/constraints/{job}/data", json={"parts": {"NOPE": {"position": "fixed"}}})
    assert bad.status_code == 400 and "NOPE" in bad.get_json()["error"]
    ok = {"parts": {"COVER": {"min_screws": 4, "opening": "no"}, "BASE": {"opening": "no"}}, "complete": ["thermal"],
          "approved": [{"fix": "fewer_screws", "part": "COVER", "topics": ["heat", "electrical", "cost", "manufacture"], "by": "test"}]}
    assert client.post(f"/constraints/{job}/data", json=ok).status_code == 200
    assert client.get(f"/constraints/{job}/data").get_json()["constraints"]["parts"]["COVER"]["min_screws"] == 4
    page = auto_fix(client, job)
    assert "Feasible with modifications" in page.text and "Fewer screws" in page.text
    fix = next(f for f in json.loads((web.RUNS / job / "autofix.json").read_text(encoding="utf-8"))["fixes"] if f["type"] == "fewer_screws")
    assert client.post(f"/fix/{job}?pick=F99").status_code == 404
    assert client.post(f"/fix/{job}?pick={fix['id']}").status_code == 202
    for _ in range(600):
        s = client.get(f"/fix/{job}").get_json()
        if s["state"] != "running":
            break
        time.sleep(0.1)
    assert s["state"] == "done" and "change_list.csv" in client.get(s["url"]).text
