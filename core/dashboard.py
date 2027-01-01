"""
ServiceScope step 13 - design-revision comparison dashboard.

One self-contained HTML page (no internet needed) that compares two score reports:
product / subsystem / component scores, how each criterion moved, what changed and why,
the recommendations, and the evidence trail (STEP hash, rule version, BOM line, bounds).

Run from the servicescope folder:
  python -m core.dashboard assemblies/output/score_revA.json assemblies/output/score_revB.json ^
      --viewer-a viewer_revA.html --viewer-b viewer_revB.html ^
      --out assemblies/output/dashboard_AB.html
(--viewer-a/-b are file names next to the dashboard; they become buttons.)
"""
import argparse
import json
from html import escape
from pathlib import Path

from core.compare import compare, label as name_of
from core.scoring import rated
from core.sensitivity import winner, winner_text

CSS = """
:root{--bg:#f6f8fa;--card:#fff;--line:#d8dee4;--text:#1f2328;--mute:#656d76;--good:#1a7f37;--bad:#cf222e;--blue:#0969da}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--text:#e6edf3;--mute:#8b949e;--good:#3fb950;--bad:#f85149;--blue:#58a6ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",Arial,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:24px 16px}h1{font-size:22px;margin:0}h2{font-size:15px;margin:28px 0 10px;text-transform:uppercase;letter-spacing:.05em;color:var(--mute)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:12px}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
.big{font-size:34px;font-weight:650;line-height:1.1}.mute{color:var(--mute)}.good{color:var(--good)}.bad{color:var(--bad)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:600;font-size:12px}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;position:relative}.bar i{display:block;height:100%;background:var(--blue)}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:var(--line)}
.pill.gate{background:var(--bad);color:#fff}
a.btn{display:inline-block;margin:6px 8px 0 0;padding:6px 12px;border:1px solid var(--blue);border-radius:6px;color:var(--blue);text-decoration:none}
code{font-family:Consolas,monospace;font-size:12px;color:var(--blue)}details{margin:6px 0}summary{cursor:pointer}
.two{display:grid;gap:12px;grid-template-columns:1fr 1fr}@media(max-width:800px){.two{grid-template-columns:1fr}}
.delta-bar{display:flex;align-items:center;gap:6px}.delta-bar .track{flex:1;height:8px;background:var(--line);border-radius:4px;position:relative}
.delta-bar .mid{position:absolute;left:50%;top:-2px;width:1px;height:12px;background:var(--mute)}
.delta-bar .fill{position:absolute;top:0;height:100%;border-radius:4px}
"""


def _sign(x):
    if x is None:
        return "n/a"
    return f"{x:+.1f}"


def _cls(x):
    if x is None:
        return "mute"
    return "good" if x > 0.05 else ("bad" if x < -0.05 else "mute")


def _tone(safety):
    return {"PASS": "good", "FAIL": "bad"}.get(safety, "mute")


def _show(x):
    return "n/a" if x is None else x


def _span(d, i):
    """Lowest and highest removal time of one version."""
    r = d["range_s"][i]
    return f"{r[0]:.0f} to {r[1]:.0f}" if r else _show(d["seconds"][i])


def _counts(a, b, n):
    """How much the component weighs in each product score."""
    x, y = (f'{(r["parts"][n].get("repair") or {}).get("weight", 1):g}x' for r in (a, b))
    return x if x == y else f"{x} &rarr; {y}"


def _delta_bar(d, scale=40.0):
    if d is None:
        return '<span class="mute">not comparable</span>'
    w = min(abs(d) / scale, 1.0) * 50
    color = "var(--good)" if d > 0 else "var(--bad)"
    left = 50 if d >= 0 else 50 - w
    return (f'<div class="delta-bar"><div class="track"><span class="mid"></span>'
            f'<span class="fill" style="left:{left}%;width:{w}%;background:{color}"></span></div>'
            f'<span class="{_cls(d)}" style="min-width:44px;text-align:right">{_sign(d)}</span></div>')


def page(title, body):
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
            f'<style>{CSS}</style></head><body>{body}</body></html>')


def fix_card(fixes, step_file=None, made=None, rebuilt=None):
    """What auto-fix found (core/autofix.py, core/fixes.py): the change made here, all others with their verdict, and
    what was refused. made: the fix picked from the list; None = the moves. rebuilt: score of the exported file."""
    from core.autofix import describe
    from core.fixes import TITLES
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    files = ('<p><a class="btn" href="{0}" download>Download the changed STEP file</a><a class="btn" href="change_list.csv" download>Change list</a>'
             '<a class="btn" href="fixed_design_bom.csv" download>New parts list</a></p>'
             '<p>This file is not ready to build. Do the checks above in CAD first, such as the mounting points.</p>')
    mark = {"change": "To do", "unknown": "Open", "ok": "Checked"}
    out = [f'<h2>{"Change made" if made else "Suggested moves"}</h2><div class="card">']
    if made:
        out.append(f'<p><b>{escape(made["summary"])}</b><br>{_verdict(made["verdict"])}</p><p>{_saved(made)}</p>'
                   + li(f'{mark[c["result"]]}: {escape(c["text"])}' for r in mark for c in made["checks"] if c["result"] == r)
                   + '<p>Drawings to change: ' + "; ".join(f'{escape(c["part"])} ({escape(c["change"])})' for c in made["change_list"]) + "</p>")
        if rebuilt is not None and made["score"][1] is not None and abs(rebuilt - made["score"][1]) > 0.3:
            out.append(f'<p class="bad">The exported file scores {rebuilt}, not {made["score"][1]} as expected. Do not use it before you know why.</p>')
        if step_file:
            out.append(files.format(escape(step_file)))
    elif fixes["moves"]:
        out.append(f'<p><b>Score now: {fixes["score"]}. Reachable with these moves: {fixes["reachable"]}.</b></p>')
        for m in fixes["moves"]:
            better = [f'{escape(n)} score {c["score"][0]} &rarr; {c["score"][1]}' for n, c in m["changes"].items()]
            out.append(f'<p>{escape(describe(m))}{"<br>" + _verdict(m["verdict"]) if m.get("verdict") else ""}</p>'
                       + li(better + [f"Check: {escape(c)}" for c in m["checks"]]))
        if step_file:
            out.append(files.format(escape(step_file)))
    else:
        out.append(f'<p><b>Score now: {_show(fixes["score"])}. No safe move improves it.</b></p>')
    out.append("</div>")
    listed = fixes.get("fixes") or []
    if listed:
        rows = "".join(f'<tr><td>{escape(TITLES[f["type"]])}</td><td>{escape(f["summary"])}<br>{_saved(f)}</td><td>{_verdict(f["verdict"])}</td>'
                       f'<td class="n">{f["saved_s"]:g} s</td><td class="n">{len(f["change_list"])}</td><td class="n">{_show(f["score"][0])} &rarr; {_show(f["score"][1])}</td>'
                       f'<td>{"shown above" if made and made["id"] == f["id"] else PICK.format(f["id"])}</td></tr>' for f in listed)
        out.append('<h2>All fixes</h2><div class="card"><p class="mute">Best first: time saved per drawing that has to change. Time saved is the average '
                   'over all components; parts repaired often count more. Each fix is judged alone.</p><div style="overflow-x:auto"><table><tr><th>Kind</th><th>Change</th><th>Verdict</th>'
                   '<th class="n">Saved</th><th class="n">Drawings</th><th class="n">Score</th><th></th></tr>' + rows + '</table></div><p id="pickmsg" class="bad" role="alert"></p></div>' + PICK_JS)
    out.append('<div class="card">')
    if fixes["refused"]:
        out.append('<details><summary>Why other parts stay where they are, and changes that do not work</summary>' + li(
            f'<b>{escape(r["part"])}</b>, {escape(TITLES[r.get("type", "move")].lower())}: {escape(r.get("verdict") or "")}. {escape(r["why"])}'
            for r in fixes["refused"]) + '</details>')
    if fixes["together"]:
        out.append('<details><summary>Kept together</summary>' + li(
            f'{escape(a)} and {escape(b)}: {escape(why)}' for a, b, why in fixes["together"]) + '</details>')
    out.append('<p class="mute">Checked from the shape: room, support, screws, thread length, wall thickness, screwdriver room, distance to fans, and your constraints. Not checked: strength, temperature, electrical function, cost and manufacturability. '
               'An engineer has to approve every change.</p></div>')
    return "".join(out)


PICK = '<a class="btn" style="margin:0" href="#" data-pick="{0}">Make this change</a>'
PICK_JS = """<script>
document.querySelectorAll('[data-pick]').forEach(b => b.onclick = async e => {
  e.preventDefault();
  const msg = document.getElementById('pickmsg'), id = location.pathname.split('/')[2];
  if (location.protocol === 'file:') { msg.textContent = 'Open this page from ServiceScope to do that, or run core.applyfix with --pick ' + b.dataset.pick; return; }
  msg.className = 'mute'; msg.textContent = 'Working';
  try {
    let r = await fetch('/fix/' + id + '?pick=' + b.dataset.pick, {method: 'POST'}), s = await r.json();
    while (s.state === 'running') { await new Promise(f => setTimeout(f, 700)); s = await (await fetch('/fix/' + id)).json(); }
    if (s.state === 'done') { scrollTo(0, 0); location.reload(); return; }
    throw new Error(s.error);
  } catch (x) { msg.className = 'bad'; msg.textContent = 'This did not work: ' + x.message; }
});
</script>"""


def _verdict(v):
    return f'<span class="{ {"Feasible": "good", "Feasible with modifications": "good", "Infeasible": "bad"}.get(v, "mute") }">{escape(v)}</span>'


def _saved(f):
    """Seconds before and after for the parts that change most, and the safety result."""
    top = sorted(f["seconds"].items(), key=lambda kv: -abs(kv[1][0] - kv[1][1]))[:3]
    text = ", ".join(f"{escape(n)} {a:.0f} &rarr; {b:.0f} s" for n, (a, b) in top)
    now = f["safety"][1]
    safe = "" if not now else ' <span class="good">Clears the safety FAIL</span>' if f["safety"] == ["FAIL", "PASS"] else \
        ' <span class="bad">Safety still FAIL</span>' if now == "FAIL" else ""
    return f'<span class="mute">{text}</span>{safe}'


def build_dashboard(a, b, viewer_a=None, viewer_b=None, intro=""):
    c = compare(a, b)
    ma, mb = a["meta"], b["meta"]
    out = []
    P = c["product"]
    a, b = rated(a), rated(b)
    out.append(f'<div class="wrap"><h1>ServiceScope - revision comparison</h1>'
               f'<div class="mute">{escape(str(c["a"]))} &rarr; {escape(str(c["b"]))} &nbsp;|&nbsp; '
               f'rules v{escape(str(c["rules_a"]))} / v{escape(str(c["rules_b"]))}</div>')
    if not c["same_rules"]:
        out.append('<div class="card bad"><b>Warning:</b> the two reports used different rule files, '
                   'so the scores are not comparable.</div>')
    elif c["time_limits"][0] != c["time_limits"][1]:
        out.append('<div class="card bad"><b>Warning:</b> the two versions were scored with different time limits, '
                   'so the scores are not comparable.</div>')
    btns = ""
    if viewer_a:
        btns += f'<a class="btn" href="{escape(viewer_a)}">Open 3D viewer: revision A</a>'
    if viewer_b:
        btns += f'<a class="btn" href="{escape(viewer_b)}">Open 3D viewer: revision B</a>'
    out.append(btns + intro)

    # product cards
    gate_a, gate_b = a["product"]["gate_triggered_on"], b["product"]["gate_triggered_on"]
    out.append('<h2>Product score</h2><div class="grid">')
    late = []
    for label, rep, gates in (("Revision A", a, gate_a), ("Revision B", b, gate_b)):
        p = rep["product"]
        g = f'<div class="{_tone(p.get("safety"))}">Safety {escape(p["safety"])}{": " + escape(", ".join(gates)) if gates else ""}</div>' if p.get("safety") else ""
        out.append(f'<div class="card"><div class="mute">{label}</div><div class="big">{_show(p["final_score"])}</div>'
                   f'<span class="pill">{escape(p["band"])}</span>{g}</div>')
    for label, rep in (("A", a), ("B", b)):
        p = rep["product"]
        late += [f'<p class="bad">Revision {label}: {escape(x)}</p>' for x in p.get("unreliable", [])]
        if p.get("service_depth"):
            late.append(f'<p>Revision {label}, service depth: ' + "; ".join(f'{escape(n)} {escape(rep["parts"][n]["service_depth"])}' for n in p["service_depth"]) + "</p>")
        if p.get("same_text"):
            late.append(f'<p class="mute">Revision {label}: {escape(p["same_text"])}</p>')
        if rep["product"].get("capped"):
            late.append(f'<p class="bad">Revision {label}: product score {escape(rep["product"]["capped"]["why"])}</p>')
    out.append(f'<div class="card"><div class="mute">Change</div><div class="big {_cls(P["delta"])}">{_sign(P["delta"])}</div>'
               f'<div class="mute">points out of 100</div></div></div>')
    out += late
    # does the better version stay better when the team's own weights and times are changed?
    w = winner(a, b) if c["same_rules"] else None
    if w:
        out.append(f'<p class="mute">{escape(winner_text(w))}</p>')

    # subsystems
    out.append('<h2>Subsystems</h2><div class="card"><table><tr><th>subsystem</th><th class="n">A</th>'
               '<th class="n">B</th><th style="width:34%">change</th></tr>')
    for s, d in c["subsystems"].items():
        out.append(f'<tr><td>{escape(s)}</td><td class="n">{_show(d["a"])}</td><td class="n">{_show(d["b"])}</td>'
                   f'<td>{_delta_bar(d["delta"])}</td></tr>')
    out.append('</table></div>')

    # components
    out.append('<h2>Components</h2><div class="card"><table><tr><th>component</th><th class="n">A</th>'
               '<th class="n">B</th><th style="width:22%">change</th><th class="n">steps</th>'
               '<th class="n">removal time (s)</th><th class="n">counts</th><th>safety</th></tr>')
    for n, d in c["parts"].items():
        gate = " &rarr; ".join(f'<span class="{_tone(s)}">{escape(s)}</span>' if s else "&mdash;" for s in d["safety"])
        out.append(f'<tr><td>{escape(n)}</td><td class="n">{_show(d["a"])}</td><td class="n">{_show(d["b"])}</td>'
                   f'<td>{_delta_bar(d["delta"])}</td><td class="n">{_show(d["steps"][0])} &rarr; {_show(d["steps"][1])}</td>'
                   f'<td class="n">{_span(d, 0)} &rarr; {_span(d, 1)}</td><td class="n">{_counts(a, b, n)}</td><td>{gate}</td></tr>')
    out.append('</table>')
    for key, label in (("only_in_a", "A"), ("only_in_b", "B")):
        if c[key]:
            out.append(f'<p>Only in revision {label}, so not compared, but part of its product score: '
                       f'{escape(", ".join(c[key]))}</p>')
    out.append('</div>')

    # criteria that moved
    moved = {n: d for n, d in c["parts"].items() if any(abs(v) > 0.05 for v in d["criteria_delta"].values())}
    if moved:
        out.append('<h2>Which criteria moved</h2><div class="two">')
        for n, d in moved.items():
            rows = "".join(
                f'<tr><td>{escape(name_of(k))}</td><td>{_delta_bar(v, 100)}</td></tr>'
                for k, v in d["criteria_delta"].items() if abs(v) > 0.05)
            out.append(f'<div class="card"><b>{escape(n)}</b><table>{rows}</table></div>')
        out.append('</div>')

    # evidence
    out.append('<h2>Evidence: what changed and why</h2>')
    any_why = False
    for n, d in c["parts"].items():
        if d["why_changed"]:
            any_why = True
            items = "".join(f"<li>{escape(x)}</li>" for x in d["why_changed"])
            out.append(f'<div class="card"><b>{escape(n)}</b><ul>{items}</ul></div>')
    if not any_why:
        out.append('<div class="card mute">No reason text changed between the two revisions.</div>')

    # recommendations
    out.append('<h2>Recommended improvements</h2><div class="two">')
    for label, rep in (("Revision A", a), ("Revision B", b)):
        body = ""
        for n, p in rep["parts"].items():
            if p["recommendations"]:
                body += f'<details><summary>{escape(n)} ({len(p["recommendations"])})</summary><ul>' + \
                        "".join(f"<li>{escape(r)}</li>" for r in p["recommendations"]) + "</ul></details>"
        out.append(f'<div class="card"><b>{label}</b>{body or "<div class=mute>none</div>"}</div>')
    out.append('</div>')

    # traceability
    out.append('<h2>Traceability</h2><div class="card"><table><tr><th></th><th>Revision A</th><th>Revision B</th></tr>')
    for k, lab in (("step_file", "STEP file"), ("step_sha256", "STEP sha256 (12)"), ("bom_file", "BOM file"),
                   ("rules_file", "rules file"), ("rules_sha256", "rules sha256 (12)"),
                   ("rule_version", "rule version"), ("generated", "generated")):
        va, vb = (str(m.get(k, "-"))[:12 if "sha256" in k else None] for m in (ma, mb))
        out.append(f'<tr><td>{lab}</td><td><code>{escape(va)}</code></td><td><code>{escape(vb)}</code></td></tr>')
    out.append('</table>')
    out.append('<details><summary>Per-part evidence (BOM line, geometry bounds, service record)</summary><table>'
               '<tr><th>part</th><th>BOM line (A / B)</th><th>bounds A (mm)</th><th>bounds B (mm)</th>'
               '<th>service record</th></tr>')
    for n in c["parts"]:
        ta, tb = a["parts"][n]["trace"], b["parts"][n]["trace"]
        sr = ta.get("service_record") or tb.get("service_record")
        out.append(f'<tr><td>{escape(n)}</td><td>{escape(str(ta.get("bom_line")))} / {escape(str(tb.get("bom_line")))}</td>'
                   f'<td><code>{escape(json.dumps(ta.get("geometry_bounds_mm")))}</code></td>'
                   f'<td><code>{escape(json.dumps(tb.get("geometry_bounds_mm")))}</code></td>'
                   f'<td>{escape(json.dumps(sr)) if sr else "none"}</td></tr>')
    out.append('</table></details></div>')
    out.append('<p class="mute">Scores come from rule-based criteria with a deterministic safety gate. '
               'They support engineering judgement and do not replace a formal design review.</p></div>')

    return page("ServiceScope revision comparison", "".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Revision comparison dashboard")
    ap.add_argument("report_a")
    ap.add_argument("report_b")
    ap.add_argument("--viewer-a", default=None)
    ap.add_argument("--viewer-b", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a = json.loads(Path(args.report_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.report_b).read_text(encoding="utf-8"))
    Path(args.out).write_text(build_dashboard(a, b, args.viewer_a, args.viewer_b), encoding="utf-8")
    print(f"Dashboard written to {args.out}")
