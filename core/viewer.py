"""
ServiceScope step 6 - 3D viewer (three.js).

Builds ONE self-contained HTML file per revision from the STEP model, the removal
plan and the score report. It works without internet,
because three.js is included.

What you see
  Heat map     : parts coloured by how many components need them removed first
                 (red = bottleneck, e.g. the cover and its screws).
  Component    : pick a component. Target = green, obstructing parts = red,
                 fasteners = orange, current step = yellow and slides out along
                 its removal direction. A slider steps through the sequence.
  Score panel  : per-criterion score, weight, contribution and reason, safety
                 gate, recommendations and the trace (BOM line, rule version).

Run from the servicescope folder:
  python -m core.viewer --step assemblies/output/appliance_revA.step ^
      --bom assemblies/output/bom_revA.csv ^
      --removal assemblies/output/removal_revA.json ^
      --score assemblies/output/score_revA.json ^
      --out assemblies/output/viewer_revA.html
"""
import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

VENDOR = Path(__file__).resolve().parent / "vendor"          # three.js r128, MIT licence

CATEGORY_NOTE = {"fastener": "fastener", "component": "component",
                 "structure": "structure", "other": "other"}


def _b64(a, kind):
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode("ascii")


def _pack(parts):
    """Every different shape once (16 bit numbers inside its box), and where each part puts it."""
    shapes, index, out = [], {}, []
    for p in parts:
        shared = p.get("geom") is not None
        key = id(p["geom"]) if shared else id(p["mesh"])
        if key not in index:
            v = np.asarray(p["geom"]["verts"] if shared else p["mesh"].vertices, float)
            f = np.asarray(p["geom"]["faces"] if shared else p["mesh"].faces)
            lo = v.min(axis=0)
            step = np.maximum((v.max(axis=0) - lo) / 65535, 1e-9)
            index[key] = len(shapes)
            shapes.append({"lo": lo.round(4).tolist(), "step": step.tolist(), "v": _b64(((v - lo) / step).round(), "<u2"),
                           "f": _b64(f, "<u2" if len(v) < 65536 else "<u4"), "wide": len(v) >= 65536})
        row = {"name": p["name"], "g": index[key]}
        if shared:
            row["m"] = np.asarray(p["matrix"], float).round(6).ravel().tolist()
        out.append(row)
    return shapes, out


def build_data(parts, removal, score, clearance=None):
    """parts: [{name, category, bom, mesh[, geom, matrix]}]"""
    plans = removal["plans"]
    heat, needed_by = {}, {}
    for comp, plan in plans.items():
        if not plan["ok"]:
            continue
        for st in plan["steps"][:-1]:
            for n in [st["part"]] + list(st.get("with", [])):
                heat[n] = heat.get(n, 0) + 1
                needed_by.setdefault(n, []).append(comp)
    scores = {}
    for comp, p in score["parts"].items():
        scores[comp] = {
            "final": p["final_score"], "weighted": p["weighted_score"], "band": p["band"],
            "gate": p["gate_triggered"], "safety": p.get("safety"), "time": p.get("time"), "criteria": p["criteria"],
            "reason": p["reason"], "justification": p["justification"],
            "recommendations": p["recommendations"], "metrics": p["metrics"],
            "trace": p["trace"],
        }
    shapes, placed = _pack(parts)
    return {
        "meta": score["meta"],
        "product": score["product"],
        "subsystems": score["subsystems"],
        "confidence": score.get("confidence"),
        "fixed": removal["fixed"],
        "attached": removal["attached"],
        "plans": {c: {"ok": pl["ok"], "steps": pl["steps"]} for c, pl in plans.items()},
        "components": list(plans.keys()),
        "heat": heat,
        "needed_by": needed_by,
        "scores": scores,
        "clearance": (clearance or {}).get("fasteners", {}),
        "clearance_settings": (clearance or {}).get("settings", {}),
        "category": {p["name"]: p["category"] for p in parts},
        "bom": {p["name"]: p["bom"] for p in parts},
        "shapes": shapes, "parts": placed,
        "tilted": removal.get("tilted", {}),
    }


def blind(page):
    """A finished 3D view without any prediction in it, for people who have not answered yet."""
    head, rest = page.split("const D = ", 1)
    data, end = json.JSONDecoder().raw_decode(rest)
    keep = {k: data[k] for k in ("fixed", "shapes", "parts", "category")}
    keep["bom"] = {n: {k: b.get(k, "") for k in ("description", "material")} for n, b in data["bom"].items()}
    keep.update(blind=True, meta={"step_file": data["meta"].get("step_file", "")}, product={}, subsystems={}, attached={}, plans={},
                components=[], heat={}, needed_by={}, scores={}, clearance={}, clearance_settings={}, tilted={})
    return head + "const D = " + json.dumps(keep, separators=(",", ":")).replace("<", "\\u003c") + rest[end:]


def build_html(data):
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    title = data["meta"].get("step_file", "assembly")
    page = TEMPLATE.replace("__TITLE__", html.escape(title))
    for mark, name in (("__THREE__", "three.min.js"), ("__ORBIT__", "OrbitControls.js")):
        page = page.replace(mark, (VENDOR / name).read_text(encoding="utf-8"))      # works without internet
    return page.replace("__DATA__", payload)


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ServiceScope - __TITLE__</title>
<style>
  :root { --bg:#10151c; --panel:#161c25; --line:#2a3340; --text:#e6edf3; --mute:#97a3b3;
          --green:#3fb950; --red:#f85149; --orange:#f0a030; --yellow:#ffe14d; --blue:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Segoe UI",Arial,sans-serif; background:var(--bg);
         color:var(--text); overflow:hidden; font-size:13px; }
  #view { position:absolute; inset:0; }
  #panel { position:absolute; top:0; left:0; bottom:0; width:350px; overflow:auto;
           background:rgba(22,28,37,.94); border-right:1px solid var(--line); padding:14px; }
  h1 { font-size:17px; margin:0 0 2px; }
  h3 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--mute);
       margin:16px 0 6px; }
  .mute { color:var(--mute); }
  .big { font-size:30px; font-weight:600; line-height:1.1; }
  .band { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11px;
          margin-left:6px; background:#26303c; }
  .gate { color:var(--red); font-weight:600; }
  button, select { background:#222b37; color:var(--text); border:1px solid var(--line);
                   border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer; }
  button.on { background:#1f6feb; border-color:#1f6feb; }
  select { width:100%; }
  input[type=range] { width:100%; }
  .row { display:flex; gap:6px; margin:6px 0; }
  .row > * { flex:1; }
  .bar { height:6px; background:#26303c; border-radius:3px; overflow:hidden; margin:3px 0; }
  .bar > div { height:100%; }
  .crit { margin-bottom:9px; }
  .crit .why { color:var(--mute); font-size:11.5px; }
  .crit .head { display:flex; justify-content:space-between; }
  .sw { display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:6px;
        vertical-align:-1px; }
  .sub { display:flex; justify-content:space-between; padding:2px 0; }
  ul { margin:4px 0 0 16px; padding:0; }
  li { margin-bottom:3px; }
  #stepText { margin:6px 0; min-height:34px; }
  code { color:var(--blue); }
</style>
</head>
<body>
<div id="view"></div>
<div id="panel">
  <h1>ServiceScope</h1>
  <div class="mute" id="meta"></div>
  <div id="product"></div>
  <div class="row">
    <button id="mHeat" class="on">Heat map</button>
    <button id="mComp">Component view</button>
  </div>
  <div id="compControls" style="display:none">
    <select id="compSel"></select>
    <input type="range" id="stepSlider" min="1" max="1" value="1">
    <div class="row"><button id="prev">Back</button><button id="play">Play</button>
      <button id="next">Next</button></div>
    <div id="stepText"></div>
  </div>
  <h3>Legend</h3>
  <div id="legend"></div>
  <div id="partInfo"></div>
  <div id="score"></div>
</div>

<script>__THREE__</script>
<script>__ORBIT__</script>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fixed = new Set(D.fixed);
const attachedHost = D.attached;
const DIRV = {'+X':[1,0,0],'-X':[-1,0,0],'+Y':[0,1,0],'-Y':[0,-1,0],'+Z':[0,0,1],'-Z':[0,0,-1]};
const ROLE_COLOR = {target:0x3fb950, obstruction:0xf85149, fastener:0xf0a030};
const CLR_COLOR = {blocked:0xd946ef, tight:0xd4a000};
const CRITERIA = ['access','step_count','fastener_complexity','replaceability',
                  'repair_time','ergonomics','modularity','safety'];
const LABEL = {step_count: 'handling', repair_time: 'fastener time'};
const verdict = v => v ? `<div>Safety: <b style="color:${v === 'PASS' ? '#3fb950' : v === 'FAIL' ? '#f85149' : '#97a3b3'}">${esc(v)}</b></div>` : '';

/* ---------- scene ---------- */
const view = $('view');
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.setSize(window.innerWidth, window.innerHeight);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x10151c);
const camera = new THREE.PerspectiveCamera(45, window.innerWidth/window.innerHeight, 1, 5000);
camera.up.set(0, 0, 1);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 0.95));
const sun = new THREE.DirectionalLight(0xffffff, 0.7);
sun.position.set(200, -300, 400);
scene.add(sun);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const meshes = {}, home = {};
const bbox = new THREE.Box3();
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const many = D.parts.length > 400;      // outlines of every part would make big models slow
const shapes = D.shapes.map(s => {
  const q = new Uint16Array(bytes(s.v)), v = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) v[i] = s.lo[i % 3] + q[i] * s.step[i % 3];
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(v, 3));
  g.setIndex(new THREE.BufferAttribute(s.wide ? new Uint32Array(bytes(s.f)) : new Uint16Array(bytes(s.f)), 1));
  g.computeVertexNormals();
  return {g, edges: many ? new THREE.BufferGeometry() : new THREE.EdgesGeometry(g, 30)};
});
D.parts.forEach(p => {
  const g = shapes[p.g].g;
  const mat = new THREE.MeshStandardMaterial({color:0x8899aa, flatShading:true, transparent:true,
      opacity:1, roughness:0.6, metalness:0.1, side:THREE.DoubleSide});
  const mesh = new THREE.Mesh(g, mat);
  mesh.userData.name = p.name;
  const edges = new THREE.LineSegments(shapes[p.g].edges,
      new THREE.LineBasicMaterial({color:0x000000, transparent:true, opacity:0.4}));
  mesh.add(edges);
  mesh.userData.edges = edges;
  mesh.matrixAutoUpdate = false;
  if (p.m) mesh.matrix.set(...p.m);
  home[p.name] = mesh.matrix.clone();
  scene.add(mesh);
  meshes[p.name] = mesh;
  bbox.expandByObject(mesh);
});
const center = bbox.getCenter(new THREE.Vector3());
const diag = bbox.getSize(new THREE.Vector3()).length();
controls.target.copy(center);
camera.position.set(center.x + diag*0.55, center.y - diag*0.85, center.z + diag*0.65);
// keep the model centred in the space beside the 350 px panel
const besidePanel = () => camera.setViewOffset(window.innerWidth, window.innerHeight,
  window.innerWidth > 700 ? -175 : 0, 0, window.innerWidth, window.innerHeight);
besidePanel();
camera.near = diag/200; camera.far = diag*20; camera.updateProjectionMatrix();
controls.update();

function moveBy(name, x, y, z) {
  meshes[name].matrix.copy(home[name]).premultiply(new THREE.Matrix4().makeTranslation(x, y, z));
}
function style(name, hex, opacity) {
  const m = meshes[name];
  m.visible = true;
  m.matrix.copy(home[name]);
  m.material.color.set(hex);
  m.material.opacity = opacity;
  m.userData.edges.material.opacity = opacity < 0.3 ? 0.08 : 0.4;
}

/* ---------- panel pieces ---------- */
function scoreColor(s, safe) { return safe === 'FAIL' ? '#f85149' : s === null ? '#97a3b3' : s >= 75 ? '#3fb950' : s >= 50 ? '#d29922' : s >= 25 ? '#f0883e' : '#f85149'; }

const show = x => x === null || x === undefined ? 'n/a' : x;
function renderProduct() {
  const p = D.product;
  let h = `<h3>Product score</h3><div><span class="big" style="color:${scoreColor(p.final_score, (p.unreliable || []).length ? 'FAIL' : p.safety)}">${show(p.final_score)}</span>
    <span class="mute"> / 100</span><span class="band">${esc(p.band)}</span></div>`;
  h += verdict(p.safety);
  (p.unreliable || []).forEach(x => h += `<div class="gate">Not reliable: ${esc(x)}</div>`);
  if (p.gate_triggered_on.length)
    h += `<div class="gate">Safety gate triggered: ${esc(p.gate_triggered_on.join(', '))}</div>`;
  if (D.confidence) h += `<div class="mute">Confidence: ${esc(D.confidence.level)}, from ${p.scored} of ${p.components} components</div>`;
  h += '<h3>Subsystems</h3>';
  Object.entries(D.subsystems).forEach(([s, d]) => {
    h += `<div class="sub"><span>${esc(s)}</span><b style="color:${scoreColor(d.final_score)}">${show(d.final_score)}</b></div>`;
  });
  $('product').innerHTML = h;
  $('meta').textContent = `${D.meta.step_file || ''}  |  rules v${D.meta.rule_version || '?'}`;
}

function renderScore(comp) {
  const s = D.scores[comp];
  if (!s) { $('score').innerHTML = ''; return; }
  if (s.final === null) { $('score').innerHTML = `<h3>${esc(comp)}</h3><b>Not analysed</b><div class="mute">${esc(s.reason)}</div>`; return; }
  let h = `<h3>${esc(comp)} score</h3><div><span class="big" style="color:${scoreColor(s.final, s.safety)}">${s.final}</span>
    <span class="mute"> / 100</span><span class="band">${esc(s.band)}</span></div>`;
  h += verdict(s.safety);
  if (s.gate) h += `<div class="gate">Safety gate applied (weighted score was ${s.weighted})</div>`;
  if (s.justification) h += `<div>${esc(s.justification.summary)}</div>`;
  h += '<h3>Points per criterion</h3>';
  CRITERIA.forEach(c => {
    const k = s.criteria[c];
    h += `<div class="crit"><div class="head"><span>${LABEL[c] || c.replace('_',' ')}</span>
      <span><b>${k.score}</b> &times; ${(k.weight*100).toFixed(0)}% = <b>${k.contribution}</b> pts</span></div>
      <div class="bar"><div style="width:${k.score}%;background:${scoreColor(k.score)}"></div></div>
      <div class="why">${esc(k.why)}<br><code>${esc(k.formula)}</code></div></div>`;
  });
  if (s.recommendations.length) {
    h += '<h3>Suggested improvements</h3><ul>' + s.recommendations.map(r => `<li>${esc(r)}</li>`).join('') + '</ul>';
  }
  const t = s.trace || {};
  h += `<h3>Traceability</h3><div class="mute">part <code>${esc(t.part || comp)}</code>,
    BOM line <code>${esc(t.bom_line || '-')}</code>, rule version <code>${esc(t.rule_version || '-')}</code><br>
    STEP <code>${esc(t.step_file || '-')}</code> (sha ${esc((t.step_sha256 || '-').slice(0, 12))})<br>
    rules sha <code>${esc((t.rules_sha256 || '-').slice(0, 12))}</code>, service record: ${t.service_record ? esc(JSON.stringify(t.service_record)) : 'none'}</div>`;
  $('score').innerHTML = h;
}

let toolGroup = null;
function clearTool() { if (toolGroup) { scene.remove(toolGroup); toolGroup = null; } }
function showTool(name) {
  clearTool();
  const c = D.clearance[name], S = D.clearance_settings;
  if (!c || !S || !S.shaft_length_mm || !THREE.CylinderGeometry) return;
  const d = c.axis || DIRV[c.direction]; if (!d) return;
  toolGroup = new THREE.Group();
  const up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(d[0], d[1], d[2]);
  const q = new THREE.Quaternion().setFromUnitVectors(up, dir);
  function tube(r, from, to, color, op) {
    const g = new THREE.CylinderGeometry(r, r, to - from, 24);
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({color:color, transparent:true, opacity:op, depthWrite:false}));
    m.quaternion.copy(q);
    const mid = (from + to) / 2;
    m.position.set(c.tip[0] + d[0]*mid, c.tip[1] + d[1]*mid, c.tip[2] + d[2]*mid);
    toolGroup.add(m);
  }
  tube(c.shaft_radius_mm, 0, S.shaft_length_mm, c.shaft_status === 'ok' ? 0x58a6ff : 0xd946ef, 0.45);
  tube(S.hand_radius_mm, S.shaft_length_mm, S.shaft_length_mm + S.hand_length_mm,
       c.hand_status === 'ok' ? 0x3fb950 : 0xd946ef, 0.18);
  scene.add(toolGroup);
}

function showPart(name) {
  showTool(name);
  const b = D.bom[name] || {};
  const need = D.needed_by[name] || [];
  let h = `<h3>Selected part</h3><div><b>${esc(name)}</b> <span class="mute">(${esc(D.category[name] || '')})</span></div>
    <div class="mute">BOM line ${esc(b.bom_line || '-')} | ${esc(b.description || '')} | ${esc(b.material || '')}`;
  if (b.fastener_type) h += ` | ${esc(b.fastener_type)} ${esc(b.fastener_size || '')} ${esc(b.drive || '')}`;
  h += '</div>';
  const cl = D.clearance[name];
  if (cl) h += `<div style="margin-top:6px"><b>Tool and hand clearance</b> (${esc(cl.tool)}, ${esc(cl.direction)}):<br>
    shaft ${esc(cl.shaft_status)}${cl.shaft_gap_mm === null ? '' : ' (gap ' + cl.shaft_gap_mm + ' mm, near ' + esc(cl.shaft_limited_by) + ')'}<br>
    hand ${esc(cl.hand_status)}${cl.hand_gap_mm === null ? '' : ' (gap ' + cl.hand_gap_mm + ' mm, near ' + esc(cl.hand_limited_by) + ')'}
    <div class="mute">Blue tube = screwdriver shaft, green = hand. Purple = blocked.</div></div>`;
  if (fixed.has(name)) h += '<div class="mute">Fixed base: never removed.</div>';
  else if (attachedHost[name]) h += `<div class="mute">Stuck to ${esc(attachedHost[name])}, leaves with it.</div>`;
  else h += `<div>Must be removed first for: <b>${need.length ? esc(need.join(', ')) : 'no component'}</b></div>`;
  $('partInfo').innerHTML = h;
}

/* ---------- modes ---------- */
let mode = 'heat', comp = null, playing = null;
const maxHeat = Math.max(1, ...Object.values(D.heat));

function showHeat() {
  stopPlay(); clearTool();
  D.parts.forEach(p => {
    const n = p.name, c = D.heat[n] || 0;
    if (fixed.has(n)) style(n, 0x66707d, 0.3);
    else if (c === 0) style(n, 0x7d8794, 0.55);
    else { const col = new THREE.Color(); col.setHSL((1 - c / maxHeat) * 0.33, 0.85, 0.5); style(n, col, 1.0); }
  });
  $('legend').innerHTML = `<div><span class="sw" style="background:hsl(120,85%,50%)"></span>needed by few components</div>
    <div><span class="sw" style="background:hsl(0,85%,50%)"></span>needed by ${maxHeat} component(s): a bottleneck</div>
    <div><span class="sw" style="background:#7d8794"></span>not in anyone's way</div>
    <div><span class="sw" style="background:#66707d"></span>fixed housing</div>
    <div class="mute" style="margin-top:6px">Heat = number of components that must have this part removed first. Click a part for details.</div>`;
  $('score').innerHTML = '';
}

function showComp(name, s) {
  const plan = D.plans[name];
  if (!plan || !plan.ok) { $('stepText').textContent = 'No removal sequence found.';
    D.parts.forEach(p => fixed.has(p.name) ? style(p.name, 0x66707d, 0.3) : style(p.name, p.name === name ? 0x3fb950 : 0x8899aa, p.name === name ? 1.0 : 0.10)); return; }
  const steps = plan.steps, n = steps.length, role = {};
  steps.forEach((st, i) => {
    const kind = i === n - 1 ? 'target' : (D.category[st.part] === 'fastener' ? 'fastener' : 'obstruction');
    [st.part].concat(st.with || []).forEach(x => role[x] = kind);
  });
  D.parts.forEach(p => {
    const r = role[p.name];
    if (fixed.has(p.name)) style(p.name, 0x66707d, 0.3);
    else if (!r) style(p.name, 0x8899aa, 0.10);
    else {
      let col = ROLE_COLOR[r];
      const c = D.clearance[p.name];
      if (r === 'fastener' && c) { const st = c.shaft_status !== 'ok' ? c.shaft_status : (c.hand_status === 'blocked' ? 'blocked' : 'ok');
        if (CLR_COLOR[st]) col = CLR_COLOR[st]; }
      style(p.name, col, 1.0);
    }
  });
  steps.forEach((st, i) => {
    if (st.module) {                                   // the module stays in view, the rest is left behind
      const inside = new Set(st.module);
      if (i < s - 1) D.parts.forEach(p => { if (!inside.has(p.name) && !inside.has((D.attached || {})[p.name])) meshes[p.name].visible = false; });
      else if (i === s - 1) st.module.forEach(g => { const d = DIRV[st.direction], far = Math.max(8, diag * 0.12);
        moveBy(g, d[0]*far, d[1]*far, d[2]*far); meshes[g].material.color.set(0xffe14d); meshes[g].material.opacity = 1; });
      return;
    }
    const group = [st.part].concat(st.with || []);
    if (i < s - 1) group.forEach(g => meshes[g].visible = false);
    else if (i === s - 1) {
      const d = (D.tilted[st.part] || {})[st.direction] || DIRV[st.direction] || [0, 0, 1], far = Math.max(8, diag * 0.12);
      group.forEach(g => { moveBy(g, d[0]*far, d[1]*far, d[2]*far); meshes[g].material.color.set(0xffe14d); });
    }
  });
  const cur = steps[s - 1];
  $('stepText').innerHTML = `<b>Step ${s} of ${n}:</b> remove <code>${esc(cur.part)}</code> ${esc(cur.direction)}` +
    (cur.with && cur.with.length ? ` <span class="mute">(takes ${esc(cur.with.join(', '))} with it)</span>` : '') +
    (cur.module ? `<br>Lift out the whole module (${cur.module.length} parts) and open it on the bench` : '') +
    (cur.snap ? `<br>Unclip it from ${esc(cur.snap.join(', '))}` : '') +
    (cur.tilt ? `<br>Shift it ${cur.tilt.shift} mm` + (cur.tilt.angle ? ` and tilt it ${cur.tilt.angle}&deg; about ${cur.tilt.axis}` : '') + ', then pull' : '') +
    (cur.unplug ? `<br>Unplug first: ${esc(cur.unplug.join(', '))}` : '');
  $('legend').innerHTML = `<div><span class="sw" style="background:#3fb950"></span>target: ${esc(name)}</div>
    <div><span class="sw" style="background:#f85149"></span>obstructing part (must come off)</div>
    <div><span class="sw" style="background:#f0a030"></span>fastener to remove</div>
    <div><span class="sw" style="background:#ffe14d"></span>being removed now</div>
    <div><span class="sw" style="background:#d4a000"></span>screw with a tight driver gap</div>
    <div><span class="sw" style="background:#d946ef"></span>screw where the driver or hand is blocked</div>
    <div><span class="sw" style="background:#8899aa"></span>not involved (ghosted)</div>`;
}

function setComp(name) {
  comp = name;
  const plan = D.plans[name];
  const n = plan && plan.ok ? plan.steps.length : 1;
  $('stepSlider').max = n; $('stepSlider').value = 1;
  showComp(name, 1);
  renderScore(name);
}

function stopPlay() { if (playing) { clearInterval(playing); playing = null; $('play').textContent = 'Play'; } }
function stepBy(d) {
  const sl = $('stepSlider'), v = Math.min(+sl.max, Math.max(1, +sl.value + d));
  sl.value = v; showComp(comp, v);
}

$('mHeat').onclick = () => { mode = 'heat'; $('mHeat').classList.add('on'); $('mComp').classList.remove('on');
  $('compControls').style.display = 'none'; showHeat(); };
$('mComp').onclick = () => { mode = 'comp'; $('mComp').classList.add('on'); $('mHeat').classList.remove('on');
  $('compControls').style.display = 'block'; setComp($('compSel').value); };
$('compSel').onchange = () => { stopPlay(); setComp($('compSel').value); };
$('stepSlider').oninput = () => { stopPlay(); showComp(comp, +$('stepSlider').value); };
$('prev').onclick = () => { stopPlay(); stepBy(-1); };
$('next').onclick = () => { stopPlay(); stepBy(1); };
$('play').onclick = () => {
  if (playing) { stopPlay(); return; }
  const sl = $('stepSlider'); if (+sl.value >= +sl.max) { sl.value = 1; showComp(comp, 1); }
  $('play').textContent = 'Pause';
  playing = setInterval(() => { if (+sl.value >= +sl.max) stopPlay(); else stepBy(1); }, 750);
};

D.components.forEach(c => { const o = document.createElement('option'); o.value = c; o.textContent = c; $('compSel').appendChild(o); });
if (D.components.indexOf('BATTERY') >= 0) $('compSel').value = 'BATTERY';

/* ---------- picking ---------- */
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let downAt = null;
renderer.domElement.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  mouse.set(e.clientX / window.innerWidth * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const live = Object.values(meshes).filter(m => m.visible && m.material.opacity > 0.2);
  const hit = ray.intersectObjects(live, false);
  if (hit.length) showPart(hit[0].object.userData.name);
});

window.addEventListener('resize', () => {
  renderer.setSize(window.innerWidth, window.innerHeight);
  camera.aspect = window.innerWidth / window.innerHeight; besidePanel();
});

if (D.blind) {                           // for people who rate the product: parts can be hidden, nothing is predicted
  $('meta').textContent = D.meta.step_file;
  $('mHeat').textContent = 'Hide the selected part'; $('mComp').textContent = 'Show all parts'; $('mHeat').classList.remove('on');
  document.querySelectorAll('#panel h3').forEach(h => h.style.display = 'none');
  let chosen = null;
  const plain = () => D.parts.forEach(p => { const on = meshes[p.name].visible; style(p.name, p.name === chosen ? 0x58a6ff : 0x8899aa, 1); meshes[p.name].visible = on; });
  showPart = n => { chosen = n; plain(); $('partInfo').innerHTML = `<p><b>${esc(n)}</b><br><span class="mute">${esc((D.bom[n] || {}).description || '')}</span></p>`; };
  $('mHeat').onclick = () => { if (chosen) { meshes[chosen].visible = false; chosen = null; $('partInfo').innerHTML = ''; } };
  $('mComp').onclick = () => { D.parts.forEach(p => meshes[p.name].visible = true); plain(); };
  $('mComp').onclick();
} else {
  renderProduct();
  showHeat();
}
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
</script>
</body>
</html>
'''


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the 3D viewer html")
    ap.add_argument("--step", required=True)
    ap.add_argument("--bom", required=True)
    ap.add_argument("--removal", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--clearance", default=None, help="clearance json from core.clearance")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from core.loader import load_assembly      # needs cadquery, imported only here

    parts, _ = load_assembly(args.step, args.bom)
    plist = [{"name": p.name, "category": p.category, "bom": p.bom, "mesh": p.mesh, "geom": p.geom,
              "matrix": p.matrix} for p in parts]

    removal = json.loads(Path(args.removal).read_text(encoding="utf-8"))
    score = json.loads(Path(args.score).read_text(encoding="utf-8"))
    clearance = (json.loads(Path(args.clearance).read_text(encoding="utf-8"))
                 if args.clearance else None)
    page = build_html(build_data(plist, removal, score, clearance))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"Viewer written to {args.out}  ({len(page) / 1e6:.1f} MB)")
    print("Open it by double-clicking the file.")
