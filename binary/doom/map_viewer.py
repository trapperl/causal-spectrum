"""Self-contained replay of the agent's estimated places. Keep each HTML file local."""

import json


def render(events, *, title="Hangar", outcome="") -> str:
    """Pack only the displayed state. The row number is the one-based decision."""
    policies, rows = {}, []
    if not isinstance(title, str) or not isinstance(outcome, str):
        raise ValueError("Expected text for the title and outcome")
    for step, event in enumerate(events, 1):
        numbers = tuple(event[key] for key in ("step", "x", "y", "heading", "node", "goal", "known"))
        number, x, y, heading, node, goal, known = numbers
        loop, escape, policy = event["loop"], event["escape"], event["policy"]
        if (any(type(n) is not int or abs(n) >= 2**53 for n in numbers)
                or number != step or not 0 <= heading < 256 or node < 0 or goal < -1 or known < 0
                or type(loop) is not bool or type(escape) is not bool or not isinstance(policy, str)):
            raise ValueError(f"Invalid map event at decision {step}")
        index = policies.setdefault(policy, len(policies))
        row = (x, y, heading, node, loop + 2 * escape, goal, known, index)
        if "kind" in event:
            kind, possible = event["kind"], event["possible"]
            confident, changed = event["confident"], event["changed"]
            if (kind not in ("unknown", "room", "doorway", "corridor") or
                    type(possible) is not int or not 0 <= possible <= 4 or
                    type(confident) is not bool or type(changed) is not bool):
                raise ValueError(f"Invalid region estimate at decision {step}")
            row += (kind, possible, confident, changed)
        if rows and len(row) != len(rows[0]):
            raise ValueError("Inconsistent map format")
        rows.append(row)
    if not rows:
        raise ValueError("Expected at least one decision")
    data = json.dumps([title, outcome, list(policies), rows], separators=(",", ":"))
    # Keep even a literal closing script tag in the data inert. The viewer uses
    # textContent for all labels, including the caller-supplied title and policy.
    html = _HTML
    if len(rows[0]) > 8:
        html = (html.replace(">Node<", ">Region<").replace(">Matches<", ">Revisits<")
                .replace(">Correction<", ">Revisit<")
                .replace("Dashed lines show corrections when it recognizes a place.",
                         "Gold marks a return to a region. Region types are estimates."))
    return html.replace("/*DATA*/", data.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Learned map</title>
<style>
*{box-sizing:border-box}
:root{--ink:#162d35;--muted:#435e65;--aqua:#61e6cf;--gold:#ffca72;--coral:#ff937e;--lilac:#ceadff}
body{margin:0;background:#f1f4ef;color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{max-width:1010px;margin:auto;padding:clamp(14px,3vw,34px)}
header,.row,.controls,.legend,.brand{display:flex;align-items:center;gap:12px}
header,.row{justify-content:space-between}
.brand{color:#176d65;font-size:11px;font-weight:750;letter-spacing:.14em;text-transform:uppercase;gap:9px}
h1{font-size:clamp(26px,4.5vw,40px);letter-spacing:-.035em;margin:5px 0 14px;line-height:1.15;overflow-wrap:anywhere}
#outcome{flex-shrink:0;max-width:42%;font-weight:650;overflow-wrap:anywhere;text-align:right}
.panel{border-radius:20px;background:#10242e;color:#f7fffe;overflow:hidden;box-shadow:0 12px 28px #1233391a}
.row{padding:14px 20px;background:#18323c;gap:8px;font-variant-numeric:tabular-nums}
.metric{display:grid;gap:2px;min-width:0}
small{color:#b0c8cd;font-size:12px}
b{font-size:17px;font-weight:640}
.mode{width:30%;overflow-wrap:anywhere}
#policy{color:var(--aqua)}
#loops{color:var(--gold)}
#escapes{color:var(--coral)}
#goal{color:var(--lilac)}
canvas{display:block;width:100%;height:clamp(260px,48vh,580px);
 background:radial-gradient(circle,#90c7d330 1px,transparent 1.2px) 50% 50% / 22px 22px,
 radial-gradient(ellipse at center,#183944,#0e202a 92%)}
.legend{padding:12px 18px;gap:9px 20px;flex-wrap:wrap;color:#d5e6ea;font-size:13px;border-bottom:1px solid #30454c}
.legend span{display:inline-flex;align-items:center;gap:7px}
i{display:inline-block;width:16px;flex:none}
.path{border-top:3px solid var(--aqua)}
.match{border-top:2px dashed var(--gold);position:relative}
.match:after{content:"";position:absolute;border:2px solid var(--gold);border-radius:50%;
 width:6px;height:6px;top:-6px;left:4px;background:#10242e}
.place{width:8px;height:8px;border:1px solid var(--aqua);background:#183944;border-radius:50%}
.target{width:10px;height:10px;transform:rotate(45deg);border:2px solid var(--lilac)}
.cross{color:var(--coral);font:700 20px/10px sans-serif;width:auto}
.controls{padding:13px 18px;gap:10px}
button,select{font:inherit;font-weight:650;height:44px;min-width:44px;color:inherit;
 border:1px solid #44636d;background:#1a3741;border-radius:12px;cursor:pointer}
button{display:inline-flex;align-items:center;justify-content:center;gap:8px}
button:hover,select:hover{filter:brightness(1.12)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--gold);outline-offset:3px}
#play{background:var(--aqua);border:0;color:#10242e;min-width:106px}
#play svg{fill:currentcolor}
select{padding:0 8px}
input{width:100%;min-width:0;flex:1;height:40px;margin:0;accent-color:var(--aqua);cursor:pointer}
output{font-size:14px;font-variant-numeric:tabular-nums}
p{color:var(--muted);margin:17px 3px 0;max-width:85ch;line-height:1.55}
@media(max-width:650px){
 .brand{font-size:10px}
 .panel{border-radius:15px}
 .row{display:grid;grid-template-columns:repeat(5,auto);padding:10px 14px}
 .mode{grid-column:1/-1;display:flex;align-items:baseline;gap:8px;width:auto}
 small{font-size:11px}
 b{font-size:15px}
 canvas{height:clamp(240px,40vh,440px)}
 .legend{padding:11px 13px;gap:7px 12px;font-size:12px}
 .controls{padding:2px 13px 12px;display:grid;gap:4px 8px;grid-template-columns:auto auto 1fr auto}
 input{grid-row:1;grid-column:1/-1}
 #play{min-width:82px;gap:4px}
 output{font-size:12px;text-align:center}
 button,select,p{font-size:14px}
 select{padding:0 3px}
}
</style>
</head>
<body>
<main>
<div class="brand">
<svg width="28" height="18" viewBox="0 0 28 18" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" aria-hidden="true">
 <path d="M2 11V7M8 15V3M14 10V8M20 16V2M26 13V5"/>
</svg>
Causal Spectrum · Learned map
</div>
<header><h1 id="title"></h1><div id="outcome"></div></header>
<noscript>Enable JavaScript to replay this offline map.</noscript>
<div class="panel">
 <div class="row">
  <div class="metric mode"><small>Policy</small><b id="policy"></b></div>
  <div class="metric"><small>Node</small><b id="node"></b></div>
  <div class="metric"><small>Known</small><b id="known"></b></div>
  <div class="metric"><small>Matches</small><b id="loops"></b></div>
  <div class="metric"><small>Escapes</small><b id="escapes"></b></div>
  <div class="metric"><small>Goal</small><b id="goal"></b></div>
 </div>
 <canvas id="map" role="img" aria-label="Estimated path and heading"></canvas>
 <div class="legend">
  <span><svg width="15" height="14" aria-hidden="true"><path d="M1 1L15 7L1 13L4 7Z" fill="white"/></svg>Heading</span>
  <span><i class="path"></i>Travel</span><span><i class="place"></i>Place</span>
  <span><i class="match"></i>Correction</span><span><i class="cross">×</i>Cycle escape</span>
  <span><i class="target"></i>Goal</span>
 </div>
 <div class="controls">
  <button id="restart" aria-label="Return to decision 1" title="Return to decision 1">
   <svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
    <path d="M3 2v6h6M3 8a7.3 7.3 0 1 1 .4 5"/>
   </svg>
  </button>
  <button id="play"><svg width="14" height="14" aria-hidden="true"><path id="icon"/></svg><span id="label">Replay</span></button>
  <input id="seek" type="range" aria-label="Decision" min="1" step="1">
  <output id="position" for="seek" aria-live="off"></output>
  <select id="speed" aria-label="Playback speed">
   <option value="1">1×</option><option value="2">2×</option><option value="4" selected>4×</option>
   <option value="8">8×</option><option value="16">16×</option><option value="32">32×</option>
  </select>
 </div>
</div>
<p id="location" hidden></p>
<p>The model estimates its route as it plays. Its position can drift, and similar views can lead to false matches.
Dashed lines show corrections when it recognizes a place. The map fits the places seen so far.</p>
</main>
<script>
"use strict";
const [title, outcome, policies, rows] = /*DATA*/;
const el = id => document.getElementById(id);
const map = el("map"), ctx = map.getContext("2d"), seek = el("seek"), n = rows.length;
document.title = title + " · Learned map";
el("title").textContent = title;
seek.max = n;
let step = n, running = false, last = 0, request = 0, width, height;
if (n === 1) seek.disabled = el("restart").disabled = el("play").disabled = true;

function resize() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  width = map.clientWidth;
  height = map.clientHeight;
  map.width = Math.round(width * ratio);
  map.height = Math.round(height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  draw();
}

function draw() {
  const here = rows[step - 1], [x, y, angle, node, flags, goal, known, policy] = here;
  if (here.length > 8) {
    const [, , , , , , , , kind, possible, confident, changed] = here;
    el("location").hidden = false;
    el("location").textContent = "Region estimate · " + kind + "   /   " +
      possible + (possible === 1 ? " possible route position" : " possible route positions") +
      (confident ? " · confident" : " · uncertain") + (changed ? " · map changed the move" : "");
  }
  let left = x, right = x, top = y, bottom = y, loops = 0, escapes = 0;
  const nodes = new Map();
  // Rebuild from just this prefix, including bounds. Seeking back forgets later places.
  for (let i = 0; i < step; i++) {
    const [u, v, , id, bits] = rows[i];
    left = Math.min(u, left); right = Math.max(u, right);
    top = Math.min(v, top); bottom = Math.max(v, bottom);
    nodes.set(id, rows[i]);
    if (bits & 1) loops++;
    if (bits & 2) escapes++;
  }
  const scale = Math.min((width - 68) / Math.max(1, right - left),
                         (height - 68) / Math.max(1, bottom - top), 32);
  const X = r => width / 2 + (r[0] - (left + right) / 2) * scale;
  const Y = r => height / 2 + (r[1] - (top + bottom) / 2) * scale;
  ctx.clearRect(0, 0, width, height);
  ctx.lineCap = ctx.lineJoin = "round";
  // A match can move the pose estimate abruptly. Never count that jump as travel.
  for (const correction of [0, 1]) {
    ctx.beginPath();
    for (let i = 1; i < step; i++) {
      if ((rows[i][4] & 1) !== correction) continue;
      ctx.moveTo(X(rows[i-1]), Y(rows[i-1]));
      ctx.lineTo(X(rows[i]), Y(rows[i]));
    }
    ctx.lineWidth = correction ? 1.8 : 2.6;
    ctx.strokeStyle = correction ? "#ffca72" : "#61e6cf";
    ctx.setLineDash(correction ? [4, 5] : []);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  const radius = nodes.size > 160 ? 1.8 : 3;
  ctx.beginPath();
  for (const row of nodes.values()) {
    ctx.moveTo(X(row) + radius, Y(row));
    ctx.arc(X(row), Y(row), radius, 0, 2 * Math.PI);
  }
  ctx.fillStyle = "#12333c"; ctx.fill();
  ctx.strokeStyle = "#a5f9eb"; ctx.lineWidth = 1.3; ctx.stroke();
  for (const bit of [1, 2]) {
    ctx.beginPath();
    for (let i = 0; i < step; i++) {
      if (!(rows[i][4] & bit)) continue;
      let u = X(rows[i]), v = Y(rows[i]);
      if (bit === 1) {
        const r = i === step - 1 ? 16 : 6;
        ctx.moveTo(u + r, v); ctx.arc(u, v, r, 0, 2 * Math.PI);
      } else {
        if (i === step - 1) { u += 15; v -= 15; } // Keep the heading visible.
        ctx.moveTo(u - 4, v - 4); ctx.lineTo(u + 4, v + 4);
        ctx.moveTo(u + 4, v - 4); ctx.lineTo(u - 4, v + 4);
      }
    }
    ctx.lineWidth = bit === 1 ? 1.8 : 2.8;
    ctx.strokeStyle = bit === 1 ? "#ffca72" : "#ff937e";
    ctx.stroke();
  }
  if (nodes.has(goal)) {
    const target = nodes.get(goal);
    ctx.save(); ctx.translate(X(target), Y(target)); ctx.rotate(Math.PI / 4);
    ctx.strokeStyle = "#ceadff"; ctx.lineWidth = 3; ctx.strokeRect(-8, -8, 16, 16);
    ctx.restore();
  }
  ctx.save(); ctx.translate(X(here), Y(here)); ctx.rotate(angle * Math.PI / 128);
  ctx.beginPath(); ctx.moveTo(0, 0); ctx.arc(0, 0, 31, -.61, .61); ctx.closePath();
  ctx.fillStyle = "#ffffff36"; ctx.fill();
  ctx.beginPath(); ctx.moveTo(13, 0); ctx.lineTo(-9, -9);
  ctx.lineTo(-5, 0); ctx.lineTo(-9, 9); ctx.closePath();
  ctx.strokeStyle = "#0c222c"; ctx.lineWidth = 4; ctx.stroke();
  ctx.fillStyle = "white"; ctx.fill();
  ctx.restore();

  el("policy").textContent = policies[policy].replace(/_/g, " ");
  el("node").textContent = "#" + node;
  el("known").textContent = known;
  el("loops").textContent = loops;
  el("escapes").textContent = escapes;
  el("goal").textContent = goal === -1 ? "—" : "#" + goal;
  el("outcome").textContent = step === n && outcome ? "Final · " + outcome : "";
  el("label").textContent = running ? "Pause" : step === n ? "Replay" : "Play";
  el("icon").setAttribute("d", running ? "M2 1H6V13H2ZM8 1H12V13H8Z" : "M2 0L14 7L2 14Z");
  el("position").textContent = step + " / " + n;
  seek.value = step;
  seek.setAttribute("aria-valuetext", "Decision " + step + " of " + n);
  map.setAttribute("aria-label", "Node " + node + ", heading " + Math.round(angle*360/256)
    + " degrees clockwise from east" + (flags & 1 ? ", position corrected" : "")
    + (flags & 2 ? ", escaping a cycle" : ""));
}

function pauseAt(at) {
  running = false;
  cancelAnimationFrame(request);
  step = at;
  draw();
}
function advance(now) {
  if (!running) return;
  const duration = 4000 / (35 * Number(el("speed").value));
  const count = Math.floor((now - last + 1e-6) / duration);
  if (step + count >= n) return pauseAt(n);
  if (count > 0) {
    last += count * duration;
    step += count;
    draw();
  }
  request = requestAnimationFrame(advance);
}
el("play").onclick = () => {
  if (running) return pauseAt(step);
  if (step === n) step = 1;
  running = true;
  last = performance.now();
  draw();
  request = requestAnimationFrame(advance);
};
el("restart").onclick = () => pauseAt(1);
seek.oninput = () => pauseAt(Number(seek.value));
window.addEventListener("resize", resize);
document.addEventListener("visibilitychange", () => { if (document.hidden) pauseAt(step); });
resize();
</script>
</body>
</html>
"""
