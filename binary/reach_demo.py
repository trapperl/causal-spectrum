"""Build an offline 099 demo from the checked CPU summary and frozen stream graphs."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

import extend_inputs as world
import reach_branch as branch
import shared_run


def _pack(array):
    cells = np.asarray(array, dtype='u1').reshape(-1, 4)
    if cells.max() > 2:
        raise ValueError('Expected ternary boards')
    return b64encode((cells[:, 0] + 4*cells[:, 1] + 16*cells[:, 2] + 64*cells[:, 3])
                     .tobytes()).decode('ascii')


def _case(seed, record):
    rng = np.random.default_rng([seed, 99004])
    bit = int(rng.integers(2))
    first = rng.integers(2, size=branch.HORIZON, dtype='u1')
    commands = np.column_stack([first, 1-first])
    scene = world._scenes(seed, 99003, 1)
    test = np.repeat(scene, 2, axis=0)
    model = record['stream']['grouped']
    graph = (model['root'], np.asarray(model['nodes'], dtype='<u2').reshape(-1, 4))
    forecast = branch.forecast(graph, test, commands, branch.step)
    truth = branch.forecast(record['stride'], test, commands,
                            lambda v, x, c: world._reference(x, c, v))
    errors = (forecast != truth).sum((2, 3))
    if (bit != record['first'] or world._hash(truth) != record['truth_sha256']
            or world._hash(forecast) != model['path_sha256']
            or errors.sum(0).tolist() != model['path_errors']):
        raise ValueError('Replay does not match experiment 099')
    # Pack the exact little-endian root and node layout. No predicted frames,
    # hidden strides or reference transition function go into the HTML.
    raw = np.asarray(graph[0], dtype='<u2').tobytes()+graph[1].tobytes()
    return dict(start=_pack(scene), actions=first.tolist(),
                observed=[_pack(truth[:, i]) for i in range(2)],
                graph=b64encode(raw).decode('ascii'), errors=errors.T.tolist())


def build(row):
    r = row['result']
    if (row['study'] != 99 or row['backend']['device'] != 'cpu'
            or type(r['pilot']) is not bool or row['sha256'] != shared_run.digest(r)):
        raise ValueError('Expected an intact CPU result from experiment 099')
    branch.verify(r)
    cases = [_case(r['seed']+i, w) for i, w in enumerate(r['worlds'])]
    info = r['scores']['stream']['methods']['grouped']
    return (PAGE.replace('@@DATA@@', json.dumps(cases, separators=(',', ':')))
            .replace('@@SET@@', 'Pilot' if r['pilot'] else 'Held-out test')
            .replace('@@WORLDS@@', str(len(cases)))
            .replace('@@TOTAL@@', str(len(cases)*2))
            .replace('@@EXACT@@', str(info['exact_paths']))
            .replace('@@STATUS@@', 'met' if r['decision']['stream'] else 'missed'))


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Two observations, 32 steps · Causal Spectrum 099</title>
<style>
:root{color-scheme:dark;--ink:#f3f6ed;--quiet:#b1bbbf;--edge:#384850;--a:#73e9cb;--b:#fbc66e;--error:#ff607d;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:#0e171d;color:var(--ink);font:16px/1.45 system-ui,sans-serif}
main{width:min(930px,94%);margin:20px auto 36px}
header,.bar,.legend,.controls,figcaption,.stats{display:flex;align-items:center;gap:10px;justify-content:space-between}
header{font:700 12px var(--mono);letter-spacing:1.4px;color:var(--a);text-transform:uppercase}
header span:last-child{color:var(--quiet);letter-spacing:.4px}
h1{font-size:clamp(1.75rem,5vw,3.25rem);line-height:1.06;letter-spacing:-.048em;margin:24px 0 10px}
p{color:var(--quiet);max-width:79ch;margin:6px 0 16px}
.bar,.controls{flex-wrap:wrap}
.bar{border-top:1px solid var(--edge);padding-top:14px}
button,select{border:1px solid #51606a;min-height:42px;background:#1c2a32;color:inherit;border-radius:8px;cursor:pointer;padding:8px 14px;font:600 14px system-ui}
button:hover,select:hover{border-color:var(--a)}
:focus-visible{outline:3px solid var(--b);outline-offset:3px}
button:disabled{cursor:default;opacity:.45}
#play,#zero,#one,#steer[aria-pressed=true]{color:#0d2927;background:var(--a);border-color:transparent}
#play{min-width:84px}
#choice{max-width:100%;margin-right:auto}
.stat{font:14px var(--mono);color:var(--a)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:15px 0 10px}
figure{margin:0}
figcaption{margin-bottom:7px;font-size:15px;font-weight:650}
figcaption span:last-child{font:13px var(--mono);color:var(--quiet)}
canvas{display:block;image-rendering:pixelated;border:1px solid var(--edge);width:100%;height:auto;background:#121c23;border-radius:4px}
#solo{align-self:center}
#solo .controls{justify-content:flex-start;margin:16px 0}
.legend{justify-content:flex-start;gap:18px;color:var(--quiet);font-size:13px;flex-wrap:wrap}
.legend i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:2px}
.controls{margin:12px 0}
input{accent-color:var(--a)}
#step{min-width:80px;flex:1;cursor:pointer}
output{font:14px var(--mono)}
.stats{font-size:14px;background:#18262e;border-radius:8px;padding:12px;flex-wrap:wrap}
strong{font-weight:600;color:var(--ink)}
details{margin-top:17px;border-top:1px solid var(--edge);padding:12px 0;font-size:14px}
summary{cursor:pointer;color:var(--a);font-weight:600}
[hidden]{display:none!important}
@media(max-width:640px){
main{margin-top:14px}body{font-size:14px}header{font-size:10px;letter-spacing:.5px;flex-wrap:wrap}
h1{margin-top:17px}.grid{gap:8px}figcaption{align-items:start;flex-direction:column;gap:2px;font-size:14px}
figcaption span:last-child{font-size:11px}.bar,.controls{gap:7px}
button,select{font-size:13px;padding:7px 10px}
#choice{width:100%}.legend{gap:8px;font-size:12px}.stat{font-size:12px}
#step{order:-1;flex-basis:100%;height:28px}
.stats{font-size:13px}.manual{grid-template-columns:1fr}
.manual figure{width:min(100%,360px);margin:auto}
#solo .controls{margin:7px 0}
}
</style></head><body><main>
<header><span>◩ Causal Spectrum / 099</span><span>@@SET@@ · CPU · offline</span></header>
<h1>Two observations, 32 steps</h1>
<p>Each model watched two consecutive moves on one board. On a fresh board, it gets the starting cells and commands. Every move after that uses its own predictions.</p>
<div class="bar">
<select id="choice" aria-label="Test world and command path"></select>
<span id="bytes" class="stat"></span>
<button id="steer" aria-pressed="false">Steer the model</button>
</div>
<div id="grid" class="grid">
<figure id="reference"><figcaption><span>Recorded world</span><span id="action"></span></figcaption>
<canvas id="truth" width="64" height="64" aria-label="Recorded test world"></canvas></figure>
<figure><figcaption><span>Live prediction</span><span id="difference"></span></figcaption>
<canvas id="model" width="64" height="64" aria-label="Self-fed model prediction"></canvas></figure>
<section id="solo" hidden><strong>Choose the next command</strong>
<p id="origin"></p>
<div class="controls"><button id="zero">Send 0</button><button id="one">Send 1</button>
<button id="undo">Undo</button><button id="reset">Reset</button></div>
<output id="history"></output>
<p>No recorded outcome exists for custom commands. The model can drift or lose grains.</p>
</section></div>
<div class="legend">
<span><i style="background:var(--b)"></i>Grain</span>
<span><i style="background:#869aaf"></i>Wall</span>
<label id="mark"><input type="checkbox" id="show" checked><i style="background:var(--error)"></i>Highlight errors</label>
</div>
<section id="replay">
<div class="controls">
<button id="play">Play</button><button id="prev" aria-label="Previous step">−</button><button id="next" aria-label="Next step">+</button>
<input type="range" id="step" min="0" max="32" value="0" aria-label="Forecast step">
<output id="counter" for="step"></output>
</div>
<div class="stats"><span id="score"></span>
<span><strong>@@EXACT@@ / @@TOTAL@@</strong> complete paths exact across @@WORLDS@@ worlds</span></div>
</section>
<details><summary>How this works</summary>
<p>Each 64 × 64 training transition provides 4,096 labeled cells. From 8,192 labels, the learner builds a decision graph that can ask about any of 169 surrounding cells, including the center, or the current command. Each answer leads to another question or a predicted cell. All cells update together on a board with wraparound edges.</p>
<p>The browser runs that saved graph directly. The byte count covers a two-byte root and eight bytes per decision node. The player, commands and reference recordings are separate. No simulator runs in this page. The recorded board is used only to measure errors. To try your own commands, pause at any step and select <strong>Steer the model</strong>.</p>
<p>Each world has its own fitted graph and two complementary command paths, A and B. An exact path requires every cell correct on all 32 frames. The stream condition <strong>@@STATUS@@</strong> its full set of checks in this @@SET@@ run. These results apply to the tested jump rules.</p>
</details>
<noscript>Enable JavaScript to run the saved model offline.</noscript></main>
<script>
'use strict';
const cases=@@DATA@@;
const $=id=>document.getElementById(id), size=4096;
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
function unpack(s){
  const b=bytes(s);
  return Uint8Array.from({length:b.length*4},(_,i)=>b[i>>2]>>((i&3)*2)&3);
}
function graph(s){
  const b=bytes(s);
  return Uint16Array.from({length:b.length/2},(_,i)=>b[2*i]+256*b[2*i+1]);
}
// Only the saved graph, current predicted board and chosen command enter a step.
function predict(g,board,action){
  const next=new Uint8Array(size);
  for(let i=0;i<size;i++){
    let ref=g[0];
    while(ref>2){
      const base=1+(ref-3)*4, col=g[base];
      const row=((i>>6)+Math.floor(col/13)-6)&63, x=(i+col%13-6)&63;
      const value=col===169?action:board[row*64+x];
      ref=g[base+1+value];
    }
    next[i]=ref;
  }
  return next;
}
const palette=[[18,28,35],[251,198,110],[134,154,175],[255,96,125]];
function draw(id,board,ref){
  const ctx=$(id).getContext('2d'), frame=ctx.createImageData(64,64);
  let errors=0;
  for(let i=0;i<size;i++){
    const wrong=ref && board[i]!==ref[i];
    if(wrong) errors++;
    const rgb=palette[wrong && $('show').checked ? 3 : board[i]];
    frame.data.set(rgb,i*4);frame.data[i*4+3]=255;
  }
  ctx.putImageData(frame,0,0);
  return errors;
}
let model, actions, recorded, path, errorCounts, timer=null, manual=false, custom, inputs;
const step=()=>Number($('step').value);
function stop(){
  clearInterval(timer);timer=null;$('play').textContent='Play';
}
function show(){
  const t=step();
  if(manual){
    const frame=custom.at(-1);
    draw('model',frame);
    $('origin').textContent='Starting at predicted step '+t+'. Each command uses only the learned graph.';
    $('difference').textContent=inputs.length+' custom moves';
    $('history').textContent=inputs.length?'Last commands · '+inputs.slice(-16).join(' '):'Ready';
    $('undo').disabled=$('reset').disabled=!inputs.length;
    $('zero').disabled=$('one').disabled=inputs.length>=1024;
    return;
  }
  const ref=t?recorded.subarray((t-1)*size,t*size):path[0];
  draw('truth',ref);
  const wrong=draw('model',path[t],ref);
  $('difference').textContent=t?wrong.toLocaleString()+' / 4,096 wrong':'Initial state';
  $('difference').style.color=wrong?'var(--error)':'var(--a)';
  $('action').textContent=t?'Command '+actions[t-1]:'Initial state';
  $('counter').textContent='Step '+t+' / 32';
  $('prev').disabled=t===0;$('next').disabled=t===32;
  const total=errorCounts.reduce((a,b)=>a+b,0);
  $('score').textContent=total?total.toLocaleString()+' cell errors over 32 steps':'All 131,072 predictions correct';
}
function mode(flag){
  stop();manual=flag;
  $('reference').hidden=$('replay').hidden=$('mark').hidden=flag;
  $('solo').hidden=!flag;
  $('grid').classList.toggle('manual',flag);
  $('choice').disabled=flag;
  $('steer').setAttribute('aria-pressed',String(flag));
  $('steer').textContent=flag?'Back to replay':'Steer the model';
  $('difference').style.color='var(--a)';
  custom=[path[step()]];inputs=[];show();
}
function select(){
  stop();
  const k=Number($('choice').value), c=cases[k>>1], plan=k&1;
  model=graph(c.graph); actions=c.actions.map(a=>a^plan);
  path=[unpack(c.start)];
  for(const a of actions) path.push(predict(model,path.at(-1),a));
  recorded=unpack(c.observed[plan]);errorCounts=c.errors[plan];
  $('bytes').textContent=model.byteLength+' bytes · '+((model.length-1)/4)+' nodes';
  mode(false);
}
function move(a){
  if(!manual || inputs.length>=1024)return;
  custom.push(predict(model,custom.at(-1),a));inputs.push(a);show();
}
function seek(t){$('step').value=Math.max(0,Math.min(32,t));show()}
$('steer').onclick=()=>mode(!manual);
$('zero').onclick=()=>move(0);$('one').onclick=()=>move(1);
$('undo').onclick=()=>{if(inputs.length){inputs.pop();custom.pop();show()}};
$('reset').onclick=()=>mode(true);
$('step').oninput=()=>{stop();show()};
$('show').onchange=show;
$('prev').onclick=()=>{stop();seek(step()-1)};
$('next').onclick=()=>{stop();seek(step()+1)};
$('play').onclick=()=>{
  if(timer!==null){stop();return}
  if(step()===32)seek(0);
  $('play').textContent='Pause';
  timer=setInterval(()=>{seek(step()+1);if(step()===32)stop()},320);
};
cases.forEach((c,i)=>c.errors.forEach((errors,k)=>{
  const label='World '+String(i+1).padStart(2,'0')+' · Path '+(k?'B':'A');
  $('choice').add(new Option(label+(errors.some(n=>n)?' · Errors':' · Exact'),2*i+k));
}));
$('choice').onchange=select;select();
</script></body></html>
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    html = build(json.loads(args.record.read_text()))
    args.output.write_text(html, encoding='utf-8')
