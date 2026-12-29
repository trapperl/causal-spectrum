"""Turn one recorded session into a page you can open. Standard library only.

    python3 binary/v1/viewer.py runs/v1/trace.json runs/v1/watch.html
"""
import json
import sys

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>World Model V1</title>
<style>
:root{--bg:#f6f5f1;--ink:#1d2326;--dim:#667074;--line:#d5d5cd;--card:#fff;--pick:#0b7a75;--other:#b4643c;--ghost:#8a9094}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--ink:#e8ebe9;--dim:#97a1a3;--line:#30383b;--card:#1c2224;--pick:#45c1b8;--other:#e2935f;--ghost:#7d878a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:28px 16px 48px}h1{font-size:28px;line-height:1.2;margin:0 0 4px}p{margin:0 0 16px;color:var(--dim);max-width:68ch}
.row{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px}@media(max-width:760px){.row{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:14px}canvas{width:100%;display:block}
.bar{display:flex;gap:10px;align-items:center;margin:14px 0}button{font:inherit;padding:8px 16px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button:focus-visible,input:focus-visible{outline:2px solid var(--pick);outline-offset:2px}input[type=range]{flex:1;min-width:0;accent-color:var(--pick)}
h2{font-size:16px;margin:0 0 8px}.what{min-height:3em;margin:0 0 12px;color:var(--ink)}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:5px 0;border-top:1px solid var(--line);font-weight:400}th{color:var(--dim)}td:last-child,th:last-child{text-align:right}.sel td{color:var(--pick);font-weight:650}
.key{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:14px;color:var(--dim);margin-top:8px}.key i{display:inline-block;width:18px;height:3px;margin-right:6px;vertical-align:middle}
</style><main><h1>Watch it think before it moves</h1>
<p>The model learned this arm from practice recordings alone. At every look it imagines what each pulse would do, picks one, and then finds out whether it was right.</p>
<div class=bar><button id=play>Play</button><button id=prev aria-label="One step back">Back</button><button id=next aria-label="One step forward">Step</button><input id=at type=range min=0 aria-label="Time"><span id=clock></span></div>
<div class=row><div class=card><canvas id=c width=1000 height=760 role=img aria-label="The arm and the model's imagined futures"></canvas>
<div class=key><span><i style="background:var(--ink)"></i>Real arm (hidden from it when dark)</span><span><i style="background:var(--pick)"></i>Future it chose</span><span><i style="background:var(--other)"></i>Future it turned down</span><span><i style="background:var(--ghost)"></i>Where it thinks the arm is</span></div></div>
<div><div class=card><p class=what id=what aria-live=polite></p><h2>Imagined result of each pulse</h2><table><thead><tr><th>First pulse<th>Goal score</tr></thead><tbody id=plans></tbody></table></div>
<div class=card style="margin-top:16px"><h2>Its belief about the motors</h2><canvas id=b width=800 height=190 role=img aria-label="Belief that the motors are strong, over time"></canvas>
<h2 style="margin-top:12px">How surprised it was</h2><canvas id=s width=800 height=190 role=img aria-label="Surprise over time"></canvas></div></div></div>
<p style="margin-top:20px">Gray stretch: camera off. Orange stretch: motors secretly at 40% strength. In __N__ practice episodes it was never told the motor strength. It sorted them into two kinds by itself, and __A__% matched the real setting.</p></main><script>
const D=__DATA__,S=D.steps,N=S.length,$=i=>document.getElementById(i),names=['None','Shoulder left','Shoulder right','Elbow left','Elbow right'];
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();let t=0,phase=0,run=0;
$('at').max=N-1;
function arm(g,p,color,w,alpha){const x=v=>v/4*15.6+0,y=v=>v/4*15.6+90;g.globalAlpha=alpha;g.strokeStyle=g.fillStyle=color;g.lineWidth=w;g.lineCap=g.lineJoin='round';
 g.beginPath();g.moveTo(x(128),y(128));g.lineTo(x(p[0]),y(p[1]));g.lineTo(x(p[2]),y(p[3]));g.stroke();for(const k of [0,2]){g.beginPath();g.arc(x(p[k]),y(p[k+1]),w*1.5,0,7);g.fill()}g.globalAlpha=1}
function trail(g,film,j,color,w,alpha,from){const x=v=>v/4*15.6,y=v=>v/4*15.6+90;g.globalAlpha=alpha;g.strokeStyle=color;g.lineWidth=w;g.beginPath();g.moveTo(x(from[2]),y(from[3]));film.forEach(p=>g.lineTo(x(p[2]),y(p[3])));g.stroke();g.globalAlpha=1}
function rival(s){let b=-1;s.plans.forEach((p,i)=>{if(i!=s.act&&(b<0||p.score>s.plans[b].score))b=i});return b}
function draw(){const s=S[t],g=$('c').getContext('2d'),now=t?S[t-1].real:s.real,after=phase>0;g.clearRect(0,0,1000,760);
 const lit=!s.dark;if(!lit){g.fillStyle=css('--ink');g.globalAlpha=.09;g.fillRect(0,0,1000,760);g.globalAlpha=1}
 g.strokeStyle=css('--line');g.lineWidth=2;g.setLineDash([8,10]);g.beginPath();g.arc(499,589,437,Math.PI*1.35,Math.PI*1.65);g.stroke();g.setLineDash([]);
 const belief=(t&&S[t-1].dark||s.dark)?(after?s.guess:(t?S[t-1].guess:[])):[];belief.forEach(p=>arm(g,p,css('--ghost'),3,.22));
 const r=rival(s),from=belief.length?belief[0]:now;
 for(const [i,c] of [[r,'--other'],[s.act,'--pick']]){s.plans[i].film.forEach(f=>trail(g,f,1,css(c),2.5,.35,from));s.plans[i].film.slice(0,3).forEach(f=>arm(g,f[f.length-1],css(c),4,.22))}
 arm(g,after?s.real:now,css('--ink'),11,lit?1:.35);
 g.fillStyle=css('--dim');g.font='28px system-ui';if(!lit)g.fillText('Lights off. It can only listen.',24,44);
 $('plans').innerHTML=s.plans.map((p,i)=>`<tr class="${i==s.act?'sel':''}"><td>${names[i]}${i==s.act?', chosen':''}<td>${(p.score/10).toFixed(1)}</tr>`).join('');
 const d=((s.plans[s.act].score-s.plans[r].score)/10).toFixed(1);
 let w=`It picks ${names[s.act].toLowerCase()=='none'?'no pulse':names[s.act].toLowerCase()}, which it expects to beat ${names[r].toLowerCase()=='none'?'no pulse':names[r].toLowerCase()} by ${d} points.`;
 if(s.dark)w+=' The camera is off, so it is tracking the arm by sound.';
 if(s.weakmotor)w+=s.strong<50?' It has worked out that the motors are weak.':' The motors were secretly weakened. It has not noticed yet.';
 $('what').textContent=w;$('at').value=t;$('clock').textContent=(t+1)+' / '+N;
 line('b',S.map(q=>q.strong),100,'strong','weak');line('s',S.map(q=>q.dark?null:q.bits/10),22,'','')}
function line(id,v,top,hi,lo){const g=$(id).getContext('2d'),W=800,H=190,L=84,x=i=>L+i/(N-1)*(W-L),y=q=>H-8-Math.min(1,q/top)*(H-16);g.clearRect(0,0,W,H);g.fillStyle=css('--ink');g.globalAlpha=.08;S.forEach((q,i)=>{if(q.dark)g.fillRect(Math.floor(x(i)),0,Math.floor(x(i+1))-Math.floor(x(i)),H)});g.fillStyle=css('--other');g.globalAlpha=.16;if(id=='b')S.forEach((q,i)=>{if(q.weakmotor)g.fillRect(Math.floor(x(i)),0,Math.floor(x(i+1))-Math.floor(x(i)),H)});g.globalAlpha=1;
 g.strokeStyle=css('--pick');g.lineWidth=4;g.beginPath();let pen=0;v.forEach((q,i)=>{if(q==null){pen=0;return}pen?g.lineTo(x(i),y(q)):g.moveTo(x(i),y(q));pen=1});g.stroke();g.strokeStyle=css('--ink');g.lineWidth=2;g.beginPath();g.moveTo(x(t),0);g.lineTo(x(t),H);g.stroke();
 g.fillStyle=css('--dim');g.font='24px system-ui';g.fillText(hi,0,26);g.fillText(lo,0,H-10)}
function go(k){t=Math.max(0,Math.min(N-1,k));phase=0;draw()}
function tick(){if(!run)return;if(!phase){phase=1;draw();setTimeout(tick,170)}else if(t<N-1){t++;phase=0;draw();setTimeout(tick,330)}else{run=0;$('play').textContent='Play'}}
$('play').onclick=()=>{run=!run;$('play').textContent=run?'Pause':'Play';if(run&&t==N-1)go(0);if(run)tick()};
$('next').onclick=()=>{run=0;$('play').textContent='Play';if(!phase){phase=1;draw()}else go(t+1)};$('prev').onclick=()=>{run=0;$('play').textContent='Play';go(t-1)};$('at').oninput=e=>{run=0;$('play').textContent='Play';go(+e.target.value)};
matchMedia('(prefers-color-scheme:dark)').onchange=draw;draw();
</script>"""

trace = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as f:
    facts = trace["facts"]
    agree = facts["hidden kind agrees with motor, per thousand"]
    f.write(PAGE.replace("__N__", f"{facts['pendulum episodes']:,}")
                .replace("__A__", f"{agree // 10}.{agree % 10}")
                .replace("__DATA__", json.dumps(trace, separators=(",", ":"))))
