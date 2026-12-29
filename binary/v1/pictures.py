"""Turn `v1 draw` output into one self-contained page: python3 pictures.py art.json page.html

The page contains pictures learned from the training photos. Keep it on this computer.
"""
import json
import sys

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>World Model V1: pictures</title>
<style>
:root{color-scheme:light dark;--bg:#f6f5f1;--ink:#1d1f21;--soft:#62666b}
@media(prefers-color-scheme:dark){:root{--bg:#16181a;--ink:#eceae4;--soft:#9ea3a8}}
body{margin:0 auto;max-width:980px;padding:28px 20px 60px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:26px;margin:0 0 6px}h2{font-size:19px;margin:34px 0 4px}p{margin:0 0 12px;color:var(--soft)}
.row{display:grid;grid-template-columns:repeat(8,1fr);gap:6px}
.four{display:grid;grid-template-columns:repeat(4,1fr);gap:6px 10px;max-width:620px;margin-bottom:14px}
canvas{width:100%;display:block;border-radius:4px}small{color:var(--soft)}
@media(max-width:560px){.row{grid-template-columns:repeat(4,1fr)}}
</style><h1>What the model draws</h1>
<p>Every picture below is drawn from a name alone, 32 cells across. Each stays a quarter closer to its kind than a true sample would.</p>
<div id="drawn"></div><h2>New photos</h2>
<p>None of these were used for training. Left to right: the photo, what the model keeps of it, the right half hidden and filled in, and the name it chose.</p>
<div id="seen"></div>
<script>
const A=__DATA__,N=["cat","dog","wild animal"],$=i=>document.getElementById(i);
function pic(h){const c=document.createElement("canvas"),s=document.createElement("canvas");s.width=s.height=32;
const x=s.getContext("2d"),d=x.createImageData(32,32);
for(let i=0;i<1024;i++){const v=parseInt(h.substr(2*i,2),16);d.data.set([v,v,v,255],4*i)}x.putImageData(d,0,0);
c.width=c.height=192;const y=c.getContext("2d");y.imageSmoothingQuality="high";y.drawImage(s,0,0,192,192);return c}
N.forEach((n,k)=>{const h=document.createElement("h2"),r=document.createElement("div");h.textContent=n[0].toUpperCase()+n.slice(1);r.className="row";
A.drawn.slice(k*16,k*16+16).forEach(p=>r.append(pic(p)));$("drawn").append(h,r)});
A.finished.forEach(f=>{const r=document.createElement("div"),t=document.createElement("div"),b=f.belief.indexOf(Math.max(...f.belief));r.className="four";
t.innerHTML=`<b>${N[b]}</b><br><small>${b===f.name?"right":"wrong, it is a "+N[f.name]}, ${(f.belief[b]/10).toFixed(0)}% sure</small>`;
r.append(pic(f.real),pic(f.recall),pic(f.half),t);$("seen").append(r)});
</script>"""

art = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as page:
    page.write(PAGE.replace("__DATA__", json.dumps(art, separators=(",", ":"))))
