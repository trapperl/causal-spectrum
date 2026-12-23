"""Exercise the self-contained player without training or running a simulator."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


PAGE = Path(__file__).with_name('flight-lab.html').read_text(encoding='utf-8')
IDS = re.findall(r' id="([A-Za-z]+)"', PAGE)


def script(tag):
    return PAGE.split('id="'+tag+'">', 1)[1].split('</script>', 1)[0]


TAPE = json.loads(script('tape'))


class FlightViewer(unittest.TestCase):
    def test_structure(self):
        self.assertNotIn(' src=', PAGE)
        self.assertNotIn('fetch(', PAGE)
        self.assertIn('href="balance-lab.html"', PAGE)
        self.assertEqual(len(IDS), len(set(IDS)))
        self.assertEqual(PAGE.count('<script type="application/json" id="tape">'), 1)
        for tag in ('step', 'scatter', 'armA', 'armB', 'mode', 'trial', 'play'):
            self.assertIn(tag, IDS)
        if TAPE:
            self.assertEqual(len(TAPE['gravity']), 128)
            self.assertEqual(len(TAPE['weights']), 128)
            self.assertEqual({w['study'] for w in TAPE['worlds']}, {'050', '052'})
            self.assertEqual(len(TAPE['worlds']), 8)
            self.assertEqual({r['number'] for r in TAPE['studies']},
                             {f'{i:03d}' for i in range(45, 54)})

    def exercise(self, fixture, checks):
        data = 'const ids=' + json.dumps(IDS) + ';\n'
        js = data + MOCK + fixture + '\n' + script('player') + '\n' + checks
        proc = subprocess.run(['node', '-'], input=js, text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2300:])

    @unittest.skipUnless(shutil.which('node'), 'Node.js needed to run the player offline')
    def test_controls_and_phase_changes(self):
        self.exercise(FIXTURE, CHECKS + FAILURE_CHECKS)
        if TAPE:
            self.exercise('get("tape").textContent='+json.dumps(script('tape'))+';', CHECKS)

    @unittest.skipUnless(shutil.which('node'), 'Node.js needed to check missing data')
    def test_incomplete_download(self):
        self.exercise('get("tape").textContent="{}";',
                      'assert(get("viewer").hidden);assert.equal(get("error").hidden,false)')


MOCK = r"""
'use strict';
const assert=require('assert').strict, elements=new Map();
const finite=(...values)=>values.forEach(v=>assert(Number.isFinite(v)));
const ctx=new Proxy({lineTo:finite,moveTo:finite,arc:finite,rect:finite,fillRect:finite,
 clearRect:finite,setTransform:finite,fillText:(s,x,y)=>finite(x,y)},
 {get:(o,k)=>o[k]||(()=>{})});
function node(){
 return {clientWidth:125,clientHeight:147,children:[],append(...a){this.children.push(...a)},
   replaceChildren(...a){this.children=a},setAttribute(k,v){this[k]=v},
   click(){if(!this.disabled)this.onclick()},getContext:()=>ctx};
}
function get(id){
 assert(ids.includes(id),'unknown id '+id);
 if(!elements.has(id))elements.set(id,node());
 return elements.get(id);
}
let now=0, callback=null, resize=null;
function requestAnimationFrame(fn){callback=fn;return 1}
function cancelAnimationFrame(token){assert.equal(token,1);callback=null}
const window={devicePixelRatio:2,addEventListener:(key,fn)=>{if(key==='resize')resize=fn}};
const performance={now:()=>now};
const document={getElementById:get,createElement:node};
get('bodyIndex').value='1';get('mode').value='050';get('signal').value='tilt';get('speed').value='1';
get('scatter').clientWidth=get('trace').clientWidth=244;
"""


FIXTURE = r"""
// Deliberately artificial paths cover distinct terminal statuses and angle wrapping.
const worlds=[];
for(const number of ['050','052']){
 const launch=number==='050', n=launch?240:200;
 for(let j=0;j<4;j++){
  const policies={};
  const keys=launch?['library','nominal','open','no_hold','fit','oracle']:
                    ['learned','nominal','kinematic','oracle','passive'];
  for(const key of keys){
   const stop=key==='open'?140:key==='fit'?64:key==='passive'?18:key==='no_hold'?149:null;
   const path=Array.from({length:n+1},(_,i)=>[launch?Math.PI*(1-Math.min(i,140)/140):.01,0]);
   if(stop!==null)for(let i=stop;i<=n;i++)path[i]=[.38,0];
   const torque=Array.from({length:n},(_,i)=>i<(stop??n)?1:0);
   policies[key]={path,torque,stop,overspeed:key==='fit',balanced:stop===null,
                  settled:stop===null&&key!=='nominal'};
  }
  worlds.push({study:number,index:j+1,kick:j<2?[0,0]:[.27,-.31],mass:.33,policies});
 }
}
get('tape').textContent=JSON.stringify({dt:.02,worlds,
 studies:Array.from({length:9},(_,i)=>({number:'0'+(45+i),slug:'0'+(45+i)+'-study',
   title:'Example',metric:'Hold',name:'A',control:'B',rate:.56,baseline:.73,note:'Paired'})),
 gravity:[{truth:3,mechanical:3.1,calibrated:3.2},{truth:14,mechanical:13.9,calibrated:13.6}]});
"""


CHECKS = r"""
function pick(key,value){get(key).value=String(value);get(key).onchange()}
function scrub(t){get('step').value=String(t);get('step').oninput()}
assert(!get('viewer').hidden);
if(tape.weights){
 assert(!get('coupling').hidden);
 assert.equal(get('medianRatio').textContent,'2.003 to 1');
 assert.equal(get('nearTwo').textContent,'115 of 128');
 for(const i of [0,60,127]){
    get('bodyIndex').value=String(i+1);get('bodyIndex').oninput();
    const [a,b]=tape.weights[i];
    assert.equal(get('sampleRatio').textContent,(a/b).toFixed(3)+' to 1');
 }
}
assert.equal(get('studies').children.length,9);
for(const [i,r] of tape.studies.entries()){
 const [a,metric,score,note]=get('studies').children[i].children;
 assert(a.href.endsWith('/'+r.slug+'/report.md'));assert.equal(metric.textContent,r.metric);
 assert.equal(note.textContent,r.note);assert(score.children[0].textContent.endsWith(pct(r.rate)));
 assert(score.children[1].textContent.endsWith(pct(r.baseline)));
}
for(const k of ['mechanical','calibrated']){
 const mae=tape.gravity.reduce((s,p)=>s+Math.abs(p[k]-p.truth),0)/tape.gravity.length;
 assert.equal(get(k+'Error').textContent,mae.toFixed(3)+' m/s²');
}
const down=pose([Math.PI,0],0,0,7), elbow=pose([Math.PI/2,-Math.PI/2],0,0,7);
assert(Math.abs(down[2][1]-7)<1e-8);
assert(Math.abs(elbow[2][0]-4)<1e-8&&Math.abs(elbow[2][1]+3)<1e-8);
assert(Math.abs(wrap(2*Math.PI-.11)+.11)<1e-9);
for(const m of ['050','052']){
 pick('mode',m);assert.equal(get('trial').children.length,4);
 const launch=m==='050';
 assert.equal(size(),launch?240:200);
 assert.equal(get('release').hidden,!launch);
 for(const opt of get('trial').children){
   pick('trial',opt.value);assert.equal(frame,0);assert.equal(world().study,m);
   assert.equal(get('jump').disabled,!kicked());
   get('jump').click();assert.equal(frame,kicked()?(launch?70:100):0);
   if(launch){scrub(139);assert.equal(stage(),'Swing-up');get('release').click();assert.equal(frame,140)}
   assert.equal(stage(),'Balance');
   const keys=get('method').children.map(child=>child.value);
   assert.deepEqual(keys,Object.keys(world().policies).filter(k=>k!==mainKey()));
   for(const key of keys){
     pick('method',key);
     const item=world().policies[key],last=item.stop??size();
     for(const mode of ['tilt','torque']){
       pick('signal',mode);get('zoom').click();
       assert.equal(get('zoom')['aria-pressed'],String(zoom));
       assert.equal(series(item,mode).length,mode==='tilt'?last+1:2*last);
     }
     scrub(last);assert.equal(get('motorB').textContent,'—');
     assert.equal(get('stateB').className.includes('failed'),item.stop!==null);
     get('reset').click();assert.equal(frame,0);
     assert.equal(get('motorB').textContent,fixed(item.torque[0])+' N·m');
   }
 }
}
for(const rate of ['0.1','0.25','0.5','1']){
 pick('speed',rate);get('play').click();callback(now-1);assert.equal(frame,0);
 now+=1000;callback(now);assert.equal(frame,Math.floor(Number(rate)/.02));
 get('play').click();assert.equal(callback,null);
 get('play').click();scrub(16);assert.equal(frame,16);assert.equal(callback,null);
 get('play').click();now+=100000;callback(now);assert.equal(frame,size());
 assert.equal(get('play').textContent,'Replay');assert.equal(callback,null);
}
get('play').click();pick('mode','050');assert.equal(callback,null);assert.equal(frame,0);
for(const key of ['armA','armB','trace','scatter'])get(key).clientWidth=520;
resize();assert.equal(get('scatter').width,1040);
"""


FAILURE_CHECKS = r"""
pick('method','open');scrub(140);assert(get('stateB').textContent.includes('Missed hold'));
pick('method','fit');scrub(64);assert(get('stateB').textContent.includes('Speed limit'));
pick('method','nominal');scrub(240);assert(get('stateB').textContent.includes('unsettled'));
pick('method','no_hold');scrub(149);assert(get('stateB').textContent.includes('Fell'));
assert.equal(get('stateA').textContent,'Balance');
"""


if __name__ == '__main__':
    unittest.main()
