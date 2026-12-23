"""Offline checks for 057 and 058 playback. Never train a model in this suite."""
from base64 import b64decode
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import unittest


PAGE = Path(__file__).with_name('swing-lab.html').read_text(encoding='utf-8')
IDS = re.findall(r' id="([a-zA-Z]+)"', PAGE)


def script(tag):
    return PAGE.split('id="'+tag+'">', 1)[1].split('</script>', 1)[0]


TAPE = json.loads(script('tape'))


class SwingViewer(unittest.TestCase):
    def test_self_contained(self):
        self.assertNotIn(' src=', PAGE)
        self.assertNotIn('fetch(', PAGE)
        self.assertIn('href="flight-lab.html"', PAGE)
        self.assertIn('/binary/FREE-RESULTS.md', PAGE)
        self.assertEqual(len(set(IDS)), len(IDS))
        self.assertEqual(PAGE.count('<script type="application/json" id="tape">'), 1)
        self.assertEqual(len(re.findall('<canvas ', PAGE)), 4)
        if TAPE:
            self.assertEqual({r['number'] for r in TAPE['studies']},
                             {f'{j:03d}' for j in range(54, 59)})
            self.assertEqual(TAPE['factor']['blocks'], 16)
            self.assertEqual(len(TAPE['worlds']), 32)
            for k in ('uniform', 'targeted'):
                self.assertEqual(len(TAPE['probes'][k]), 64)
            for w in TAPE['worlds']:
                ref = list(struct.iter_unpack('<hhb', b64decode(w['reference'], validate=True)))
                self.assertEqual(len(ref), 161)
                self.assertFalse(any(u for q, r, u in ref))
                for p in w['policies'].values():
                    rows = list(struct.iter_unpack('<hhb', b64decode(p['motion'], validate=True)))
                    self.assertEqual(len(rows), 261)
                    self.assertTrue(all(-20 <= u <= 20 for q, r, u in rows))
                    self.assertEqual(rows[-1][2], 0)
                    self.assertEqual(p['balanced'], p['stop'] is None)
                    self.assertFalse(p['settled'] and not p['balanced'])

    def run_player(self, fixture, checks):
        js = ('const ids='+json.dumps(IDS)+';\n'+MOCK+fixture+'\n'+script('player')+'\n'+checks)
        proc = subprocess.run(['node', '-'], input=js, text=True, capture_output=True, timeout=45)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2500:])

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to check controls offline')
    def test_playback(self):
        self.run_player(FIXTURE, CHECKS + FAILURE_CHECKS)
        if TAPE:
            self.run_player('get("tape").textContent='+json.dumps(script('tape'))+';', CHECKS)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to check missing recording')
    def test_reject_truncation(self):
        fail = 'assert.equal(get("error").hidden,false);assert(get("viewer").hidden)'
        self.run_player('get("tape").textContent="{}";', fail)
        self.run_player(FIXTURE+'const d=JSON.parse(get("tape").textContent);'
                        'd.worlds[0].reference="AAAA";get("tape").textContent=JSON.stringify(d);', fail)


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
get('mode').value='057';get('planToggle').checked=true;
get('signal').value='tilt';get('speed').value='1';
get('trace').clientWidth=get('probeChart').clientWidth=258;
"""


FIXTURE = r"""
// Synthetic frames, generated independently of the simulator, cover each stop label.
function packed(n,stop){
 const bytes=Buffer.alloc(n*5);
 for(let j=0;j<n;j++){
   const k=stop===null?j:Math.min(j,stop);
   bytes.writeInt16LE(Math.round(-31416*Math.max(0,160-k)/160),5*j);
   bytes.writeInt16LE(100+(k%12),5*j+2);
   bytes.writeInt8(n===161||j===n-1||j>=(stop??n)?0:j%2?20:-19,5*j+4);
 }
 return bytes.toString('base64');
}
const worlds=[];
for(const study of ['057','058']){
 const keys=study==='057'?['learned','coarse']:['refit','frozen','fresh'];
 for(let i=0;i<16;i++){
   const policies={};
   for(const key of [...keys,'swapped','oracle','open','no_hold','passive']){
     const stop=key==='open'?160:key==='swapped'?71:key==='no_hold'?195:null;
     policies[key]={motion:packed(261,stop),stop,overspeed:key==='swapped',balanced:stop===null,
                     settled:stop===null&&i>0};
   }
   worlds.push({study,index:i+1,system:1+Math.floor(i/4),mass:.4,kick:i%4<2?[0,0]:[.23,-.35],
                lengths:study==='057'?[.4,.3]:[.52,.37],policies,reference:packed(161,null)});
 }
}
const pairs=Array.from({length:64},(_,i)=>[-4+i/8,4-i/8]);
get('tape').textContent=JSON.stringify({dt:.02,worlds,factor:{hits:15,blocks:16},
  probes:{targeted:pairs,uniform:pairs.slice().reverse()},
  studies:Array.from({length:5},(_,j)=>({number:'0'+(54+j),slug:'0'+(54+j)+'-example',
    title:'Example',metric:'Pass',name:'Trial',control:'Control',rate:.83,baseline:.6,note:'Score'}))});
"""


CHECKS = r"""
function pick(id,value){get(id).value=String(value);get(id).onchange()}
function scrub(step){get('step').value=String(step);get('step').oninput()}
assert(!get('viewer').hidden);
assert.equal(get('studies').children.length,5);
for(const [i,row] of tape.studies.entries()){
 const [a,metric,score,note]=get('studies').children[i].children;
 assert(a.href.endsWith('/'+row.slug+'/report.md'));
 assert.equal(metric.textContent,row.metric);assert.equal(note.textContent,row.note);
 assert(score.children[0].textContent.endsWith(pct(row.rate)));
 assert(score.children[1].textContent.endsWith(pct(row.baseline)));
}
assert.equal(get('blocks').children.length,tape.factor.blocks);
assert.equal(get('blocks').children.filter(e=>e.className==='hit').length,tape.factor.hits);
for(let i=1;i<=64;i++){
 get('count').value=String(i);get('count').oninput();
 assert.equal(get('amount').textContent,i+' / 64');
 for(const key of ['targeted','uniform']){
  const pair=tape.probes[key][i-1].map(v=>fixed(v,2)).join(', ');
  assert(get('probeReadout').textContent.includes('('+pair+')'));
 }
}
const [base,mid,tip]=pose([Math.PI/2,-Math.PI/2],10,5,9,[.56,.34]);
assert(Math.abs(mid[0]-15.6)<1e-9&&Math.abs(mid[1]-5)<1e-9);
assert(Math.abs(tip[0]-15.6)<1e-9&&Math.abs(tip[1]-1.6)<1e-9);
assert.throws(()=>decode('AAAA',261));
for(const mode of ['057','058']){
 pick('mode',mode);assert.equal(get('trial').children.length,16);
 const group=tape.worlds.filter(w=>w.study===mode);
 const expected=group.find(w=>w.policies[primary(w)].settled)||group[0];
 assert.equal(world(),expected);assert.equal(rival(),mode==='057'?'open':'frozen');
 assert.equal(size(),260);assert.equal(frame,0);
 for(const opt of get('trial').children){
  pick('trial',opt.value);
  assert.equal(world().study,mode);
  assert.equal(world().plan.path.length,161);
  assert.equal(kicked(),(world().index-1)%4>=2);
  assert.equal(get('jump').disabled,!kicked());
  get('jump').click();assert.equal(frame,kicked()?80:0);
  scrub(0);get('planToggle').checked=true;get('planToggle').onchange();
  assert(!get('planError').hidden);assert(get('planError').textContent.endsWith('°'));
  scrub(159);assert.equal(stage(),'Swing-up');get('release').click();
  assert.equal(frame,160);assert.equal(stage(),'Balance');
  scrub(161);assert(get('planError').hidden);
  for(const on of [false,true]){
   get('planToggle').checked=on;get('planToggle').onchange();assert.equal(showPlan(),on);
   pick('signal','tilt');assert.equal(get('planLegend').hidden,!on);
   pick('signal','torque');assert(get('planLegend').hidden);
  }
  const options=get('method').children.map(c=>c.value);
  assert.deepEqual(options,Object.keys(world().policies).filter(k=>k!==mainKey()));
  for(const key of options){
   pick('method',key);
   const p=world().policies[key],raw=Buffer.from(p.motion,'base64');
   const limit=p.stop??260;
   assert.equal(p.path.length,261);assert.equal(p.torque.length,260);
   for(const j of [0,17,79,80,159,160,259]){
    assert.equal(p.path[j][0],raw.readInt16LE(j*5)/1e4);
    assert.equal(p.path[j][1],raw.readInt16LE(j*5+2)/1e4);
    assert.equal(p.torque[j],raw.readInt8(j*5+4)/4);
   }
   assert.equal(series(p,'torque').length,2*limit);
   assert.equal(series(p,'tilt').length,limit+1);
   scrub(limit);assert.equal(get('motorB').textContent,'—');
   assert.equal(get('stateB').className.includes('failed'),p.stop!==null);
   if(p.stop===null)assert.equal(get('stateB').textContent,p.settled?'Settled':'Held · unsettled');
   get('reset').click();assert.equal(frame,0);
   assert.equal(get('motorB').textContent,fixed(p.torque[0])+' N·m');
  }
  get('zoom').click();assert.equal(get('zoom')['aria-pressed'],String(zoom));
 }
}
for(const rate of ['0.1','0.25','0.5','1']){
 pick('speed',rate);get('play').click();callback(now-1);assert.equal(frame,0);
 now+=1000;callback(now);assert.equal(frame,Math.floor(Number(rate)/.02));
 get('play').click();assert.equal(callback,null);
 get('play').click();scrub(52);assert.equal(frame,52);assert.equal(callback,null);
 get('play').click();now+=100000;callback(now);assert.equal(frame,260);
 assert.equal(get('play').textContent,'Replay');assert.equal(callback,null);
}
get('play').click();pick('mode','057');assert.equal(callback,null);assert.equal(frame,0);
for(const key of ['armA','armB','trace','probeChart'])get(key).clientWidth=530;
resize();assert.equal(get('probeChart').width,1060);
"""


FAILURE_CHECKS = r"""
assert.equal(world().index,2);assert.equal(get('motorA').textContent,'-4.75 N·m');
pick('method','open');scrub(160);assert(get('stateB').textContent.includes('Missed hold'));
pick('method','swapped');scrub(71);assert(get('stateB').textContent.includes('Speed limit'));
pick('method','no_hold');scrub(195);assert(get('stateB').textContent.includes('Fell'));
assert.equal(get('stateA').textContent,'Balance');
"""


if __name__ == '__main__':
    unittest.main()
