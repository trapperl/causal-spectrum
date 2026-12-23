"""Exercise the embedded balance replay without retraining or making network calls."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest


def script(page, tag):
    return page.split('id="'+tag+'">', 1)[1].split('</script>', 1)[0]


PAGE = Path(__file__).with_name('balance-lab.html').read_text(encoding='utf-8')
TAPE = json.loads(script(PAGE, 'tape'))


class Playback(unittest.TestCase):
    def test_recording(self):
        self.assertNotIn(' src=', PAGE)
        self.assertIn('href="batch-lab.html"', PAGE)
        self.assertEqual(set(s['number'] for s in TAPE['studies']), {f'{i:03}' for i in range(35,45)})
        for report in TAPE['studies']:
            self.assertTrue(report['title'] and report['note'] and report['metric'])
            self.assertTrue(report['slug'].startswith(report['number']+'-'))
            for name in ('rate', 'baseline'):
                self.assertTrue(0 <= report[name] <= 1)
        conditions = set()
        for w in TAPE['worlds']:
            conditions.add((w['changed'], any(w['kick'])))
            self.assertEqual(set(w['policies']), {'learned','passive','swapped','oracle','nominal'})
            for name, p in w['policies'].items():
                self.assertEqual(len(p['torque']), len(p['path'])-1)
                self.assertEqual(p['path'][0], w['policies']['learned']['path'][0])
                self.assertTrue(all(abs(t) <= TAPE['torqueLimit'] for t in p['torque']))
                if name == 'passive':
                    self.assertFalse(any(p['torque']))
                for row in p['path']:
                    self.assertTrue(len(row) == 4 and all(math.isfinite(v) for v in row))
                tilt = [max(abs(q),abs(q+r)) for q,r,*_ in p['path']]
                self.assertEqual(max(tilt) <= TAPE['limit'], p['balanced'])
                self.assertEqual(p['balanced'] and max(tilt[-50:]) <= .08, p['settled'])
                if not p['balanced']:
                    j = next(i for i,x in enumerate(tilt) if x > TAPE['limit'])
                    self.assertFalse(any(p['torque'][j:]))
                    self.assertTrue(all(x == p['path'][j] for x in p['path'][j:]))
        self.assertEqual(len(conditions), 4)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required for offline interaction checks')
    def test_ui(self):
        ids = re.findall(r' id="([a-zA-Z]+)"', PAGE)
        self.assertEqual(len(ids), len(set(ids)))
        js = (MOCK + '\nconst ids='+json.dumps(ids)+';\n'
              +'get("tape").textContent='+json.dumps(script(PAGE,'tape'))+';\n'
              +'get("method").value="nominal";get("signal").value="tip";get("speed").value="0.5";\n'
              +script(PAGE, 'player')+'\n'+CHECK)
        proc = subprocess.run(['node', '-'], input=js, text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1800:])


MOCK = r"""
'use strict';
const assert=require('assert').strict, nodes = new Map();
const finite=(...values)=>values.forEach(v=>assert(Number.isFinite(v)));
const canvas = new Proxy({lineTo:finite,moveTo:finite,arc:finite,rect:finite,fillText:(s,x,y)=>finite(x,y)},
 {get:(o,k)=>o[k]||(()=>{})});
const element=()=>({children:[],append(...args){this.children.push(...args)},
 setAttribute(k,v){this[k]=v},click(){this.onclick()},clientWidth:145,clientHeight:168,getContext:()=>canvas});
function get(id){
 assert(ids.includes(id),'unknown control '+id);
 if(!nodes.has(id))nodes.set(id,element());
 return nodes.get(id);
}
let callback=null, resize, now=0;
function requestAnimationFrame(f){callback=f;return 1}
function cancelAnimationFrame(handle){assert.equal(handle,1);callback=null}
const performance={now:()=>now};
const window={devicePixelRatio:2,addEventListener(_,fn){resize=fn}};
const document={getElementById:get,createElement:element};
"""


CHECK = r"""
assert(!get('viewer').hidden);
assert.equal(get('studies').children.length,tape.studies.length);
for(const [i,r] of tape.studies.entries()){
 const [a,metric,score,note]=get('studies').children[i].children;
 assert(a.href.endsWith('/'+r.slug+'/report.md'));
 assert.equal(metric.textContent,r.metric);assert.equal(note.textContent,r.note);
 assert(score.children[0].textContent.endsWith(pct(r.rate)));
 assert(score.children[1].textContent.endsWith(pct(r.baseline)));
}
const [base,mid,tip]=pose([Math.PI/2,-Math.PI/2],0,0,7);
assert(Math.abs(mid[0]-4)<1e-9 && Math.abs(mid[1])<1e-9);
assert(Math.abs(tip[0]-4)<1e-9 && Math.abs(tip[1]+3)<1e-9);
assert.equal(get('trial').children.length,tape.worlds.length);
assert(kicked(world())&&!world().changed);
for(const [i,w] of tape.worlds.entries()){
 get('trial').value=String(i);get('trial').onchange();
 assert.equal(index,i);assert.equal(frame,0);
 assert.equal(get('jump').disabled,!kicked(w));
 if(kicked(w)){ get('jump').click();assert.equal(frame,tape.kickAt) }
 for(const name of Object.keys(names)){
  get('method').value=name;get('method').onchange();
  for(const signal of ['base','tip','torque']){
   get('signal').value=signal;get('signal').onchange();get('zoom').click();
   assert.equal(get('zoom')['aria-pressed'],String(zoom));
   const p=w.policies[name], end=exitStep(p)??size();
   assert.equal(series(p,signal).length,signal==='torque'?2*end:end+1);
  }
  get('step').value=String(size());get('step').oninput();
  assert.equal(get('stateB').textContent.startsWith('Exited'),!w.policies[name].balanced);
  get('reset').click();assert.equal(frame,0);
 }
}
for(const rate of ['0.1','0.25','0.5','1']){
 get('speed').value=rate;get('speed').onchange();get('play').click();
 callback(now-1);assert.equal(frame,0);
 now+=1000;callback(now);assert.equal(frame,Math.floor(Number(rate)/tape.dt));
 get('play').click();assert.equal(callback,null);
 get('play').click();get('step').value='17';get('step').oninput();
 assert.equal(callback,null);assert.equal(frame,17);
 get('play').click();now+=100000;callback(now);
 assert.equal(callback,null);assert.equal(frame,size());assert.equal(get('play').textContent,'Replay');
}
for(const key of ['armA','armB','trace']) get(key).clientWidth=500;
resize();
"""


if __name__ == '__main__':
    unittest.main()
