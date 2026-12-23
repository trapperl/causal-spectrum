"""Check the 025 replay tape and exercise playback without network access."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest

PAGE = Path(__file__).with_name('cumulative-lab.html')
ARMS = {'live', 'cold', 'frozen', 'recent', 'raw'}
FAMILIES = ('A', 'B', 'C', 'D', 'D2', 'E', 'F', 'A')


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


class CumulativeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding='utf-8')
        cls.tape = json.loads(script(cls.page, 'tape'))

    def test_study(self):
        self.assertNotIn(' src=', self.page)
        self.assertIn('href="scientist-lab.html"', self.page)
        self.assertIn('/binary-causal-spectrum/results/025-cumulative-library/report.md', self.page)
        points = self.tape['checkpoints']
        self.assertEqual([p['t'] for p in points], list(range(0, 257, 32)))
        for p in points:
            for name in ('rates', 'mix', 'original', 'speed'):
                values = p[name]
                self.assertEqual(set(values), ARMS)
                lo, hi = (1, 5) if name == 'speed' else (0, 1)
                self.assertTrue(all(lo <= x <= hi for x in values.values()))
                if p['t'] == 0:
                    self.assertEqual(len(set(values.values())), 1)
                self.assertEqual(values['cold'], points[0][name]['cold'])
                if p['t'] <= 128:
                    self.assertEqual(values['live'], values['frozen'])
                else:
                    self.assertEqual(values['frozen'], points[4][name]['live'])
        curves = self.tape['curves']
        self.assertEqual(curves['live']['rates'], [points[j]['rates']['live'] for j in (0, 2, 4)])
        for row in curves.values():
            a, b, c = row['rates']
            self.assertAlmostEqual(c-2*b+a, row['second_difference']['mean'], places=7)
        self.assertTrue(self.tape['summary'])
        for row in self.tape['summary']:
            self.assertTrue(row['metric'])
            self.assertEqual(set(row['rates']), ARMS)
            self.assertTrue(all(0 <= v <= 1 for v in row['rates'].values()))

    def test_history(self):
        events = self.tape['events']
        self.assertEqual(len(events), 256)
        last, seen = {}, set()
        for i, e in enumerate(events):
            self.assertEqual(e['t'], i+1)
            self.assertEqual(e['kind'], FAMILIES[i//32])
            self.assertTrue(e['phase'])
            self.assertEqual(e['phase'], events[i//32*32]['phase'])
            self.assertEqual(set(e['hits']), ARMS)
            self.assertTrue(all(type(n) is int and 0 <= n <= 128 for n in e['hits'].values()))
            if i < 128:
                self.assertEqual(e['hits']['live'], e['hits']['frozen'])
            action, ident, removed, op = e['action'], e['id'], e['removed'], e['op']
            self.assertIn(action, ('add', 'revise', 'evict', 'skip', 'retain'))
            if action == 'evict':
                self.assertEqual(len(last), 4)
                self.assertEqual(removed, min(last, key=last.get))
                del last[removed]
            else:
                self.assertEqual(removed, 0)
            if action == 'skip':
                self.assertEqual(ident, 0)
            elif action in ('retain', 'revise'):
                self.assertIn(ident, last)
            else:
                self.assertGreater(ident, 0)
                self.assertNotIn(ident, seen)
                seen.add(ident)
            if ident:
                last[ident] = i+1
            self.assertLessEqual(len(last), 4)
            if action in ('skip', 'retain'):
                self.assertIsNone(op)
                continue
            self.assertEqual(op['id'], ident)
            self.assertTrue(1 <= len(op['coef']) <= 6)
            self.assertTrue(0 <= op['denom'] <= 64)
            self.assertTrue(all(math.isfinite(x) and abs(x) <= 1e6 for x in op['coef']))
            for j in range(33):
                z = j/32
                p = sum(a*z**(2*k) for k, a in enumerate(op['coef']))
                self.assertLessEqual(abs(z*(1-z*z)*p/(1+op['denom']*z*z)), 2)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to exercise playback')
    def test_player(self):
        ids = re.findall(r' id="([a-zA-Z]+)"', self.page)
        self.assertEqual(len(ids), len(set(ids)))
        source = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
                  + 'get("tape").textContent=' + json.dumps(script(self.page, 'tape')) + ';\n'
                  + 'get("signal").value="12";get("speed").value="4";\n'
                  + script(self.page, 'player') + '\n' + CHECKS)
        result = subprocess.run(['node', '-'], input=source, text=True,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr[-1800:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
const nodes=new Map();
const check=(...a)=>a.forEach(v=>assert(Number.isFinite(v)));
const stub=new Proxy({lineTo:check,moveTo:check,arc:check,fillText:(s,x,y)=>check(x,y)},
  {get:(obj,k)=>obj[k]||(()=>{})});
const element=()=>({children:[],style:{setProperty(){}},append(...args){this.children.push(...args)},
  replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},click(){this.onclick()},
  set id(value){nodes.set(value,this)},clientWidth:285,clientHeight:200,getContext:()=>stub});
function get(id){
  assert(nodes.has(id)||ids.includes(id),'unknown control '+id);
  if(!nodes.has(id))nodes.set(id,element());
  return nodes.get(id);
}
const window={addEventListener(){},devicePixelRatio:1.5};
const document={getElementById:get,createElement:element};
let tick=null,delay=0;
function setInterval(fn,ms){assert.equal(tick,null);tick=fn;delay=ms;return 1}
function clearInterval(id){assert.equal(id,1);tick=null}
"""

CHECKS = r"""
assert.equal(frame,256);assert(el('step').disabled);
assert.equal(el('phase').children.length,9);
assert.equal(el('checkpoint').children.length,9);
assert.equal(el('scores').children.length,tape.summary.length);
assert.equal(el('ablation').children.length,2);
for(const [j,key] of ['live','no_pairs'].entries()){
  const cells=el('ablation').children[j].children;
  for(const [i,v] of tape.curves[key].rates.entries())assert.equal(cells[i+1].textContent,pct(v));
}
for(const [i,item] of tape.summary.entries()){
  const cells=el('scores').children[i].children;
  assert.equal(cells[0].textContent,item.metric);
  for(const [j,k] of keys.entries())assert.equal(cells[j+1].textContent,pct(item.rates[k]));
}
el('play').click();assert.equal(frame,0);assert(el('back').disabled);assert(el('examine').hidden);
tick();assert.equal(frame,1);
el('speed').value='8';el('speed').onchange();assert.equal(delay,125);
el('memoryPlay').click();assert.equal(tick,null);
el('back').click();assert.equal(frame,0);
el('step').click();assert.equal(frame,1);
el('reset').click();assert.equal(frame,0);
el('memoryPlay').click();
const model=new Map();
for(const e of tape.events){
  tick();assert.equal(frame,e.t);
  assert.equal(el('event').textContent,describe(e));
  assert.equal(el('phase').value,String(1+32*Math.floor((frame-1)/32)));
  assert.equal(el('timeline').value,String(frame));
  assert.equal(el('at').textContent,'At '+32*Math.floor(frame/32));
  assert.equal(el('recent').children.length,Math.min(6,frame));
  if(e.removed)model.delete(e.removed);
  if(e.op)model.set(e.id,e.op);
  assert.equal(banks[frame].filter(Boolean).length,model.size);
  for(const [j,op] of banks[frame].entries()){
    if(!op)continue;
    const record=model.get(op.id);
    assert(record);
    assert.deepEqual(op.coef,record.coef);
    assert.equal(op.denom,record.denom);
    const card=el('bank').children[j];
    assert.equal(card.children[0].children[0].textContent,'G'+op.id);
    assert.equal(card.children[2].textContent,'P(z) = '+polynomial(op.coef));
    assert.equal(card.className==='changed',Boolean(e.op&&e.id===op.id));
    for(const [k,z] of grid.entries()){
      const p=record.coef.reduce((sum,a,n)=>sum+a*z**(2*n),0);
      assert(Math.abs(op.curve[k]-z*(1-z*z)*p/(1+record.denom*z*z))<1e-8);
    }
  }
}
assert.equal(tick,null);assert.equal(frame,256);
el('recent').children[3].click();assert.equal(frame,253);
for(const i of [12,-32,32,0,-5]){
  el('signal').value=String(i);el('signal').oninput();
  for(const [j,op] of banks[frame].entries())if(op)
    assert(el('value'+j).textContent.endsWith(num(correction(op,i/32),4)));
}
el('timeline').value='42';el('timeline').oninput();assert.equal(frame,42);
el('nextEdit').click();assert.equal(frame,tape.events.find(e=>e.t>42 && e.op).t);
const target=frame;
el('prevEdit').click();assert.equal(frame,tape.events.filter(e=>e.t<target && e.op).pop().t);
const changes=tape.events.filter(e=>e.action==='add'||e.action==='evict');
assert.equal(el('changes').children.length,changes.length);
for(const [j,e] of changes.entries()){
  el('changes').children[j].click();assert.equal(frame,e.t);
  assert.equal(el('changes').children[j]['aria-pressed'],'true');
}
for(const option of el('phase').children){
  el('phase').value=option.value;el('phase').onchange();assert.equal(frame,Number(option.value));
}
for(const [name,[id]] of Object.entries(metrics)){
  el(id).click();assert.equal(metric,name);
  for(const [i,p] of tape.checkpoints.entries()){
    el('checkpoint').children[i].click();assert.equal(frame,p.t);
    for(const k of keys){
      const value=p[name][k];
      const [button,current,change,late]=rows[k];
      assert.equal(current.textContent,name==='speed'?num(value,2):pct(value));
      assert.equal(change.textContent,delta(value-tape.checkpoints[0][name][k]));
      assert.equal(late.textContent,i<4?'—':delta(value-tape.checkpoints[4][name][k]));
    }
  }
}
el('chart').onclick({offsetX:157});assert.equal(frame,128);
rows.live[0].click();assert(hidden.has('live'));
rows.live[0].click();assert(!hidden.has('live'));
"""


if __name__ == '__main__':
    unittest.main()
