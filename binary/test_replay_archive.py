"""Validate the 026 replay, reconstruct goal motion and exercise all 512 steps."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest


PAGE = Path(__file__).with_name('archive-lab.html')
ARMS = {'gate', 'active', 'wide', 'forced', 'cold', 'recent'}


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


class ArchiveReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding='utf-8')
        cls.tape = json.loads(script(cls.page, 'tape'))

    def test_metadata(self):
        self.assertNotIn(' src=', self.page)
        self.assertIn('href="cumulative-lab.html"', self.page)
        self.assertIn('/binary-causal-spectrum/results/026-equation-archive/report.md', self.page)
        self.assertTrue(self.tape['summary'])
        for row in self.tape['summary']:
            self.assertTrue(row['metric'])
            self.assertEqual(set(row['rates']), ARMS)
            self.assertTrue(all(0 <= v <= 1 for v in row['rates'].values()))

    def test_memory(self):
        events = self.tape['events']
        self.assertEqual(len(events), 256)
        last, saved, seen = {}, [], set()
        for i, e in enumerate(events):
            self.assertEqual(e['t'], i+1)
            self.assertEqual(e['family'], 'ABCDEFGH'[i//32])
            action, ident, removed, op = e['action'], e['id'], e['removed'], e['op']
            self.assertIn(action, ('add', 'revise', 'evict', 'skip', 'retain'))
            if action == 'evict':
                self.assertEqual(len(last), 4)
                self.assertEqual(removed, min(last, key=last.get))
                del last[removed]
                saved = (saved+[removed])[-4:]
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
            self.assertFalse(set(last).intersection(saved))
            if action in ('skip', 'retain'):
                self.assertIsNone(op)
                continue
            self.assertEqual(op['id'], ident)
            self.assertTrue(1 <= len(op['coef']) <= 6)
            self.assertTrue(0 <= op['denom'] <= 64)
            self.assertTrue(all(math.isfinite(x) and abs(x) <= 1e6 for x in op['coef']))
        for row in self.tape['tests']:
            if saved:
                self.assertIn(row['candidate'], saved)
            else:
                self.assertEqual(row['candidate'], 0)
                self.assertFalse(row['accepted'] or row['second'])

    def test_controls(self):
        tests = self.tape['tests']
        families = dict(active='EFGH', novel='X', changed='ABCD', **{'return': 'ABCD'})
        self.assertEqual(Counter(t['kind'] for t in tests), dict.fromkeys(families, 64))
        for i, t in enumerate(tests):
            self.assertEqual(t['t'], i+1)
            self.assertIn(t['family'], families[t['kind']])
            self.assertEqual(set(t['hits']), ARMS)
            self.assertIs(type(t['accepted']), bool)
            self.assertIs(type(t['second']), bool)
            self.assertTrue(all(type(n) is int and 0 <= n <= 64 for n in t['hits'].values()))
            self.assertEqual(t['hits']['gate'], t['hits']['forced' if t['accepted'] else 'active'])
            for values in (t['truth'], t['prediction']):
                self.assertEqual(len(values), 33)
                self.assertTrue(all(math.isfinite(v) and abs(v) <= 3 for v in values))
            self.assertEqual(len(t['actions']), 4)
            self.assertTrue(math.isfinite(t['target']))
            x = z = 0.
            for push in t['actions']:
                self.assertIn(push, (-1., -.5, 0., .5, 1.))
                z = (z+push)/2
                self.assertEqual(abs(z)*32, int(abs(z)*32))
                x += t['truth'][int(abs(z)*32)]*((z > 0)-(z < 0))
            self.assertAlmostEqual(x, t['actual'], delta=5e-6)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to exercise playback')
    def test_player(self):
        ids = re.findall(r' id="([a-zA-Z]+)"', self.page)
        self.assertEqual(len(ids), len(set(ids)))
        source = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
                  + 'get("tape").textContent=' + json.dumps(script(self.page, 'tape')) + ';\n'
                  + 'get("speed").value="4";\n'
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
assert.equal(banks.length,257);
assert.equal(frame,marks.recall[0]||257);
assert.equal(el('scores').children.length,tape.summary.length);
for(const [i,item] of tape.summary.entries()){
  const cells=el('scores').children[i].children;
  assert.equal(cells[0].textContent,item.metric);
  for(const [j,k] of keys.entries())assert.equal(cells[j+1].textContent,pct(item.rates[k]));
}
el('train').click();assert.equal(frame,0);assert(el('back').disabled);assert(el('equation').hidden);
el('test').click();assert.equal(frame,257);
el('play').click();tick();assert.equal(frame,258);
el('speed').value='8';el('speed').onchange();assert.equal(delay,125);
el('play').click();assert.equal(tick,null);
el('back').click();assert.equal(frame,257);
el('step').click();assert.equal(frame,258);
el('reset').click();assert.equal(frame,0);
el('play').click();
const live=new Map(),saved=[];
for(const e of tape.events){
  tick();assert.equal(frame,e.t);assert(el('detail').hidden);
  assert.equal(el('event').textContent,describe(e));
  assert.equal(el('timeline').value,String(frame));
  if(e.removed){
    saved.push(live.get(e.removed));if(saved.length>4)saved.shift();live.delete(e.removed);
  }
  if(e.op)live.set(e.id,e.op);
  for(const [bank,records,panel] of [[banks[frame].live,[...live.values()],'working'],
                                    [banks[frame].archive,saved,'stored']]){
    assert.equal(bank.length,records.length);
    assert.equal(el(panel).children.length,4);
    for(const [j,op] of bank.entries()){
      const record=records[j];
      assert.equal(op.id,record.id);
      assert.deepEqual(op.coef,record.coef);
      assert.equal(op.denom,record.denom);
      const card=el(panel).children[j];
      assert.equal(card.children[0].children[0].textContent,'G'+op.id);
      for(const [k,z] of grid.entries()){
        const p=record.coef.reduce((sum,a,n)=>sum+a*z**(2*n),0);
        assert(Math.abs(op.curve[k]-z*(1-z*z)*p/(1+record.denom*z*z))<1e-8);
      }
    }
  }
}
for(const e of tape.tests){
  tick();assert.equal(frame,256+e.t);assert(!el('detail').hidden);
  assert.equal(el('timeline').value,String(frame));
  assert.equal(el('first').textContent,choice(e.accepted));
  assert.equal(el('second').textContent,choice(e.second));
  assert.equal(el('errorPx').textContent.endsWith('Hit'),Math.abs(e.actual-e.target)<=.1);
  assert(Math.abs(path(e.truth,e.actions)[4]-e.actual)<5e-6);
  for(const [i,k] of keys.entries())
    assert.equal(el('compare').children[i].children[1].textContent,String(e.hits[k]));
  for(const b of el('stored').children){
    if(b.disabled)continue;
    assert.equal((b.className||'').startsWith('offer'),Number(b.value)===e.candidate);
    assert.equal(b['aria-pressed'],String(Number(b.value)===e.candidate));
  }
}
assert.equal(tick,null);assert(el('step').disabled);
el('play').click();assert.equal(frame,257);el('play').click();
for(const [button,list] of Object.entries(marks)){
  assert.equal(el(button).disabled,!list.length);
  if(!list.length)continue;
  for(const at of [0,list[0],list[list.length-1],512]){
    go(at);el(button).click();assert.equal(frame,list.find(n=>n>at)||list[0]);
  }
}
for(const b of el('jumps').children){
  b.click();assert.equal(frame,Number(b.value));
  assert.equal(b['aria-pressed'],'true');
}
el('timeline').value='362';el('timeline').oninput();assert.equal(frame,362);
for(const panel of ['working','stored'])for(let j=0;j<4;j++){
  if(el(panel).children[j].disabled)continue;
  el('play').click();
  const b=el(panel).children[j];
  b.click();assert.equal(tick,null);
  assert(el('formula').textContent.startsWith('G'+b.value+'(z)'));
  assert.equal(b['aria-pressed'],'true');
}
"""


if __name__ == '__main__':
    unittest.main()
