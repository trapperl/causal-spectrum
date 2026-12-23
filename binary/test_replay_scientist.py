"""Check the 024 replay data, equations, controls and all recorded frames."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest

PAGE = Path(__file__).with_name('scientist-lab.html')
ARMS = ('active', 'random', 'fixed', 'cold', 'raw', 'spread')


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


def check_vector(test, values, size):
    test.assertEqual(len(values), size)
    test.assertTrue(all(math.isfinite(x) for x in values))


class ScientistReplay(unittest.TestCase):
    def test_data(self):
        page = PAGE.read_text(encoding='utf-8')
        self.assertNotIn(' src=', page)
        self.assertIn('href="inquiry-lab.html"', page)
        self.assertIn('/binary-causal-spectrum/results/024-autonomous-scientist/report.md', page)
        tape = json.loads(script(page, 'tape'))
        self.assertTrue(tape['scores'])
        for row in tape['scores']:
            self.assertTrue(row['metric'])
            for arm in ARMS:
                self.assertTrue(0 <= row['rates'][arm] <= 1)
        self.assertEqual(Counter(w['kind'] for w in tape['worlds']),
                         Counter(single=16, mix=8, alien=4, linear=4))
        for world in tape['worlds']:
            check_vector(self, world['truth'], 33)
            self.assertEqual(len(world['probes']), 4)
            previous = None
            for probe in world['probes']:
                check_vector(self, probe['before'], 33)
                check_vector(self, probe['after'], 33)
                if previous is not None:
                    self.assertEqual(probe['before'], previous)
                previous = probe['after']
                for key in ['actions', 'signal', 'observed']:
                    check_vector(self, probe[key], 4)
                self.assertEqual(len(probe['predictions']), 3)
                for pred in probe['predictions']:
                    check_vector(self, pred, 4)
                z = 0.
                for a, v in zip(probe['actions'], probe['signal']):
                    self.assertIn(a, (-1., -.5, 0., .5, 1.))
                    z = (z+a)/2
                    self.assertAlmostEqual(v, z, places=6)
                predicted = 0.
                for z, x in zip(probe['signal'], probe['predictions'][0]):
                    predicted += math.copysign(1., z) * probe['before'][round(abs(z)*32)] if z else 0.
                    self.assertAlmostEqual(x, predicted, delta=1e-4)
                self.assertIsInstance(probe['winner'], str)
                if probe['winner'].startswith('G'):
                    self.assertEqual(set(probe['winner'].split(' + ')), set(probe['weights']))
                    for j, fit in enumerate(probe['after']):
                        y = j/32 + sum(a*tape['operators'][int(k[1:])-1]['curve'][j]
                                       for k, a in probe['weights'].items())
                        self.assertAlmostEqual(y, fit, places=7)
                self.assertIn(probe['hits'], range(65))
        self.assertLessEqual(len(tape['operators']), 4)
        for op in tape['operators']:
            self.assertIn(op['members'], range(2, 33))
            self.assertTrue(1 <= len(op['coef']) <= 6)
            self.assertTrue(0 <= op['denom'] <= 64)
            check_vector(self, op['curve'], 33)
            for j, measured in enumerate(op['curve']):
                z = j/32
                p = sum(a*z**(2*k) for k, a in enumerate(op['coef']))
                self.assertAlmostEqual(measured, z*(1-z*z)*p/(1+op['denom']*z*z), delta=1e-4)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to exercise the replay')
    def test_player(self):
        page = PAGE.read_text(encoding='utf-8')
        ids = re.findall(r' id="([a-zA-Z]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        source = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
                  + 'get("tape").textContent=' + json.dumps(script(page, 'tape')) + ';\n'
                  + 'get("inputZ").value="12";get("speed").value="1";\n'
                  + script(page, 'player') + '\n' + CHECKS)
        result = subprocess.run(['node', '-'], input=source, text=True,
                                capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr[-1800:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
const check=(...a)=>a.forEach(v=>assert(Number.isFinite(v)));
const stub=new Proxy({lineTo:check,moveTo:check,arc:check},{get:(obj,k)=>obj[k]||(()=>{})});
const element=()=>({children:[],style:{},append(...args){this.children.push(...args)},
  replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},click(){this.onclick()},
  clientWidth:390,clientHeight:225,getContext:()=>stub});
const nodes=new Map();
function get(id){
  assert(ids.includes(id),'unknown control '+id);
  if(!nodes.has(id))nodes.set(id,element());
  return nodes.get(id);
}
const window={addEventListener(){},devicePixelRatio:1.5};
const document={getElementById:get,createElement:element,addEventListener(){}};
let tick=null,delay=0;
function setInterval(fn,ms){assert.equal(tick,null);tick=fn;delay=ms;return 1}
function clearInterval(id){assert.equal(id,1);tick=null}
"""


CHECKS = r"""
assert.equal(world.kind,'mix');
assert.equal(frame,0);
assert.equal(el('world').children.length,32);
assert.equal(el('scores').children.length,tape.scores.length);
for(const [i,s] of tape.scores.entries()){
  const cells=el('scores').children[i].children;
  assert.equal(cells[0].textContent,s.metric);
  for(const [j,k] of ['active','random','fixed','cold','raw','spread'].entries())
    assert.equal(cells[j+1].textContent,pct(s.rates[k]));
}
el('play').click();tick();assert.equal(frame,1);
el('speed').value='2';el('speed').onchange();assert.equal(delay,500);
for(let i=0;i<18;i++)tick();
assert.equal(tick,null);assert.equal(frame,19);assert.equal(el('step').disabled,true);
el('play').click();assert.equal(frame,0);tick();el('play').click();assert.equal(tick,null);
el('truth').click();assert(el('truthLine').hidden);el('truth').click();assert(!el('truthLine').hidden);
for(const [i,w] of tape.worlds.entries()){
  el('world').value=String(i);el('world').onchange();
  assert.equal(world,w);assert.equal(frame,0);assert(el('back').disabled);
  assert.equal(el('hits').textContent,'—');
  for(const [t,p] of w.probes.entries()){
    el('tabs').children[t].click();assert.equal(frame,5*t);
    for(let j=0;j<4;j++){
      el('step').click();assert.equal(frame,5*t+j+1);
      assert.equal(el('motionRead').textContent,num(p.observed[j])+' px');
      assert.equal(el('signal').textContent,num(p.signal[j],4));
      assert.equal(el('buttons').children[j].children[1].textContent,signed(p.actions[j]));
      assert.equal(el('oldLine').hidden,j!==3);
      if(j<3)assert.equal(el('hits').textContent,t?w.probes[t-1].hits+' / 64':'—');
    }
    assert.equal(el('hits').textContent,p.hits+' / 64');
    assert.equal(el('model').textContent,p.winner);
  }
  el('back').click();assert.equal(frame,18);el('buttons').children[0].click();assert.equal(frame,16);
  el('timeline').value='9';el('timeline').oninput();assert.equal(frame,9);
  el('reset').click();assert.equal(frame,0);
}
for(const [i,op] of tape.operators.entries()){
  el('operators').children[i].click();assert.equal(operator,i);
  for(let m=-32;m<=32;m++){
    el('inputZ').value=String(m);el('inputZ').oninput();
    assert(Math.abs(correction(op,m/32)-Math.sign(m)*op.curve[Math.abs(m)])<1e-4);
    assert(el('evaluate').textContent.endsWith(num(correction(op,m/32),4)));
  }
}
tape.operators=[];library();assert(el('memory').hidden);
"""


if __name__ == '__main__':
    unittest.main()
