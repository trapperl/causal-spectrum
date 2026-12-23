"""Check the published 027–034 recording and the offline joint simulator controls."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest


PAGE = Path(__file__).with_name('batch-lab.html')
ARMS = {'028': {'learned', 'nominal', 'no_drag', 'swapped', 'oracle'},
        '032': {'gate', 'cold', 'forced', 'nominal', 'oracle'},
        '033': {'adaptive', 'always', 'never', 'random', 'repeat'}}


def script(html, name):
    return html.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


class BatchReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding='utf-8')
        cls.tape = json.loads(script(cls.page, 'tape'))

    def test_all_studies(self):
        self.assertNotIn(' src=', self.page)
        self.assertIn('href="archive-lab.html"', self.page)
        self.assertIn('github.com/trapperl/causal-spectrum/blob/binary-causal-spectrum/results/', self.page)
        numbers = [s['number'] for s in self.tape['studies']]
        self.assertCountEqual(numbers, [f'{j:03d}' for j in range(27, 35)])
        for study in self.tape['studies']:
            self.assertTrue(study['title'] and study['description'] and study['metrics'])
            self.assertRegex(study['slug'], '^'+study['number']+'-[a-z0-9-]+$')
            if study['number'] in ('027', '029', '030'):
                self.assertTrue(study['example'])
            for metric in study['metrics']:
                self.assertTrue(metric['name'] and metric['rates'])
                self.assertTrue(all(0 <= x <= 1 for x in metric['rates'].values()))

    def test_score_every_plan(self):
        self.assertEqual(set(self.tape['traces']), set(ARMS))
        for study, trace in self.tape['traces'].items():
            self.assertEqual(len(trace['worlds']), 16)
            for w in trace['worlds']:
                self.assertEqual(set(w['arms']), ARMS[study])
                self.assertIn(w['kind'], ('fresh',) if study == '028' else ('changed', 'return'))
                self.assertIn(w['observations'], (1, 2) if study == '033' else (1,))
                self.assertTrue(.119999 <= abs(w['target']) <= .450001)
                for p in w['arms'].values():
                    q, speed = p['actual'], p['actual_speed']
                    self.assertEqual(len(q), 29)
                    self.assertEqual(q[0], 0)
                    self.assertTrue(all(math.isfinite(v) for v in q))
                    self.assertAlmostEqual((q[-1]-q[-2])/.02, speed, delta=1e-5)
                    self.assertEqual(p['hit'], abs(q[-1]-w['target']) <= .04 and abs(speed) <= .35)

    def test_rebuild_predictions(self):
        for trace in self.tape['traces'].values():
            for w in trace['worlds']:
                for p in w['arms'].values():
                    a, b, c = p['coeff']
                    self.assertEqual(len(p['commands']), 28)
                    self.assertEqual(len(p['predicted']), 29)
                    q = velocity = 0.
                    for i, u in enumerate(p['commands']):
                        self.assertIn(u, (-3.5, -1.75, 0., 1.75, 3.5))
                        self.assertEqual(u, p['commands'][i//7*7])
                        velocity += .02*(a*u-b*math.sin(q)-c*velocity)
                        q += .02*velocity
                        self.assertAlmostEqual(q, p['predicted'][i+1], delta=1e-6)

    def test_cost_controls(self):
        study = next(item for item in self.tape['studies'] if item['number'] == '033')
        metrics = {m['name']: m['rates'] for m in study['metrics']}
        extra = metrics['Extra probe']
        goal = metrics['Goal success']
        self.assertEqual(set(extra), ARMS['033'])
        self.assertEqual(set(goal), ARMS['033'])
        self.assertEqual(extra['always'], 1)
        self.assertEqual(extra['never'], 0)
        for policy in ('repeat', 'random'):
            self.assertEqual(extra[policy], extra['adaptive'])

    @unittest.skipUnless(shutil.which('node'), 'Playback controls use Node.js for offline testing')
    def test_interaction(self):
        ids = re.findall(r' id="([a-zA-Z]+)"', self.page)
        self.assertEqual(len(ids), len(set(ids)))
        js = (STUB+'\nconst ids='+json.dumps(ids)+';\n'
              +'get("tape").textContent='+json.dumps(script(self.page, 'tape'))+';\n'
              +'get("speed").value="0.2";get("cost").value="20";\n'
              +script(self.page, 'player')+'\n'+CHECKS)
        test = subprocess.run(['node', '-'], input=js, text=True,
                              capture_output=True, timeout=30)
        self.assertEqual(test.returncode, 0, test.stderr[-1800:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
const nodes=new Map();
const check=(...a)=>a.forEach(v=>assert(Number.isFinite(v)));
const stub=new Proxy({lineTo:check,moveTo:check,arc:check,fillRect:check,fillText:(s,x,y)=>check(x,y)},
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
assert.equal(study,'028');assert.equal(frame,28);
for(const B of [.45,1,1.65])for(const D of [-2.15,-1.5,-.55])
for(const C of [-1.5,-.5,1.5])for(const X of [-2,-1,3]){
  const f=orbitData(B,D,C,X,false),d=orbitData(B,D,C,X,true);
  const H=(x,y)=>D*x*x+B*D*x*y-B*y*y+(4.5-C*D)*x+(B*2.25-C-C*(1+B*D))*y;
  const near=(actual,wanted)=>assert(Math.abs(actual-wanted)<1e-9);
  for(const [x,y] of f.contour)near(H(x,y),H(X,0));
  const center=H(f.cx,f.cy);
  for(let j=0;j<=64;j++){
    const [x,y,h]=f.steps[j];
    near(h,H(X,0));near(H(x,y),h);
    near(d.steps[j][2],center+.96**(2*j)*(H(X,0)-center));
  }
}
el('damp').checked=true;el('damp').onchange();
assert(el('valueH').textContent.includes(shown(orbitData(1,-1.5,-.5,-1,true).steps[64][2],5)));
el('knobX').value='2';el('knobX').oninput();assert.equal(el('xValue').textContent,'2.00');
el('restoreLaw').click();assert.equal(el('damp').checked,false);assert.equal(el('knobX').value,'-1');
el('move').click();assert.equal(el('advance').value,'0');
for(let n=1;n<=64;n++){tick();assert.equal(el('iteration').textContent,'Step '+n+' / 64')}
assert.equal(tick,null);
el('move').click();tick();el('advance').value='12';el('advance').oninput();assert.equal(tick,null);
assert.equal(el('iteration').textContent,'Step 12 / 64');
assert.equal(el('studies').children.length,8);
for(const [i,item] of tape.studies.entries()){
  el('studies').children[i].click();
  assert.equal(el('tryLaw').hidden,item.number!=='030');
  assert.equal(el('budget').hidden,item.number!=='033');
  if(item.number==='033'){
    const g=item.metrics.find(m=>m.name==='Goal success').rates;
    const p=item.metrics.find(m=>m.name==='Extra probe').rates;
    for(const cost of [0,5,20,55,72,100]){
      el('cost').value=String(cost);el('cost').oninput();
      assert.equal(el('price').textContent,shown(cost/100,2));
      const values=Object.keys(g).map(k=>100*(g[k]-cost/100*p[k]));
      const peak=shown(Math.max(...values),2);
      assert(el('best').textContent.includes(peak));
      assert.equal(el('returns').children.length,5);
      for(const [j,value] of values.entries()){
        const row=el('returns').children[j];
        assert.equal(row.children[1].textContent,shown(value,2));
        assert.equal(row.className==='best',shown(value,2)===peak);
      }
    }
    el('standard').click();assert.equal(el('cost').value,'20');
  }
  assert(el('report').href.endsWith('/'+item.slug+'/report.md'));
  assert.equal(el('description').textContent,item.description);
  assert.equal(el('example').textContent,item.example||'');
  assert.equal(el('metrics').children.length,item.metrics.length);
  for(const [j,metric] of item.metrics.entries()){
    const box=el('metrics').children[j];
    assert.equal(box.children[0].textContent,metric.name);
    for(const [k,v] of Object.values(metric.rates).entries())
      assert.equal(box.children[k+1].children[2].textContent,pct(v));
  }
}
for(const [number,id] of Object.entries(tabs)){
  el(id).click();assert.equal(study,number);assert.equal(index,0);
  el('readArm').click();assert(el('title').textContent.startsWith(number));
  el('next').click();assert.equal(index,1);el('prev').click();assert.equal(index,0);
  assert(el('prev').disabled);assert.equal(el('world').children.length,16);
  for(const [i,w] of worlds().entries()){
    el('world').value=String(i);el('world').onchange();
    assert.equal(index,i);assert.equal(frame,28);
    assert.equal(el('methods').children.length,5);
    for(const [j,[k,p]] of Object.entries(w.arms).entries()){
      el('methods').children[j].click();assert.equal(policy,k);
      const b=el('methods').children[j];
      assert.equal(b['aria-pressed'],'true');
      assert.equal(b.children[3].textContent,p.hit?'Hit':'Miss');
      el('play').click();assert.equal(frame,0);
      for(let t=1;t<=28;t++){
        tick();assert.equal(frame,t);assert.equal(el('step').value,String(t));
        assert.equal(el('position').textContent,shown(p.actual[t])+' rad');
        assert.equal(el('estimated').textContent,'Predicted '+shown(p.predicted[t]));
        assert.equal(el('time').textContent,shown(.02*t,2)+' s');
      }
      assert.equal(tick,null);
    }
  }
  assert(el('next').disabled);
}
el('reset').click();assert.equal(frame,0);
el('play').click();tick();el('speed').value='0.5';el('speed').onchange();assert.equal(delay,40);
el('step').value='13';el('step').oninput();assert.equal(frame,13);assert.equal(tick,null);
el('play').click();tick();el('play').click();assert.equal(frame,14);assert.equal(tick,null);
"""


if __name__ == '__main__':
    unittest.main()
