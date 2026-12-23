"""Check 021 replay integrity and exercise 512 recorded equations in Node."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest

PAGE = Path(__file__).with_name('inquiry-lab.html')
KINDS = ('none', 'saturating', 'wave', 'thrust', 'inertia', 'joint', 'mixed', 'double')


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


def vector(v):
    return len(v) == 2 and all(math.isfinite(x) for x in v)


class InquiryLabTests(unittest.TestCase):
    def test_records(self):
        page = PAGE.read_text(encoding='utf-8')
        self.assertNotIn(' src=', page)
        self.assertIn('href="patrol-lab.html"', page)
        self.assertIn('/binary-causal-spectrum/results/021-equation-discovery/report.md', page)
        tape = json.loads(script(page, 'tape'))
        self.assertEqual({s['study'] for s in tape['studies']}, {'019','020','021','022','023'})
        for study in tape['studies']:
            self.assertTrue(study['metric'] and study['title'] and study['scores'])
            self.assertTrue(all(0 <= v <= 1 for v in study['scores'].values()))
        rows = tape['equations']
        self.assertEqual(Counter(r['kind'] for r in rows), Counter(dict.fromkeys(KINDS, 64)))
        self.assertEqual(len({(r['base'],r['index']) for r in rows}), 512)
        for row in rows:
            self.assertIn(row['index'], range(32))
            self.assertEqual(set(row['hits']), {'old', 'dense', 'symbolic', 'rational'})
            self.assertTrue(all(type(v) is int and 0 <= v <= 16 for v in row['hits'].values()))
            n = KINDS.index(row['kind'])
            self.assertEqual(len(row['truth']), 0 if n == 0 else 2 if n >= 6 else 1)
            self.assertLessEqual(len(row['found']), 3)
            for term in row['truth'] + row['found']:
                m, k, c, v, a = term['code']
                self.assertTrue((m > 0 or m == 0 and k > 0) and abs(m)+abs(k) <= 5)
                self.assertTrue(c in range(2) and v in range(3) and a in range(3))
                self.assertTrue(vector(term['coef']))
            r = row['refinement']
            if r is None:
                self.assertEqual(row['hits']['rational'], row['hits']['symbolic'])
            else:
                self.assertIn(r['code'], [term['code'] for term in row['found']])
                self.assertTrue(vector(r['u']) and vector(r['b']) and 0 <= r['c'] <= 32.00001)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to exercise the chart')
    def test_player(self):
        page = PAGE.read_text(encoding='utf-8')
        ids = re.findall(r' id="([a-zA-Z]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        source = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
                  + 'get("tape").textContent=' + json.dumps(script(page, 'tape')) + ';\n'
                  + 'get("inputZ").value=get("z").value="40";\n' + script(page, 'player') + '\n' + CHECKS)
        result = subprocess.run(['node', '-'], input=source, text=True,
                                capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr[-1600:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
const checked=(...xy)=>{for(const v of xy)assert(Number.isFinite(v))};
const stub=new Proxy({lineTo:checked,moveTo:checked,arc:checked},{get:(obj,k)=>obj[k]||(()=>{})});
const element=()=>({children:[],style:{},append(...args){this.children.push(...args)},
  replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},click(){this.onclick()},
  clientWidth:420,clientHeight:244,getContext:()=>stub});
const nodes=new Map();
function get(id){
  assert(ids.includes(id),'unknown control '+id);
  if(!nodes.has(id))nodes.set(id,element());
  return nodes.get(id);
}
const document={getElementById:get,createElement:element};
const window={addEventListener(){},devicePixelRatio:1.5};
"""

CHECKS = r"""
assert.equal(d.kind,'saturating');
for(const [id,n] of Object.entries({sat:3,joint:2,dual:22,excess:197,missed:484})){
  el(id).click();assert.equal(d,worlds[n-1]);
}
el('sat').click();
for(const z of [-100,-30,0,50,100]){
  el('inputZ').value=String(z);el('inputZ').oninput();
  for(const id of ['hiddenY','poolY','medianY'])assert(Number.isFinite(Number(el(id).textContent.replace('−','-'))));
  assert.equal(el('hiddenY').textContent,decimal(Math.tanh(z/25)/Math.tanh(4)));
}
assert.equal(worlds.length,512);
assert.equal(el('hits').children.length,4);
assert.equal(factor([3,-1,0,2,1]),'sin(3X−Y) · vᵧ · aₓ');
assert.equal(factor([0,2,1,0,0]),'cos(2Y)');
const code=[2,1,0,0,0],a={kind:'saturating',truth:[{code,coef:[.2,-.3]}],
  found:[{code,coef:[.4,.5]}],refinement:{code,u:[2,1],b:[3,4],c:4}};
assert.deepEqual(response(a,code,0,.5),[.2*Math.tanh(2),.2,1.375/2]);
assert.deepEqual(response(a,code,1,-.5),[-.3*Math.tanh(-2),-.25,-.5]);
assert.deepEqual(response(a,[2,0,1,0,0],1,.5),[0,0,null]);
assert(matching(a));assert(!matching({...a,found:[]}));
for(const name of Object.keys(families)){
  el('family').value=name;el('family').onchange();
  assert.equal(filtered.length,64);
  assert.equal(el('prev').disabled,true);
  el('next').click();assert.equal(d,worlds[filtered[1]]);
  el('prev').click();assert.equal(d,worlds[filtered[0]]);
  for(let i=0;i<64;i++){
    el('world').value=String(i);el('world').onchange();
    assert.equal(d,worlds[filtered[i]]);
    assert.equal(el('hits').children[2].children[2].textContent,d.hits.symbolic+' / 16');
    if(codes.length>1){el('factor').value='1';el('factor').onchange()}
    el('z').value='-25';el('z').oninput();
    assert.equal(el('zValue').textContent,'z = -0.25');
  }
  assert.equal(el('next').disabled,true);
}
el('clear').click();
for(const mode of ['match','mismatch','gain','loss','refined','miss']){
  el('filter').value=mode;el('filter').onchange();
  assert.equal(filtered.length,worlds.filter(o=>keep(o,mode)).length);
}
el('clear').click();assert.equal(filtered.length,512);
el('yAxis').click();assert.equal(axis,1);el('xAxis').click();assert.equal(axis,0);
canvas.onpointerdown({offsetX:0});assert.equal(Number(el('z').value),-100);
canvas.onpointermove({offsetX:500,buttons:1});assert.equal(Number(el('z').value),100);
const save=worlds;worlds=[];filter();assert(el('explorer').hidden);worlds=save;filter();
assert(!el('explorer').hidden);
data.studies.forEach((study,i)=>{
  el('suiteTabs').children[i].click();
  assert.equal(el('studyName').textContent,study.title);
  assert.equal(el('suiteScores').children.length,Object.keys(study.scores).length);
});
"""


if __name__ == '__main__':
    unittest.main()
