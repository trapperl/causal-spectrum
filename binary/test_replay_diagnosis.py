"""Validate the camera recording and exercise every replay control without a network."""
import base64
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest


PAGE = Path(__file__).with_name('diagnosis-lab.html')
MODES = ('active', 'random', 'balanced', 'reset', 'frozen', 'legacy')


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


class DiagnosisReplayTests(unittest.TestCase):
    def test_frames_and_scores(self):
        page = PAGE.read_text(encoding='utf-8')
        self.assertNotIn('TAPE_PLACEHOLDER', page)
        self.assertNotIn(' src=', page)
        self.assertIn('href="glide-lab.html"', page)
        self.assertIn('/binary-causal-spectrum/results/013-diagnosis/report.md', page)
        d = json.loads(script(page, 'tape'))

        def flags(row):
            self.assertEqual(len(row), 5)
            self.assertTrue(all(type(x) is bool for x in row))

        def point(row):
            self.assertEqual(len(row), 2)
            self.assertTrue(all(0 <= x <= 32 for x in row))

        def check(seq, size):
            self.assertEqual(len(seq), size)
            for row in seq:
                self.assertEqual(len(base64.b64decode(row['image'], validate=True)), 1024)
                self.assertIn(row['command'], range(5))
                point(row['xy'])

        flags(d['truth'])
        point(d['goal'])
        self.assertIn(d['alarm'], range(21))
        self.assertIn(d['change'], range(1, 21))
        check(d['watch'], 20)
        for mode in MODES[:3]:
            probes = d['probes'][mode]
            check(probes, 16)
            for row in probes:
                for key in ('guess', 'runner'):
                    flags(row[key])
                self.assertNotEqual(row['guess'], row['runner'])
                self.assertTrue(math.isfinite(row['margin']) and row['margin'] >= 0)
            self.assertEqual(probes[-1]['guess'], d['guesses'][mode])
        for mode in MODES:
            run = d['runs'][mode]
            check(run, 32)
            for row in run:
                point(row['estimate'])
                delta = [(a-b+16) % 32 - 16 for a, b in zip(row['xy'], d['goal'])]
                self.assertAlmostEqual(row['distance'], math.hypot(*delta), delta=.001)

    @unittest.skipUnless(shutil.which('node'), 'Optional Node.js playback check')
    def test_player(self):
        page = PAGE.read_text(encoding='utf-8')
        self.assertNotIn('TAPE_PLACEHOLDER', page)
        ids = re.findall(r' id="([a-zA-Z]+)"', page)
        self.assertEqual(len(set(ids)), len(ids))
        source = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
                  + 'get("tape").textContent=' + json.dumps(script(page, 'tape')) + ';\n'
                  + 'get("keys").children=Array.from({length:5},element);get("speed").value="1";\n'
                  + script(page, 'engine') + '\n' + script(page, 'player') + '\n' + CHECKS)
        result = subprocess.run(['node', '-'], input=source, text=True,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr[-1400:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
if(!globalThis.atob)globalThis.atob=v=>Buffer.from(v,'base64').toString('binary');
let tick=null,painted=0;
function setTimeout(fn){tick=fn;return 1}
function clearTimeout(){tick=null}
const context=new Proxy({
  createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
  putImageData:()=>{painted++}
},{get:(obj,key)=>obj[key]||(()=>{})});
const element=()=>({children:[],style:{},classList:{toggle(){}},getContext:()=>context,
  append(...args){this.children.push(...args)},replaceChildren(){this.children=[]},
  setAttribute(k,v){this[k]=v},click(){this.onclick()}});
const nodes=new Map();
function get(id){
  assert(ids.includes(id),'unknown element '+id);
  if(!nodes.has(id))nodes.set(id,element());
  return nodes.get(id);
}
const document={getElementById:get,createElement:element,addEventListener(){}};
"""

CHECKS = r"""
assert.equal(phase,1);
assert.equal(step,0);
assert.equal(painted,1);
assert.equal(get('bars').children.length,16);
assert.equal(get('components').children.length,5);
assert.equal(get('methodList').children.length,6);
assert.equal(delta(31,1),2);
assert.equal(delta(1,31),-2);
assert.equal(distance([0,31],[0,1]),2);
assert.equal(hits([{distance:1},{distance:1.001}]),1);
get('reset').click();
assert.equal(phase,0);
assert.equal(get('mode').hidden,true);
for(let i=0;i<20;i++){
  get('seek').oninput({target:{value:String(i)}});
  assert.equal(step,i);
  const alarm=tape.alarm>0&&i+1>=tape.alarm;
  assert.equal(get('alarm').textContent.startsWith('Raised'),alarm);
  const changed=tape.truth.some(Boolean)&&i+1>=tape.change;
  assert.equal(get('changes').textContent.startsWith('Step'),changed);
}
get('play').click();tick();
assert.equal(phase,1);
get('play').click();assert.equal(tick,null);
for(let m=0;m<3;m++){
  get('mode').onchange({target:{value:String(m)}});
  assert.equal(method,m);
  tape.probes[methods[m]].forEach((r,i)=>{
    get('bars').children[i].click();
    assert.equal(step,i);
    assert.equal(get('leader').textContent,list(r.guess));
    assert.equal(get('verdict').textContent.includes('tied'),r.margin===0);
    assert.equal(get('current').textContent,showMargin(r.margin));
    assert.equal(get('command').textContent,commands[r.command]);
    for(let p=0;p<5;p++){
      const cells=get('components').children[p].children;
      for(const [k,flags] of [r.guess,r.runner,tape.truth].entries())
        assert.equal(cells[k+1].textContent,flags[p]?'Changed':'Same');
    }
  });
}
get('step').click();
assert.equal(phase,2);
assert.equal(step,0);
assert.equal(method,2);
for(let m=0;m<6;m++){
  const prior=step;
  get('methodList').children[m].click();
  assert.equal(method,m);assert.equal(step,prior);
  tape.runs[methods[m]].forEach((r,i)=>{
    get('bars').children[i].click();
    assert.equal(step,i);
    assert.equal(get('distance').textContent,px(r.distance));
    assert.equal(get('errorSize').textContent,px(distance(r.estimate,r.xy)));
  });
}
assert.equal(get('step').disabled,true);
get('probeTab').click();assert.equal(method,0);
get('watchTab').click();assert.equal(phase,0);
get('flyTab').click();assert.equal(phase,2);
get('play').click();
for(let i=1;i<32;i++)tick();
assert.equal(tick,null);assert.equal(step,31);
get('play').click();assert.equal(phase,0);assert.equal(step,0);
"""


if __name__ == '__main__':
    unittest.main()
