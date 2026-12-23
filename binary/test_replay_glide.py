"""Verify the local 012 recording and exercise the browser controls in Node."""
import base64
import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest


PAGE = Path(__file__).with_name('glide-lab.html')
MODES = ('adaptive', 'frozen', 'greedy')


def script(page, name):
    return page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0]


class GlideLabTests(unittest.TestCase):
    def test_embedded_camera_and_scores(self):
        page = PAGE.read_text(encoding='utf-8')
        tape = json.loads(script(page, 'tape'))
        self.assertIn('href="bridge-lab.html"', page)
        self.assertIn('/binary-causal-spectrum/results/012-visual-glider/report.md', page)
        self.assertNotIn('TAPE_PLACEHOLDER', page)
        self.assertNotIn(' src=', page)
        self.assertEqual(len(tape['discovery']), 193)
        self.assertEqual(len(tape['actions']), 192)
        self.assertTrue(all(a in range(5) for a in tape['actions']))
        self.assertIn(tape['change'], range(32))
        images = list(tape['discovery'])
        for mode in MODES:
            run = tape['runs'][mode]
            self.assertEqual(len(run), 32)
            count = 0
            for row in run:
                images.append(row['image'])
                self.assertIn(row['command'], range(5))
                self.assertIs(type(row['seen']), bool)
                self.assertGreaterEqual(row['changes'], count)
                count = row['changes']
                for point in (row['truth'], row['estimate'], tape['goal']):
                    self.assertEqual(len(point), 2)
                    self.assertTrue(all(0 <= x <= 32 for x in point))
                delta = [(x-y+16) % 32 - 16 for x, y in zip(row['truth'], tape['goal'])]
                self.assertAlmostEqual(math.hypot(*delta), row['distance'], delta=.01)
            if mode == 'frozen':
                self.assertEqual(count, 0)
        for image in images:
            self.assertEqual(len(base64.b64decode(image, validate=True)), 1024)

    @unittest.skipUnless(shutil.which('node'), 'Optional Node.js player check')
    def test_transport_and_wrapping(self):
        page = PAGE.read_text(encoding='utf-8')
        tape = script(page, 'tape')
        source = STUB + '\nget("tape").textContent=' + json.dumps(tape) + ';\n'
        source += script(page, 'engine') + '\n' + script(page, 'player') + '\n' + CHECKS
        result = subprocess.run(['node', '-'], input=source, capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr[-1800:])


# Minimal in-memory controls. No browser, timer, network or filesystem API is needed.
STUB = r"""
'use strict';
const assert = require('assert').strict;
if (!globalThis.atob) globalThis.atob = s => Buffer.from(s,'base64').toString('binary');
let tick=null;
function setTimeout(fn){tick=fn;return 1}
function clearTimeout(){tick=null}
const ctx=new Proxy({
  createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)})
},{get:(obj,k)=>obj[k]||(()=>{})});
const element=()=>({children:[],style:{},classList:{toggle(){}},getContext:()=>ctx,
  append(x){this.children.push(x)},replaceChildren(){this.children=[]},
  setAttribute(k,v){this[k]=v},click(){this.onclick()}});
const nodes=new Map();
function get(id){if(!nodes.has(id))nodes.set(id,element());return nodes.get(id)}
const document={getElementById:get,createElement:element,addEventListener(){}};
get('speed').value='1';
get('keys').children=Array.from({length:5},element);
"""


CHECKS = r"""
assert.equal(index,FIRST);
assert.equal(get('bars').children.length,32);
assert.equal(get('compare').children.length,3);
assert.equal(displacement(31,1),2);
assert.equal(displacement(1,31),-2);
assert.deepEqual(pathSegments([{estimate:[31,0]},{estimate:[1,31],seen:false}],1),
                 [[31,0,33,-1,false]]);
get('reset').click();
assert.equal(index,0);
assert.equal(frameAt(data,index,mode).command,null);
get('step').click();
assert.equal(frameAt(data,index,mode).command,data.actions[0]);
get('seek').oninput({target:{value:'192'}});
assert.equal(frameAt(data,index,mode).command,data.actions[191]);
get('play').click();tick();
assert.equal(index,FIRST);
get('play').click();assert.equal(tick,null);
get('seek').oninput({target:{value:'11'}});
for(const name of modes){
  get('policy').onchange({target:{value:name}});
  assert.equal(index,FIRST+11);
  assert.equal(mode,name);
  const run=data.runs[name];
  for(let i=0;i<32;i++){
    get('bars').children[i].click();
    const frame=frameAt(data,index,mode);
    assert.equal(frame.image,run[i].image);
    assert.equal(frame.command,run[i].command);
    assert.equal(get('distance').textContent,run[i].distance.toFixed(1)+' px');
    const labels=get('bars').children[i].className;
    assert.equal(labels.includes('missing'),!run[i].seen);
    assert.equal(labels.includes('switched'),i===data.change);
    assert.equal(labels.includes('adjusted'),run[i].changes>(i?run[i-1].changes:0));
  }
  get('seek').oninput({target:{value:'11'}});
}
get('compare').children[0].click();assert.equal(mode,'adaptive');
get('overlay').click();assert.equal(overlays,false);
get('discover').click();assert.equal(index,0);
get('flight').click();assert.equal(index,FIRST);
get('play').click();for(let i=1;i<32;i++)tick();
assert.equal(index,LAST);assert.equal(tick,null);assert.equal(get('step').disabled,true);
"""


if __name__ == '__main__':
    unittest.main()
