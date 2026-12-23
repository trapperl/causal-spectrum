"""Validate 014–018 replay measurements and exercise the interactive controls."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest

PAGE = Path(__file__).with_name('patrol-lab.html')
STUDIES = ('014', '015', '016', '017', '018')
ARMS = ('frozen', 'clock', 'full', 'passive', 'adaptive', 'memory')


def script(page, key):
    return page.split(f'id="{key}">', 1)[1].split('</script>', 1)[0]


class PatrolReplayTests(unittest.TestCase):
    def test_recording(self):
        page = PAGE.read_text(encoding='utf-8')
        self.assertIn('href="diagnosis-lab.html"', page)
        self.assertNotIn(' src=', page)
        self.assertNotIn('TAPE_PLACEHOLDER', page)
        data = json.loads(script(page, 'tape'))
        self.assertEqual(set(data), set(STUDIES))
        for study, item in data.items():
            trace, rates = item['trace'], item['rates']
            self.assertRegex(item['slug'], '^[a-z0-9-]+$')
            for metric in ('changed', 'free', 'forecast', 'tracking', 'last_three', 'alarm4', 'sampled'):
                self.assertEqual(set(rates[metric]), set(ARMS))
            for group in rates.values():
                self.assertTrue(all(0 <= value <= 1 for value in group.values()))
            rows = trace['rows']
            self.assertEqual(len(rows), 128)
            self.assertEqual(len(trace['goals']), 4)
            self.assertEqual(len(trace['events']), 3 if study == '014' else 5)
            self.assertEqual([i for i in range(1, 128) if rows[i]['regime'] != rows[i-1]['regime']],
                             trace['events'])
            self.assertEqual(sum(not r['visible'] for r in rows), 8 if study == '018' else 0)
            for t, r in enumerate(rows):
                for key in ('action', 'probe', 'alarm', 'recall', 'save', 'position',
                            'estimate', 'distance', 'error'):
                    self.assertEqual(len(r[key]), 6)
                self.assertTrue(all(type(x) is bool for x in r['probe'] + r['alarm']))
                self.assertTrue(all(a in range(5) for a in r['action']))
                self.assertTrue(all(s in range(-1, 4) for s in r['save'] + r['recall']))
                self.assertFalse(r['probe'][0] or r['probe'][3])
                self.assertEqual(r['recall'][:-1], [-1]*5)
                goal = trace['goals'][t//32]
                for j, p in enumerate(r['position']):
                    self.assertTrue(all(0 <= x <= 32 for x in p + r['estimate'][j] + goal))
                    delta = [(a-b+16) % 32-16 for a, b in zip(p, goal)]
                    self.assertAlmostEqual(math.hypot(*delta), r['distance'][j], delta=.001)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required to exercise the player')
    def test_controls(self):
        page = PAGE.read_text(encoding='utf-8')
        ids = re.findall(r' id="([a-zA-Z]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        js = (STUB + '\nconst ids=' + json.dumps(ids) + ';\n'
              + 'get("tape").textContent=' + json.dumps(script(page, 'tape')) + ';\n'
              + 'get("speed").value="1";\n' + script(page, 'player') + '\n' + CHECKS)
        result = subprocess.run(['node', '-'], input=js, text=True, capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr[-1600:])


STUB = r"""
'use strict';
const assert=require('assert').strict;
let tick=null;
function setTimeout(fn){tick=fn;return 1}
function clearTimeout(){tick=null}
const ctxStub=new Proxy({},{get:(obj,key)=>obj[key]||(()=>{})});
const element=()=>({children:[],style:{},append(...items){this.children.push(...items)},
  replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},
  click(){this.onclick({target:this})},getContext(){return ctxStub}});
const nodes=new Map();
function get(id){
  assert(ids.includes(id),'unknown control '+id);
  if(!nodes.has(id))nodes.set(id,element());
  return nodes.get(id);
}
const document={getElementById:get,createElement:element,addEventListener(){}};
"""

CHECKS = r"""
assert.equal(study,'014');assert.equal(m,4);
assert.equal(delta(31,1),2);assert.equal(delta(1,31),-2);
for(let i=0;i<5;i++){
  get('studies').children[i].click();
  const id=studies[i],item=data[id];
  assert.equal(study,id);
  assert.equal(t,trace.events[0]);
  assert(get('report').href.endsWith('/results/'+id+'-'+item.slug+'/report.md'));
  for(let k=0;k<4;k++){get('goals').children[k].click();assert.equal(t,k*32)}
  for(let k=0;k<trace.events.length;k++){
    get('events').children[k].click();assert.equal(t,trace.events[k]);
    assert(get('feedback').textContent.includes('Rules switched'));
  }
  order.forEach((j,k)=>{
    const old=t,b=get('lanes').children[k],canvas=b.children[1];
    b.click();assert.equal(m,j);assert.equal(t,old);
    canvas.clientWidth=256;b.onclick({target:canvas,detail:1,offsetX:54});
    assert.equal(t,27);
    const cells=get('scores').children[k].children;
    assert.equal(cells[1].textContent,pct(item.rates.changed[names[j].toLowerCase()]));
    assert.equal(cells[2].textContent,pct(1-item.rates.free[names[j].toLowerCase()]));
    get('pilot').onchange({target:{value:'0'}});assert.equal(m,0);
    cells[0].children[0].click();assert.equal(m,j);
    for(let s=0;s<128;s+=j===5?1:11){
      get('seek').oninput({target:{value:String(s)}});
      assert.equal(t,s);const r=rows[s];
      assert.equal(get('distance').textContent,fmt(r.distance[j]));
      assert.equal(get('forecast').textContent,fmt(r.error[j]));
      assert.equal(get('action').textContent.startsWith('Probe'),r.probe[j]);
      assert.equal(get('signal').textContent.endsWith('hidden'),!r.visible);
      assert.equal(get('feedback').textContent.includes('Recalled'),r.recall[j]>=0);
      assert.equal(get('feedback').textContent.includes('Alarm raised'),r.alarm[j]);
      assert.equal(get('probes').textContent,rows.slice(0,s+1).filter(o=>o.probe[j]).length);
    }
  });
}
get('reset').click();assert.equal(t,0);
get('step').click();assert.equal(t,1);
get('play').click();tick();assert.equal(t,2);
get('play').click();assert.equal(tick,null);
get('play').click();for(let i=2;i<127;i++)tick();
assert.equal(t,127);assert.equal(tick,null);assert(get('step').disabled);
get('play').click();assert.equal(t,0);get('studies').children[0].click();
assert.equal(tick,null);
"""


if __name__ == '__main__':
    unittest.main()
