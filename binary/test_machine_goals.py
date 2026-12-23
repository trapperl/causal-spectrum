"""Check two-action transfer and the browser learner against the CPU traces."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from machine_experiment import TRUTH_CODES, draw, simulate
from machine_goals import issue, plan, score_goals


class GoalTests(unittest.TestCase):
    def test_no_single_press_shortcut(self):
        rng = np.random.default_rng(1909)
        y = rng.integers(16, size=(40, 64))
        x, goal, possible = issue(y, 11)
        self.assertTrue(possible.all())
        for row, switches, target in zip(y, x, goal):
            self.assertNotEqual(target, 0)
            self.assertNotIn(target, row[switches::16])
        totals = score_goals(y, np.full_like(y, 15), y, 11)
        self.assertEqual(totals['goal_correct'], len(y))
        self.assertEqual(score_goals(y, 0*y, y, 11)['goal_defer'], len(y))

    def test_unattainable_and_false_certainty(self):
        y = np.zeros((1, 64), np.int64)
        self.assertEqual(score_goals(y, y, y, 5)['goal_n'], 0)
        y[0, :16], y[0, 16:32] = 1, 2
        stale = np.zeros_like(y)
        stale[0, 16:32] = 1
        stale[0, :16] = 3
        self.assertEqual(score_goals(y, y*0+15, stale, 5)['goal_wrong'], 1)
        self.assertEqual(plan(y*0, y, np.array([0]), np.array([3]))[0], -1)
        with self.assertRaises(ValueError):
            score_goals(y+16, y, y, 5)


@unittest.skipUnless(shutil.which('node'), 'Optional Node.js browser-engine cross-check')
class BrowserParity(unittest.TestCase):
    def test_engine_and_recovery(self):
        page = Path(__file__).with_name('mystery-machine.html').read_text(encoding='utf-8')
        js = page.split('<script id="engine">')[1].split('</script>')[0]
        before, after, _ = draw(1098300, 4)
        cpu = simulate(before, after)
        data = json.dumps([TRUTH_CODES[v].tolist() for v in (before, after)])
        source = js + '\nconst [initial,shifted]='+data+"""\n
        const traces=initial.map((wiring,i)=>{
          const rig=new Rig(9,wiring);
          let o=new Observer(), path=[];
          for(let t=0;t<64;t++){
            if(t===48){o=new Observer(JSON.parse(JSON.stringify(o)));rig.wiring=shifted[i]}
            const h=o.choose(),actual=rig.press(h.action);
            const change=o.learn(h.action,actual);
            path.push([h.action,h.known,h.pred,actual,change.conflict]);
          }
          return path;
        });
        console.log(JSON.stringify(traces));
        """
        output = subprocess.run(['node', '-'], input=source, capture_output=True,
                                text=True, check=True, timeout=20)
        observed = np.asarray(json.loads(output.stdout))
        for i,k in enumerate(('action', 'known', 'pred', 'actual', 'conflict')):
            np.testing.assert_array_equal(observed[:,:,i], cpu[k], err_msg=k)
