"""Integrity and behavior tests for the integrated pendulum checkpoint."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

import body_model as model
import body_plant as plant
import body_train as lab


class Body(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = json.loads((lab.RESULTS / 'model.json').read_text())
        cls.motion = model.arrays(cls.book['motion'])
        cls.policy = model.plan(cls.motion)

    def test_retrain_matches_saved_checkpoint(self):
        self.assertEqual(self.book, json.loads(json.dumps(lab.train())))

    def test_action_matters_and_wraps(self):
        p = np.arange(4096, dtype='i8')
        left, lv = model.predict(self.motion, p, 0, -1)
        right, rv = model.predict(self.motion, p, 0, 1)
        self.assertTrue(np.all(lv < rv))
        self.assertTrue(np.all(model.wrap(right-left) == rv-lv))
        self.assertLess(right[4095], 20)
        self.assertGreater(left[0], 4076)

    def test_no_audio_leak_and_reversed_microphones(self):
        samples = plant.knock(np.random.default_rng(11), 1)
        effects = self.book['sound']
        self.assertGreater(model.hear(effects, samples), 0)
        self.assertLess(model.hear(effects, samples[::-1]), 0)
        self.assertEqual(model.hear(effects, 0*samples), 0)
        self.assertEqual(model.hear(effects[::-1], samples), model.hear(effects, samples[::-1]))

    def test_closed_loop_and_control(self):
        def run(mode):
            return lab.trials(self.book, self.motion, self.policy, mode, count=8)
        active, silent = run('stereo'), run('silent')
        self.assertEqual(active['upright_before_push'], 8)
        self.assertEqual(active['upright_after_push'], 8)
        self.assertLess(active['blind_end_mae'], silent['blind_end_mae'])
        self.assertEqual(run('passive')['upright_before_push'], 0)

    @unittest.skipUnless(shutil.which('node'), 'JS parity requires Node')
    def test_browser_rebuilds_identical_value_grid_and_decisions(self):
        script = Path(model.__file__).with_suffix('.js').read_text() + """
        const [book, cases, knock] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        const m = book.motion, value = plan(m);
        console.log(JSON.stringify([Array.from(value), cases.map(([p,v,a]) =>
            [choose(m,value,p,v), ...predict(m,p,v,a)]), hear(book.sound,knock)]));
        """
        cases = [(p,v,a) for p in (0,7,512,2014,4095)
                 for v in (-600,-512,-1,0,85,511,512,600) for a in (-1,0,1)]
        samples = plant.knock(np.random.default_rng(12), -1)
        result = subprocess.check_output(['node', '-e', script], text=True,
                                         input=json.dumps([self.book, cases, samples.tolist()]))
        grid, predictions, effect = json.loads(result)
        np.testing.assert_array_equal(grid, self.policy)
        p, v, a = np.array(cases).T
        expected = model.choose(self.motion, self.policy, p, v)
        np.testing.assert_array_equal(predictions, np.column_stack(
            (expected, *model.predict(self.motion, p, v, a))))
        self.assertEqual(effect, model.hear(self.book['sound'], samples))
