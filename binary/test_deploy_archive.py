"""Compare the 026 motor adapter to the original equations and saved replay."""
import json
from pathlib import Path
import unittest

import numpy as np

import archive_experiment as ex
from deploy_archive import MotorAdapter
import record_archive as replay


class MotorAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.model, _, n, base = replay.read()
        cls.worlds, cls.readings, _, cls.targets = ex._panel(base, n)

    def test_probe_prefix_and_images(self):
        m = MotorAdapter(self.model)
        base = self.data['identity']['settings']['base']
        blank = ex.scene.shutter(self.worlds, base, 6200)
        for i, command in enumerate(m.probes):
            ids = np.tile((command*2+2).astype(int), (len(blank), 1))
            movie = ex.scene.record(self.worlds, ids, base, 6201+i)
            np.testing.assert_array_equal(m.observe(blank, movie), self.readings[:, i])

    def test_predictions_and_signed_commands(self):
        original = ex._measure(ex.memory.Archive.restore(self.model), self.readings)
        for arm in ('gate', 'active', 'wide'):
            m = MotorAdapter(self.model, arm)
            for i, reference in enumerate(original, 1):
                result = m.predict(self.readings[:, :i])
                np.testing.assert_allclose(result['curve'], reference[arm], rtol=0, atol=1e-9)
                if arm == 'gate':
                    for k in ('candidate', 'accepted'):
                        np.testing.assert_array_equal(result[k], reference[k])
                if i == 1:
                    selected = ex.plan.goals(reference[arm], self.targets).argmin(1)
                    commands = m.steer(result['curve'], self.targets)
                    np.testing.assert_array_equal(commands, (ex.plan.ACTIONS[selected]-2)/2)

    def test_demo_is_the_same_policy(self):
        page = Path(__file__).with_name('archive-lab.html').read_text(encoding='utf-8')
        rows = json.loads(page.split(replay.MARKER)[1].split('</script>')[0])['tests']
        m = MotorAdapter(self.model)
        decision = m.predict(self.readings[:, :1])
        np.testing.assert_array_equal(decision['accepted'], [x['accepted'] for x in rows])
        np.testing.assert_array_equal(decision['candidate'], [x['candidate'] for x in rows])
        np.testing.assert_allclose(decision['curve'], [x['prediction'] for x in rows], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(m.steer(decision['curve'], self.targets),
                                      [x['actions'] for x in rows])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            MotorAdapter(self.model, 'other')
        m = MotorAdapter(self.model)
        for a in ([], np.zeros((2, 3, 4)), np.zeros((1, 1, 2)), np.full((1, 1, 4), np.nan)):
            with self.assertRaises(ValueError):
                m.predict(a)


if __name__ == '__main__':
    unittest.main()
