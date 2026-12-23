"""059. Continuous state, hidden-change boundaries, timing and motion export."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
from glide_scene import stream
from living_experiment import SUITE, references
from living_record import decode
from living_film import Tape
import living_control as ex


class Pipeline(unittest.TestCase):
    def test_no_hidden_clock_in_alarm(self):
        def zero(x):
            return np.zeros(x.shape[:-1]+(2,))
        z = np.zeros((2, 30, 4))
        u = np.zeros((2, 29))
        z[0, 10:, 2] += np.arange(1, 21)*.08
        z[1, 10:, 2] += 1.
        for steps in (9, 12, 13, 16, 29):
            a = ex.alarm([zero, zero], z[:, :steps+1], u[:, :steps])
            self.assertEqual(a.tolist(), [13 if steps >= 13 else -1, -1])

    def test_handoff_and_final_window(self):
        x = np.zeros((4, ex.TOTAL+1, 4))
        x[:, :ex.T] = ex.DOWN
        x[1, ex.T, 1] = .36
        x[2, -50, 0] = .081
        x[3, 8, 2] = 26.
        results = ex.score(x)
        self.assertEqual(results['settle'].tolist(), [True, False, False, False])
        self.assertEqual(results['balanced'].tolist(), [True, False, True, False])

    def test_one_start_and_film(self):
        # No true path supplied to the sham policy. All execution is still on the simulator.
        class Null:
            def __call__(self, z):
                return np.zeros(z.shape[:-1]+(2,))
            def export(self):
                return {'null': True}

        def sham(states, commands, seed, guard):
            self.assertEqual(len(states[0]), len(commands[0])+1)
            plan = dict(path=np.zeros((ex.T+1, 4)), bias=np.zeros(ex.T+1),
                        gain=np.zeros((ex.T+1, 4)), feasible=False)
            return [Null()]*len(states), [plan]*len(states)

        rank = Ranker()
        with patch.object(ex, 'identify', side_effect=sham) as trained:
            totals, model, rig, switch, alarms = ex.execute(12200010, 4, rank, lambda: None)
        self.assertEqual([c.args[1].shape[1] for c in trained.call_args_list], [512, 3572, 1600])
        self.assertEqual(rank.count, 16*ex.comparisons('059'))
        self.assertEqual(len(totals), len(ex.GROUPS['059']))
        self.assertEqual(rig.t, 8352)
        np.testing.assert_array_equal(rig.states[:, 0], np.tile(ex.DOWN, (4, 1)))
        self.assertEqual(sum(switch < rig.t), 2)
        i = model['system']
        self.assertEqual(i, min(np.flatnonzero(switch < rig.t)))
        tape = Tape(decode(model))
        self.assertEqual(tape.total, rig.t)
        self.assertEqual(tape.changes[0][0], switch[i])
        np.testing.assert_array_equal(tape.torque, rig.acts[i])
        np.testing.assert_array_equal(tape.lengths, rig.rods[i])
        diff = tape.path-rig.states[i, :, :2]
        self.assertLessEqual(np.max(abs(np.arctan2(np.sin(diff), np.cos(diff)))), .00005001)
        # Cross-check every join with one continuous integration, including failures.
        q = ex.DOWN.copy()
        for j in range(rig.t):
            q = ex.plant.step(rig.p[i], rig.rods[i, j], q, rig.acts[i, j])
            # The one-step invariant avoids compounding roundoff in chaotic motion.
            np.testing.assert_allclose(q, rig.states[i, j+1], atol=1.e-10, rtol=0)
            q = rig.states[i, j+1]
        for field in ('angles', 'motor', 'phases'):
            bad = deepcopy(model)
            bad['tape'][field] = bad['tape'][field][:-4]
            with self.assertRaises(ValueError):
                decode(bad)

    def test_fixtures_and_seeds(self):
        self.assertEqual(references(), json.loads(SUITE.reference.read_text()))
        cfg = SUITE.settings('059', 'overnight')
        self.assertEqual((cfg['base'], cfg['blocks'], cfg['machines']), (13900000, 16, 16))
        self.assertEqual(cfg['smoke_base'], cfg['base']-200)
        self.assertEqual(cfg['timing_base'], cfg['base']-100)
        self.assertEqual(SUITE.costs('059')*16, 265840)

    def test_cuda_costs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        sensed = stream(12200011, 1).normal(size=(16, 4))
        bank = dict(path=np.zeros((16, ex.T+1, 4)), gain=np.ones((16, ex.T+1, 4)),
                    bias=np.ones((16, ex.T+1)))
        gpu = Ranker(torch, True)
        for k in (0, ex.T-1, ex.T, ex.TOTAL-1):
            np.testing.assert_array_equal(ex.planner.choose(bank, sensed, k, gpu),
                                          ex.planner.choose(bank, sensed, k, Ranker()))
        self.assertEqual(gpu.count, 4*16*41)


if __name__ == '__main__':
    unittest.main()
