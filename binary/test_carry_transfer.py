"""061. Check coefficient transfer, information budgets and paired scoring."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import carry_transfer as ex
from free_fit import Law, SIZE
from scaling_fit import Scaling


BASE = 15_000_070


def law(pair, scale=1.):
    a, b = pair
    w = np.zeros((SIZE, 2))
    w[3, 0] = -scale*a**.75*b**1.5
    w[6, 1] = (1.+scale)*a**1.25 + (5.-scale)/b
    return Law(w, 1, .02*scale)


def donor(scale, reverse=False):
    center = [.4+.03*scale, .3-.02*scale]
    a, b = center
    pair = [[(1.+scale)*a**1.25, 1.25, 0.], [(5.-scale)/b, 0., -1.]]
    terms = [[3, 0, [[-scale*a**.75*b**1.5, .75, 1.5]], None],
             [6, 1, pair[::-1] if reverse else pair, None]]
    return Scaling(center, 1, .02*scale, terms)


def zero_plan(*_):
    size = ex.planner.T+1
    return dict(path=np.zeros((size, 4)), gain=np.zeros((size, 4)),
                bias=np.zeros(size), feasible=False)


class Transfer(unittest.TestCase):
    def setUp(self):
        self.memory = ex.pool([donor(1.), donor(2., True), donor(3.)])

    def test_recenter_alignment_and_new_amplitudes(self):
        points = np.array([[.4, .3], [.35, .26]])
        target = np.array([.61, .2])
        before = deepcopy(self.memory)
        np.testing.assert_allclose(ex.predict(self.memory, target).weights, law(target, 2.).weights)
        anchors = [law(x, 4.) for x in points]
        model = ex.calibrate(self.memory, points, anchors)
        self.assertEqual(self.memory, before)
        restored = ex.predict(json.loads(json.dumps(model)), target)
        np.testing.assert_allclose(restored.weights, law(target, 4.).weights, atol=1.e-10)
        self.assertEqual(restored.factor, .08)
        single = ex.calibrate(self.memory, points[:1], anchors[:1])
        np.testing.assert_allclose(ex.predict(single, points[0]).weights, anchors[0].weights)
        with self.assertRaises(ValueError):
            ex.calibrate(self.memory, points[:1], anchors)

    def test_small_budgets_exclude_unseen_equations(self):
        _, source, targets = ex.data.split(BASE)
        fits = [law(pair) for pair in source]
        banks, _, order = ex.transfer(self.memory, source, fits, targets)
        self.assertEqual(len(set(order)), 4)
        self.assertEqual(order[0], len(source)-1)
        changed = [law(pair, 3.) if i not in order[:2] else fits[i]
                   for i, pair in enumerate(source)]
        after, _, _ = ex.transfer(self.memory, source, changed, targets)
        for name in ('carry0', 'carry1', 'carry2', 'near1', 'near2', 'fresh2'):
            self.assertEqual([x.export() for x in banks[name]], [x.export() for x in after[name]])
        self.assertNotEqual(banks['full17'][0].export(), after['full17'][0].export())
        np.testing.assert_allclose([z.weights[3, 0] for z in banks['fresh4']],
                                   [law(x).weights[3, 0] for x in targets])

    def test_block_pairing_frozen_before_launch(self):
        seeds = []
        def observe(base, params, rods, guard):
            seeds.append(base)
            return [law(x) for x in rods], np.zeros(len(rods), bool)

        rank = Ranker()
        with (patch.object(ex.data, 'observe', side_effect=observe),
              patch.object(ex.planner, 'plan', side_effect=zero_plan) as plan,
              patch.object(ex, 'attempt', wraps=ex.attempt) as fly):
            totals, model = ex.run('061', BASE, 16, rank, lambda: None)
        self.assertEqual(seeds, [BASE+1, BASE+2, BASE+3, BASE])
        self.assertEqual(fly.call_count, 1)
        self.assertEqual({call.args[1] for call in plan.call_args_list}, {model['seed']})
        self.assertEqual(model['target_probes'], 0)
        self.assertEqual(rank.count, ex.comparisons('061')*16)
        self.assertEqual(rank.count, 1_023_360)
        self.assertEqual(totals['source_speed']['explore']['n'], 68)
        self.assertEqual(totals['outside']['carry2']['n'], 6)
        for group, scores in totals.items():
            for key, value in scores.items():
                bits = model['outcomes'][group][key]
                self.assertEqual(value, dict(correct=bits.count('1'), n=len(bits)))
        self.assertLess(len(json.dumps(model, indent=2, allow_nan=False)), 100*1024)
        with self.assertRaises(ValueError):
            ex.run('061', BASE, 32, rank, lambda: None)


if __name__ == '__main__':
    unittest.main()
