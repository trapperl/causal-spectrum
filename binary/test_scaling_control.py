"""060. Test the information boundary, controls, outcomes, audit and exact ranking."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
from free_fit import Law, SIZE
from glide_experiment import fingerprint
import scaling_control as ex
from scaling_audit import verify_evidence, unpack
from scaling_experiment import SUITE


BASE = 12500006


def synthetic(rod):
    w = np.zeros((SIZE, 2))
    a, b = rod
    w[2] = [4.*a**1.25*b**.6, 2./a]
    w[0] = [1., -1.]
    return Law(w, 4, .12)


def zero_plan(*_):
    size = ex.planner.T+1
    return dict(path=np.zeros((size, 4)), gain=np.zeros((size, 4)),
                bias=np.zeros(size), feasible=False)


class FirstSwing(unittest.TestCase):
    def test_ablation_and_transfer_to_unseen_lengths(self):
        _, source, targets = ex.data.split(BASE)
        fits = list(map(synthetic, source))
        order = np.arange(len(fits))[::-1]
        laws, model, _ = ex.transfer(source, fits, targets, order)
        self.assertEqual(tuple(laws), ex.METHODS[:-1])
        self.assertFalse(ex.discovered(ex.powers(model)))
        np.testing.assert_allclose(ex.powers(model), [1.25, .6], atol=1.e-8)
        for j, target in enumerate(targets):
            a, b = laws['learned'][j], laws['fixed_term'][j]
            np.testing.assert_allclose(a.weights, synthetic(target).weights, atol=1.e-9)
            np.testing.assert_array_equal(np.argwhere(a.weights != b.weights), [[2, 0]])
            self.assertAlmostEqual(b.weights[2, 0], fits[-1].weights[2, 0])
            self.assertEqual((a.index, a.factor), (b.index, b.factor))
        self.assertFalse(ex.discovered(None))
        self.assertFalse(ex.discovered([-2., .2]))
        with self.assertRaises(ValueError):
            ex.transfer(source, fits, targets, np.zeros(len(fits), int))

    def test_all_plans_frozen_before_first_action_and_audit(self):
        _, source, _ = ex.data.split(BASE)
        fits = [synthetic(z) for z in source]
        calls = []
        take = ex.first_try

        def observe(base, params, rods, guard):
            calls.append('observe')
            np.testing.assert_array_equal(rods, source)
            return fits, np.zeros(len(fits), bool)

        def solve(law, seed, guard):
            calls.append(seed)
            return zero_plan()

        def fly(*args):
            calls.append('fly')
            return take(*args)

        with (patch.object(ex.data, 'observe', side_effect=observe),
              patch.object(ex.planner, 'plan', side_effect=solve),
              patch.object(ex, 'first_try', side_effect=fly)):
            row = SUITE.block('060', BASE, 16)
        self.assertEqual(calls[0], 'observe')
        self.assertEqual(calls[-1], 'fly')
        self.assertEqual(set(calls[1:-1]), {row['model']['seed']})
        self.assertEqual(calls.count('fly'), 1)
        self.assertEqual(row['comparisons'], 606960)
        self.assertEqual(len(row['scores']), 87)
        self.assertEqual(row['scores'][SUITE.columns('060').index('settle/learned')], 0)
        m = row['model']
        self.assertEqual(m['target_probes'], 0)
        for bank in m['flight']['tapes']:
            for tape in bank:
                q, u = unpack(tape)
                np.testing.assert_allclose(np.cos(q), np.tile([-1., 1.], (261, 1)), atol=1.e-6)
                np.testing.assert_array_equal(u, np.zeros(260))
        summary = dict(identity=dict(settings=dict(blocks=1, base=BASE, stride=100)),
                       block_scores=[row['scores']], score_columns=SUITE.columns('060'))
        families = [m['evidence']]
        audit = dict(families=families, digest=fingerprint(families), model_digest=fingerprint(m))
        verify_evidence(summary, m, audit)
        fake = deepcopy(summary)
        fake['block_scores'][0][SUITE.columns('060').index('settle/learned')] = 1
        with self.assertRaises(ValueError):
            verify_evidence(fake, m, audit)
        bad = deepcopy(m['flight']['tapes'][0][0])
        bad['angles'] = bad['angles'][:-4]
        with self.assertRaises(ValueError):
            unpack(bad)

    def test_actual_motor_response_matters(self):
        class Response:
            def __init__(self, c):
                self.c = c

            def __call__(self, z):
                return np.stack([z[..., 4]*(1.+self.c*np.cos(z[..., 1])), z[..., 1]], axis=-1)

        laws = {k: [Response(0.)]*ex.data.TARGET for k in ex.METHODS}
        laws['learned'][0] = Response(.03)
        ok, errors = ex.diagnostics(laws, BASE)
        self.assertTrue(ok.all())
        self.assertAlmostEqual(errors[0, 0], .03)
        self.assertEqual(np.sum(errors > .02), 1)

    def test_seed_and_budget(self):
        self.assertEqual({'060': SUITE.truth('060')}, json.loads(SUITE.reference.read_text()))
        cfg = SUITE.settings('060', 'overnight')
        self.assertEqual((cfg['base'], cfg['blocks'], cfg['machines']), (14000000, 16, 16))
        self.assertEqual(SUITE.costs('060')*16, 606960)

    def test_cuda_commands_match(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        gpu = Ranker(torch, True)
        n = ex.data.TARGET*len(ex.METHODS)
        bank = ex.planner.stack([zero_plan() for _ in range(n)])
        rng = np.random.default_rng(BASE)
        bank['gain'][:] = rng.normal(size=bank['gain'].shape)
        for step in (0, 159, 160, 259):
            z = rng.normal(size=(n, 4))
            np.testing.assert_array_equal(ex.planner.choose(bank, z, step, gpu),
                                          ex.planner.choose(bank, z, step, Ranker()))
        self.assertEqual(gpu.count, n*4*41)


if __name__ == '__main__':
    unittest.main()
