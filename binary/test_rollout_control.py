"""066. Hidden futures, branching plans and the independent training sample."""
from base64 import b64decode
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
from rollout_audit import decode
import rollout_control as ex
from rollout_experiment import SUITE
from rollout_memory import Memory, fit
from study_review import peer_sample


BASE = 15_124_008


class RolloutControl(unittest.TestCase):
    def test_two_branches_and_common_noise(self):
        actions = ex.plans(BASE, 128)
        self.assertTrue((actions[::2, :4] == actions[1::2, :4]).all())
        self.assertTrue((actions[:, :4].min(1) == 0).all())
        self.assertTrue((actions[:, :4].max(1) == 1).all())
        self.assertTrue((actions[::2, 4:] == 0).all() and (actions[1::2, 4:] == 1).all())
        _, state = ex.history(BASE, 64, 66003)
        truth = ex.measure(BASE, state, actions, 66005, paired=True)
        np.testing.assert_array_equal(truth[::2, :4], truth[1::2, :4])
        self.assertTrue((truth[::2, 4:] != truth[1::2, 4:]).any())
        with patch.object(ex.plant, 'step', side_effect=lambda p, l, z, u: z):
            constant = ex.measure(BASE, state, actions, 66005, paired=True)
        np.testing.assert_array_equal(constant[::2], constant[1::2])

    def test_free_guesses_saved_before_simulation_and_export(self):
        original, forecast, save = ex.measure, ex.forecast, ex.encode
        events = []

        def measured(base, state, actions, part, *, paired=False):
            events.append(part)
            if not paired:
                self.assertEqual(actions.shape, (4096, 1))
                self.assertTrue((actions[:2048] == 0).all() and (actions[2048:] == 1).all())
            return original(base, state, actions, part, paired=paired)

        def locked(*args):
            events.append('rollout')
            with patch.object(ex.plant, 'step', side_effect=AssertionError('Used simulator')):
                return forecast(*args)

        def encoded(a):
            events.append('save')
            return save(a)

        with (patch.object(ex, 'measure', side_effect=measured),
              patch.object(ex, 'forecast', side_effect=locked),
              patch.object(ex, 'encode', side_effect=encoded)):
            d = SUITE.block('066', BASE, 16)
        self.assertEqual(events, [66002, 'rollout']+['save']*7+[66005, 'save', 'save'])
        self.assertEqual(d['comparisons'], 2008848)
        self.assertEqual(d['sizes'], [8]*48)
        row = d['model']
        x = np.frombuffer(b64decode(row['initial']), '<i2').reshape(-1, 16)
        actions = np.unpackbits(np.frombuffer(bytes.fromhex(row['actions']), np.uint8),
                                bitorder='little').reshape(-1, 8)
        model = Memory.restore(row['memory'])
        path = model.rollout(x.repeat(2, axis=0), actions)
        self.assertEqual(sha256(path.astype('<i8').tobytes()).hexdigest(), row['state_digest'])
        np.testing.assert_array_equal(path[:, :, :2], decode(row['predictions']['packed'], 16))

    def test_corrupting_later_observations_affects_only_diagnostic(self):
        original = ex.measure

        def alter(*args, **kwargs):
            values = original(*args, **kwargs)
            if kwargs.get('paired'):
                values[:, 3:, 0] += 700
            return values

        a = SUITE.block('066', BASE+1, 16)['model']
        with patch.object(ex, 'measure', side_effect=alter):
            b = SUITE.block('066', BASE+1, 16)['model']
        self.assertNotEqual(a['observed'], b['observed'])
        self.assertEqual(a['state_digest'], b['state_digest'])
        self.assertEqual(a['memory'], b['memory'])
        for m, path in a['predictions'].items():
            if m == 'refreshed':
                p, q = decode(path, 16), decode(b['predictions'][m], 16)
                np.testing.assert_array_equal(p[:, :4], q[:, :4])
                self.assertTrue((p[:, 4:] != q[:, 4:]).any())
            else:
                self.assertEqual(path, b['predictions'][m])

    def test_same_midpoint_and_shared_step_response(self):
        rng = np.random.default_rng(BASE)
        x = rng.integers(-100, 100, (128, 16))
        y = rng.integers(-100, 100, (128, 4))
        bank = fit(x, y)
        actions = ex.plans(BASE, 16)
        query = x[:8].repeat(2, axis=0)
        fixed = ex.fixed_path(bank, y, query, actions, None)
        gap = np.sort(y[64:], axis=0)[31]-np.sort(y[:64], axis=0)[31]
        np.testing.assert_array_equal(fixed[1::2, 4]-fixed[::2, 4], np.tile(gap, (8, 1)))
        pair = bank.branches(fixed[::2, :4].reshape(8, 16))
        local_sum = pair.astype(np.int64).sum(1)
        twice = fixed[::2, 4]+fixed[1::2, 4]-2*fixed[::2, 3]
        self.assertTrue(((local_sum-twice >= 0) & (local_sum-twice <= 1)).all())

    def test_fork_shares_five_searches_without_changing_any_state(self):
        rng = np.random.default_rng(BASE+2)
        x = rng.integers(-500, 500, (256, 16))
        bank = fit(x, rng.integers(-1000, 1000, (256, 4)))
        query = x[:32].repeat(2, axis=0)
        actions = ex.plans(BASE, 64)
        shared, separate = Ranker(), Ranker()
        np.testing.assert_array_equal(bank.forked(query, actions, shared),
                                      bank.rollout(query, actions, separate), strict=True)
        self.assertEqual(shared.count, 11*32*256)
        self.assertEqual(separate.count, 16*32*256)
        for i in (0, 4, 7):
            bad = actions.copy()
            bad[1, i] ^= 1
            with self.assertRaises(ValueError):
                bank.forked(query, bad)
        query[1, 1] += 1
        with self.assertRaises(ValueError):
            bank.forked(query, actions)

    def test_smoke_and_profiles(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), {'066': SUITE.truth('066')})
        cfg = SUITE.settings('066', 'overnight')
        self.assertEqual((cfg['base'], cfg['blocks'], cfg['machines']), (16500000, 16, 128))
        self.assertEqual(peer_sample('066'), 13)
        self.assertEqual(SUITE.costs('066')*128, 16070784)


if __name__ == '__main__':
    unittest.main()
