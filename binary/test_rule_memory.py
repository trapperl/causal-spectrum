"""067. Integer fitting, independent scalar execution and the simulator boundary."""
from base64 import b64decode
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import pend_discover as plant
import rule_control as ex
from rule_experiment import SUITE
import rule_memory as mem
from study_review import peer_sample


BASE = 15_130_801


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(BASE)
        cls.x = rng.integers(-3000, 3001, (128, 16), dtype=np.int32)
        cls.delta = rng.integers(-500, 501, (128, 4), dtype=np.int32)
        cls.actions = ex.plans(BASE, 16)

    def test_scalar_execution_without_memory_or_simulation(self):
        x, y = self.x.copy(), self.delta.copy()
        model = mem.fit(x, y)
        self.assertEqual(sum(a.nbytes for a in vars(model).values()), 1488)
        self.assertEqual(set(vars(model)), {'thresholds', 'tables', 'push'})
        np.testing.assert_array_equal(model.thresholds, np.sort(x, axis=0)[16::16].T)
        x.fill(0)
        y.fill(0)
        query = self.x[:8].repeat(2, axis=0)
        saved = json.loads(json.dumps(model.export()))
        copy = mem.Program.restore(saved)
        with (patch.object(ex.rollout_memory, 'fit', side_effect=AssertionError('Search')),
              patch.object(plant, 'step', side_effect=AssertionError('Physics'))):
            pred = copy.rollout(query, self.actions)
        self.assertEqual(copy.export(), saved)
        np.testing.assert_array_equal(pred, model.rollout(query, self.actions), strict=True)
        for i, plan in enumerate(self.actions):
            history = query[i].tolist()
            for t, push in enumerate(plan):
                change = saved['push'][int(push)].copy()
                for j, value in enumerate(history):
                    k = sum(value >= v for v in saved['thresholds'][j])
                    for c in range(4):
                        change[c] += saved['tables'][j][k][c]
                state = [a+b for a, b in zip(history[-4:], change, strict=True)]
                self.assertEqual(state, pred[i, t].tolist())
                history = history[4:]+state

    def test_exact_constant_action_and_ignored_command(self):
        x = np.zeros((64, 16), np.int32)
        y = np.repeat(np.array([[-3, -8, 10, 4], [2, 5, -7, -4]]), 32, axis=0)
        model = mem.fit(x, y)
        self.assertFalse(model.tables.any())
        q = x[:16]
        np.testing.assert_array_equal(model.rollout(q, self.actions),
                                      y[::32][self.actions].cumsum(1))
        blind = model.rollout(q, self.actions, ignore_action=True)
        np.testing.assert_array_equal(blind[0, 0], [-1, -2, 2, 0])
        np.testing.assert_array_equal(blind[::2], blind[1::2])

    def test_single_varying_coordinate_and_shrinkage(self):
        x = np.zeros((256, 16), dtype=np.int32)
        x[:, 15] = np.arange(256) % 8
        y = np.broadcast_to(np.where(x[:, 15:] < 4, -90, 90), (256, 4))
        model = mem.fit(x, y)
        # Each bin contains 32 examples. Sixteen zero pseudo-observations
        # reduce the conditional means by one third.
        np.testing.assert_array_equal(model.tables[-1, :, 0], [-60]*4+[60]*4)
        self.assertFalse(model.tables[:-1].any())
        self.assertFalse(model.push.any())
        np.testing.assert_array_equal(model.rollout(x[:16], self.actions)[:, 0]-x[:16, -4:],
                                      y[:16]*2//3)

    def test_variants_and_validation(self):
        for current, bins in [(True, 8), (False, 32)]:
            m = mem.fit(self.x, self.delta, bins=bins, current=current)
            self.assertEqual(m.tables.shape, (4 if current else 16, bins, 4))
            test = self.x[:16].copy()
            path = m.rollout(test, self.actions)
            np.testing.assert_array_equal(mem.Program.restore(m.export()).rollout(
                test, self.actions), path)
            if current:
                test[:, :-4] += 9000
                np.testing.assert_array_equal(m.rollout(test, self.actions), path)
        obj = m.export()
        for key, bad in [('format', '066'), ('push', [[40000]*4]*2), ('tables', []),
                         ('thresholds', [[7,6,5,4,3,2,1]]*16)]:
            with self.assertRaises(ValueError):
                mem.Program.restore({**obj, key: bad})
        for bad in [self.actions+2, self.actions[:, :0], self.actions.astype(float)]:
            with self.assertRaises(ValueError):
                m.rollout(test, bad)
        for bad in [self.delta.astype(float), self.delta+34000, self.delta[:, :2]]:
            with self.assertRaises(ValueError):
                mem.fit(self.x, bad)
        with self.assertRaises(ValueError):
            m.rollout(test.astype(float), self.actions)

    def test_saves_before_futures_and_replays_all_states(self):
        events = []
        run, save, observe = ex.forecast, ex.encode, ex.measure

        def forecast(*args):
            events.append('predict')
            with patch.object(plant, 'step', side_effect=AssertionError('Used simulator')):
                return run(*args)

        def record(a):
            events.append('save')
            return save(a)

        def measure(base, state, actions, part, **kwargs):
            events.append(part)
            return observe(base, state, actions, part, **kwargs)

        with (patch.object(ex, 'measure', side_effect=measure),
              patch.object(ex, 'forecast', side_effect=forecast),
              patch.object(ex, 'encode', side_effect=record)):
            data = SUITE.block('067', BASE, 16)
        self.assertEqual(events, [67002, 'predict']+['save']*8+[67005, 'save'])
        self.assertEqual(data['comparisons'], 894736)
        self.assertEqual(data['sizes'], [8]*48)
        row = data['model']
        model = mem.Program.restore(row['program'])
        x = np.frombuffer(b64decode(row['initial']), '<i2').reshape(-1, 16).repeat(2, axis=0)
        actions = np.unpackbits(np.frombuffer(bytes.fromhex(row['actions']), np.uint8),
                                bitorder='little').reshape(-1, 8)
        path = model.rollout(x, actions)
        self.assertEqual(ex.encode(path[:, :, :2]), row['predictions']['rules'])
        self.assertEqual(sha256(path.astype('<i8').tobytes()).hexdigest(), row['state_digest'])

    def test_changed_future_cannot_change_predictions(self):
        original = ex.measure

        def altered(*args, **kwargs):
            data = original(*args, **kwargs)
            if kwargs.get('paired'):
                data[:, :, 1] -= 750
            return data

        row = SUITE.block('067', BASE+1, 16)['model']
        with patch.object(ex, 'measure', side_effect=altered):
            other = SUITE.block('067', BASE+1, 16)['model']
        self.assertNotEqual(row['observed'], other['observed'])
        for key in ('program', 'state_digest', 'predictions'):
            self.assertEqual(row[key], other[key])

    def test_seed_profiles_and_budget(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), {'067': SUITE.truth('067')})
        cfg = SUITE.settings('067', 'overnight')
        self.assertEqual((cfg['base'], cfg['blocks'], cfg['machines']), (16600000, 16, 128))
        self.assertEqual(peer_sample('067'), 5)
        self.assertEqual(SUITE.costs('067')*128, 7157888)

    def test_cuda_comparators(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rank = Ranker(torch, True)
        bank = ex.rollout_memory.fit(self.x, self.delta)
        q = self.x[:8].repeat(2, axis=0)
        np.testing.assert_array_equal(bank.forked(q, self.actions, rank),
                                      bank.rollout(q, self.actions))
        np.testing.assert_array_equal(ex.fixed_path(bank, self.delta, q, self.actions, rank),
                                      ex.fixed_path(bank, self.delta, q, self.actions, None))
        self.assertEqual(rank.count, 8*27*128)


if __name__ == '__main__':
    unittest.main()
