"""066. Integer feedback, observed-history diagnostic and model portability."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import rollout_memory as mem


class RolloutMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(15_121_508)
        cls.x = rng.integers(-800, 801, (128, 16), dtype=np.int32)
        cls.delta = rng.integers(-250, 251, (128, 4), dtype=np.int16)
        cls.query = rng.integers(-800, 801, (16, 16), dtype=np.int32)
        cls.actions = rng.integers(0, 2, (16, 8), dtype=np.uint8)
        cls.actual = rng.integers(-800, 801, (16, 8, 4), dtype=np.int32)
        cls.model = mem.fit(cls.x, cls.delta)

    def test_all_eight_steps_against_scalar_search(self):
        # Rebuild keys as threshold counts. Their L1 distance equals the Hamming cost.
        cuts = np.sort(self.x, axis=0)[16::16].T
        keys = (self.x[:, :, None] >= cuts).sum(2)
        rank = Ranker()
        with patch.object(Ranker, '__call__', side_effect=AssertionError('Float quantizer')):
            pred = self.model.rollout(self.query, self.actions, rank)
        self.assertEqual(rank.count, 16*8*128)
        self.assertEqual(pred.dtype, np.int64)
        for i, plan in enumerate(self.actions):
            history = self.query[i].astype(np.int64).reshape(4, 4).tolist()
            for t, action in enumerate(plan):
                q = np.array(history[-4:]).reshape(16, 1)
                cost = np.abs(keys-(q >= cuts).sum(1)).sum(1)
                start = int(action)*64
                ix = sorted(range(start, start+64), key=cost.__getitem__)[:15]
                change = np.sort(self.delta[ix], axis=0)[7].astype(np.int64)
                history.append((history[-1]+change).tolist())
                np.testing.assert_array_equal(pred[i, t], history[-1])
        # The fifth query has four predicted samples and no original samples.
        fifth = self.model.branches(pred[:, :4].reshape(16, 16))
        np.testing.assert_array_equal(pred[:, 4]-pred[:, 3],
                                      fifth[np.arange(16), self.actions[:, 4]])
        changed = self.actions.copy()
        changed[:, 5:] ^= 1
        np.testing.assert_array_equal(pred[:, :5], self.model.rollout(self.query, changed)[:, :5])

    def test_refresh_uses_only_past_observations(self):
        q, a, actual = self.query.copy(), self.actions.copy(), self.actual.copy()
        rank = Ranker()
        free = self.model.rollout(q, a, rank)
        fresh = self.model.refreshed(q, a, actual, rank)
        self.assertEqual(rank.count, 2*16*8*128)
        np.testing.assert_array_equal(free[:, 0], fresh[:, 0])
        np.testing.assert_array_equal(free, self.model.refreshed(q, a, free))
        np.testing.assert_array_equal(q, self.query)
        np.testing.assert_array_equal(a, self.actions)
        np.testing.assert_array_equal(actual, self.actual)
        actual[:, 3:] += 5000
        modified = self.model.refreshed(q, a, actual)
        np.testing.assert_array_equal(modified[:, :4], fresh[:, :4])
        self.assertTrue((modified[:, 4] != fresh[:, 4]).all())

    def test_branches_and_pooled_ties(self):
        x = np.zeros((32, 16), dtype=np.int16)
        y = np.repeat(np.array([[-32768, 9, -10, 7], [32767, 4, 5, -6]]), 16, axis=0)
        model = mem.fit(x, y)
        plan = np.array([[0, 0], [1, 1]])
        np.testing.assert_array_equal(model.branches(x[:1])[0], y[::16])
        np.testing.assert_array_equal(model.rollout(x[:2], plan)[:, 1], y[::16]*2)
        rank = Ranker()
        pooled = model.rollout(x[:2], plan, rank, pooled=True)
        self.assertEqual(rank.count, 2*2*32)
        np.testing.assert_array_equal(pooled[0], pooled[1])
        np.testing.assert_array_equal(pooled[1, 1], y[0]*2)
        with self.assertRaises(OverflowError):
            model.rollout(np.full((2, 16), np.iinfo(np.int64).max), plan)

    def test_roundtrip_and_validation(self):
        obj = json.loads(json.dumps(self.model.export()))
        restored = mem.Memory.restore(obj)
        np.testing.assert_array_equal(restored.rollout(self.query, self.actions),
                                      self.model.rollout(self.query, self.actions), strict=True)
        for bad in (obj['bank'], {**obj, 'format': '065'}, {**obj, 'bank': {}}):
            with self.assertRaises(ValueError):
                mem.Memory.restore(bad)
        for bad in (self.delta[:, :2], self.delta.astype(float), self.delta.astype(int)+40000):
            with self.assertRaises(ValueError):
                mem.fit(self.x, bad)
        for bad in (self.actions[:, :0], self.actions[:1], self.actions+2,
                    -self.actions.astype(int), self.actions.astype(float)):
            with self.assertRaises(ValueError):
                restored.rollout(self.query, bad)
        with self.assertRaises(ValueError):
            restored.rollout(self.query.astype(float), self.actions)
        with self.assertRaises(ValueError):
            restored.refreshed(self.query, self.actions, self.actual[:, :-1])

    def test_cuda_recursion(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rank = Ranker(torch, True)
        for pooled in (False, True):
            run = self.model.rollout
            np.testing.assert_array_equal(run(self.query, self.actions, rank, pooled=pooled),
                                          run(self.query, self.actions, pooled=pooled))
        run = self.model.refreshed
        np.testing.assert_array_equal(run(self.query, self.actions, self.actual, rank),
                                      run(self.query, self.actions, self.actual))
        self.assertEqual(rank.count, 3*16*8*128)


if __name__ == '__main__':
    unittest.main()
