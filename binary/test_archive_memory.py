"""026 storage and retrieval in isolation, with a noiseless development fixture."""
from copy import deepcopy
import json
import unittest

import numpy as np

import archive_memory as archive
import archive_scene as scene
import cumulative_memory as previous
from scientist_experiment import FIXED
import scientist_model as sm


IDS = np.asarray(FIXED)
BASE = 2783500


def teach(store, curve):
    return store.update(curve, IDS, sm.DESIGN[IDS] @ curve, 42, sm.DESIGN[42] @ curve)


class ArchiveMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        worlds = scene.worlds(BASE, 16)
        cls.curves = scene.response(worlds, np.broadcast_to(sm.GRID, (16, 33)))
        store = archive.Archive()
        for curve in cls.curves:
            teach(store, curve)
        cls.full = store.export()
        # Each row starts from linear motion and one known, fitted shape.
        shapes = [sm.evaluate(e['op']) for e in store.saved] + list(store.live.snapshot())
        targets = np.stack([*(sm.GRID+.39*g for g in shapes), sm.GRID])
        cls.trials = np.asarray(archive.TRIALS)
        cls.y = np.einsum('tij,nj->nti', sm.DESIGN[cls.trials], targets)

    def test_evicted_snapshot_is_independent(self):
        store = archive.Archive()
        for curve in self.curves[:8]:
            teach(store, curve)
        self.assertFalse(store.saved)
        oldest = store.live.slots[0]
        expected = deepcopy(oldest['op'])
        teach(store, self.curves[8])
        self.assertFalse(store.saved)
        event = teach(store, self.curves[9])
        self.assertEqual(event['removed'], oldest['id'])
        oldest['op']['coef'][0] += 1
        entry, = store.saved
        self.assertEqual(set(entry), {'id', 'key', 'op'})
        self.assertEqual(entry['op'], expected)
        np.testing.assert_allclose(entry['key'], sm.DESIGN[FIXED[0]] @ sm.evaluate(expected))

    def test_fifo_and_resume_with_pending_shape(self):
        store = archive.Archive.restore(self.full)
        self.assertEqual([e['id'] for e in store.saved], [1, 2, 3, 4])
        teach(store, self.curves[0])
        payload = json.loads(json.dumps(store.export()))
        copy = archive.Archive.restore(payload)
        self.assertEqual(copy.export(), payload)
        payload['saved'][0]['op']['coef'][0] += 1
        payload['saved'][1]['key'][0] += 1
        self.assertEqual(copy.export(), store.export())
        for curve in self.curves[1:4]:
            self.assertEqual(teach(store, curve), teach(copy, curve))
        self.assertEqual(copy.export(), store.export())
        self.assertEqual([e['id'] for e in store.saved], [3, 4, 5, 6])
        self.assertEqual([e['id'] for e in store.live.slots], [7, 8, 9, 10])

    def test_reject_invalid_saved_entries(self):
        one = self.full['saved'][0]
        for invalid in (dict(id=0), dict(id=True), dict(id=5), dict(id=9),
                        dict(key=[0.]*4), dict(key=[0.]), dict(key=[np.nan]*4),
                        dict(op=dict(one['op'], denom=-2))):
            with self.assertRaises(ValueError):
                archive.Archive.restore(dict(self.full, saved=[dict(one, **invalid)]))
        for bad in (dict(format='unknown'), dict(saved=None), dict(saved=[one, one]),
                    dict(saved=self.full['saved']+[one])):
            with self.assertRaises(ValueError):
                archive.Archive.restore(dict(self.full, **bad))

    def test_empty_archive_uses_only_active(self):
        store = archive.Archive()
        for curve in self.curves[:8]:
            teach(store, curve)
        for k in (1, 2):
            result = archive.read(store, self.y[:, :k])
            self.assertFalse(result['candidate'].any())
            self.assertFalse(result['accepted'].any())
            for name in ('gate', 'forced'):
                np.testing.assert_array_equal(result[name], result['active'])
            wide = archive.controls(store, self.y[:, :k])['wide']
            np.testing.assert_allclose(wide, result['active'])

    def test_read_admits_matches_and_abstains_on_active_and_linear(self):
        store = archive.Archive.restore(self.full)
        for k in (1, 2):
            result = archive.read(store, self.y[:, :k])
            np.testing.assert_array_equal(result['candidate'][:4], [1, 2, 3, 4])
            np.testing.assert_array_equal(result['accepted'], [True]*4+[False]*5)
            np.testing.assert_array_equal(result['gate'][:4], result['forced'][:4])
            np.testing.assert_array_equal(result['gate'][4:], result['active'][4:])
        self.assertEqual(store.export(), self.full)

    def test_predictions_match_025_including_singleton_refit(self):
        store = archive.Archive.restore(self.full)
        for k in (1, 2):
            y, ids = self.y[:, :k], self.trials[:k]
            result = dict(archive.read(store, y), **archive.controls(store, y))
            for name, bank in (('active', store.live.snapshot()), ('cold', ()),
                               ('recent', store.live.snapshot(recent=True))):
                means, _ = previous.predict(bank, ids, y)
                np.testing.assert_allclose(result[name], means, atol=2e-11, rtol=0)
            for i, entry in enumerate(store.saved):
                means, winners = previous.predict((sm.evaluate(entry['op']),), ids, y[i:i+1])
                self.assertEqual(winners, ['G1'])
                np.testing.assert_allclose(result['forced'][i], means[0], atol=2e-11, rtol=0)

    def test_batch_order_and_future_observation(self):
        store = archive.Archive.restore(self.full)
        order = np.random.default_rng(BASE).permutation(len(self.y))
        for k in (1, 2):
            original = archive.read(store, self.y[:, :k])
            shuffled = archive.read(store, self.y[order, :k])
            for key, values in original.items():
                np.testing.assert_allclose(shuffled[key], values[order], atol=2e-11, rtol=0)
        first = archive.read(store, self.y[:, :1])
        conflict = self.y.copy()
        conflict[:, 1] += np.array([1., -1., 1., -1.])
        both = archive.read(store, conflict)
        np.testing.assert_array_equal(first['candidate'], both['candidate'])
        self.assertTrue(first['accepted'].any())
        self.assertFalse(both['accepted'].any())
        self.assertEqual(store.export(), self.full)

    def test_bad_readings(self):
        for y in (self.y[:, 0], self.y[:0], self.y[..., :3], np.zeros((1, 3, 4)),
                  np.full((1, 1, 4), np.inf)):
            with self.assertRaises(ValueError):
                archive.read(archive.Archive(), y)


if __name__ == '__main__':
    unittest.main()
