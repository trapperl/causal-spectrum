"""080. Patch sharing, held-out views, image pairing and saved-record integrity."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

import lag_core
import next_digits as d


class RegionSharing(unittest.TestCase):
    def test_pixels_matched_and_tags_control_sharing(self):
        rng = np.random.default_rng(487)
        x = rng.integers(2, size=(5, 784), dtype=np.uint8)
        tied = d._patch_rows(x, True).reshape(4, 5, 146)
        untied = d._patch_rows(x, False).reshape(4, 5, 146)
        np.testing.assert_array_equal(tied[:, :, :-2], untied[:, :, :-2])
        self.assertFalse(tied[:, :, -2:].any())
        self.assertEqual(len(d.GROUPS), 25)
        for i, tag in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            np.testing.assert_array_equal(untied[i, :, -2:], [tag]*5)
            for region, group in enumerate(d.GROUPS):
                y, x0 = divmod(region, 5)
                top, left = 1+4*y+2*tag[0], 1+4*x0+2*tag[1]
                expected = x.reshape(-1,28,28)[:, top:top+8:2, left:left+8:2]
                np.testing.assert_array_equal(tied[i][:, group[:16]], expected.reshape(5, 16))
                self.assertEqual(group[-2:], (144, 145))

    def test_tying_merges_observations_at_identical_addresses(self):
        # One all-zero patch per region. Each of the four reads should
        # increment one shared entry or four distinct tagged entries.
        x = np.zeros((8, 784), np.uint8)
        y = np.tile([0, 1], 16).astype(np.uint8)
        ex = lag_core.Experiment('cpu')
        for tied, keys, local in ((True, 25, 16), (False, 100, 4)):
            rows = d._patch_rows(x, tied)
            model = ex.fit(str(tied), rows, y, d.GROUPS, 2)
            self.assertEqual(model.model.record['model']['rows'], keys)
            scores = model.scores(rows)
            vote = (65536*local//(2*local+2))*1024
            self.assertTrue((scores[:, :2] == 32769 + 25*vote).all())
            self.assertTrue((scores[:, 2:] == 1).all())

    def test_votes_are_added_per_image_before_argmax(self):
        class Fake:
            def scores(self, rows):
                scores = np.ones((len(rows), 256), np.int64)
                scores[0::2, 1] += 10
                scores[1::2, 4] += 20
                scores[-2, 2] += 50
                scores[-1, 3] += 80
                return scores
        np.testing.assert_array_equal(
            d._patch_answers(Fake(), np.zeros((2, 784), np.uint8), True), [2, 3])

    def test_displacement_and_shear_do_not_wrap(self):
        x = np.arange(784).reshape(1, 784)
        src = x.reshape(28, 28)
        for view in d.VIEWS:
            expected = np.zeros_like(src)
            for i, row in enumerate(src):
                dy, dx = d.SHIFTS.get(view, (0, 0))
                if view in d.SHEARS:
                    dx = d.SHEARS[view]*round((i-13.5)/4.5)
                if 0 <= i+dy < 28:
                    for j, value in enumerate(row):
                        if 0 <= j+dx < 28:
                            expected[i+dy, j+dx] = value
            np.testing.assert_array_equal(d._view(x,view).reshape(28,28), expected)

    def test_freeze_before_labels_and_recompute_saved_metrics(self):
        events = []
        original = d.idx._idx
        predict = lag_core.ByteModel.predict
        scores = lag_core.ByteModel.scores

        def decode(raw, n, images):
            if n == 101 and not images:
                events.append('test labels')
            return original(raw, n, images)

        def count_scores(model, query):
            events.append('scores')
            return scores(model, query)

        def count_predict(model, query):
            events.append('predict')
            return predict(model, query)

        ex = lag_core.Experiment('cpu')
        with patch.dict(d.SIZES, smoke=(180, 101)), patch.object(d.idx, '_idx', decode), \
                patch.object(lag_core.ByteModel, 'scores', count_scores), \
                patch.object(lag_core.ByteModel, 'predict', count_predict):
            record = json.loads(json.dumps(d.run('smoke', 8718, ex), sort_keys=True))
            self.assertEqual(events, ['scores']*(2*len(d.VIEWS)) +
                             ['predict']*len(d.VIEWS) + ['test labels'])
            self.assertIsNone(record['decision'])

            def audit(r):
                d.verify('smoke', 8718, r, ex.records, ex.selections)
            audit(record)
            for keys, value in [(('paired','untied','shift','se'), 1.),
                                (('methods','shared','correct_bits_le_base64','up'), ''),
                                (('methods','shared','accuracy','shear'), 4.),
                                (('decision',), dict(passed=True))]:
                bad = copy.deepcopy(record)
                entry = bad
                for k in keys[:-1]:
                    entry = entry[k]
                entry[keys[-1]] = value
                with self.assertRaises(ValueError):
                    audit(bad)
            ex.records['shared']['stored_bytes'] += 1
            with self.assertRaises(ValueError):
                audit(record)

    def test_decisions_and_image_level_uncertainty(self):
        pair = dict(shift=dict(gain=.04, se=.02), clean=dict(gain=0., se=.01))
        self.assertFalse(d._decision(pair, 10, 20)['passed'])
        pair['shift']['gain'] += .001
        self.assertTrue(d._decision(pair, 10, 20)['passed'])
        self.assertFalse(d._decision(pair, 10, 10)['passed'])
        pair['clean']['se'] = .015
        self.assertFalse(d._decision(pair, 10, 20)['passed'])
        hit = np.array([True, False, True, False])
        metrics = d._metrics(dict.fromkeys(d.VIEWS, hit))
        comparison = d.previous._paired(metrics, {k: np.zeros(4) for k in metrics})
        self.assertEqual(comparison['shift'],comparison['clean'])
        self.assertAlmostEqual(comparison['shift']['se'], np.sqrt(1/12))


if __name__ == '__main__':
    unittest.main()
