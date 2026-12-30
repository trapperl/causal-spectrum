"""Public frozen assignment fixtures. Only deterministic NumPy vectors."""
import json
import unittest

import numpy as np

if __package__:
    from . import score
else:
    import score


def records():
    result = []
    for i in range(8):
        text = np.zeros(256, dtype=np.int64)
        text[0] = i
        image = np.zeros((56, 32, 32, 3), dtype=np.uint8)
        audio = np.repeat(np.arange(56, dtype=np.int16), 1000).reshape(56, 1000)
        result.append((image, audio, text))
    return result


def predict(batch, mode, enhanced=True):
    rgb, pcm, text, horizon, _, future = batch
    np.testing.assert_array_equal(pcm[:, 0, 0]*32768, np.tile([0, 24], 8))
    np.testing.assert_array_equal(future[:, 0]*32768, pcm[:, 15, 0]*32768 + horizon)
    np.testing.assert_array_equal(text[:, 0], np.repeat(np.arange(8), 2))
    assert rgb.shape[0] == 16
    ids = np.arange(16)
    basis = np.eye(128)[ids]
    target = np.stack([basis, basis, basis[ids//2]], axis=1)
    pred = target.copy()
    carry = np.stack([np.zeros_like(basis), basis[ids ^ 1]], axis=1)
    if not enhanced or mode == 'no_memory':
        pred[:, 1] = basis[ids ^ 1]
    if mode == 'no_children':
        pred.fill(0)
    novel = np.zeros((16, 2), dtype=bool)
    depth = np.zeros((16, 2), dtype=int)
    if enhanced:
        novel[:3, 1] = True  # one complete and one partial within-recording case
        depth[:4] = 2
    return dict(pred=pred, target=target, carry=carry, novel=novel, depth=depth)


def baseline(batch, mode):
    return predict(batch, mode, False)


class Frozen(unittest.TestCase):
    def setUp(self):
        self.raw, self.enhanced = {}, {}
        score.score_group(records(), baseline, self.raw)
        score.score_group(records(), predict, self.enhanced)

    def test_primary_and_paired_differences(self):
        report = score.summary(self.raw, self.enhanced)
        self.assertEqual(report['pairs'], 4)
        for sensor, expected in [('image', (.5, .5, 0.)),
                                 ('sound', (0., 1., 1.)),
                                 ('joint', (.25, .75, .5))]:
            row = report['primary'][sensor]
            for key, value in zip(('reference_minus_carry', 'enhanced_minus_carry',
                                   'enhanced_minus_reference'), expected):
                self.assertEqual(row[key], dict(mean=value, lo95=value, hi95=value,
                                                cases=16 if sensor == 'joint' else 8, pairs=4))
        self.assertEqual(report['primary']['joint']['enhanced_minus_cut']['no_memory']['mean'], .5)
        self.assertEqual(report['cross']['caption']['enhanced']['pairs'], 3)
        self.assertEqual(report['cross']['caption']['enhanced']['mean'], 1)
        self.assertEqual(report['cross']['image']['enhanced']['cases'], 8)
        self.assertEqual(report['diagnostics']['enhanced']['image']['within_vary_target'], 8)
        self.assertEqual(report['diagnostics']['enhanced']['sound']['recursive'], 4)
        self.assertEqual(set(report['other_horizons']), {'1', '4', '16'})
        json.dumps(report, allow_nan=False)

    def test_novel_matched_mask_and_coverage(self):
        report = score.summary(self.raw, self.enhanced)
        novel = report['novel']['sound']
        self.assertEqual(novel['enhanced_minus_reference'],
                         dict(mean=1., cases=1, pairs=1, lo95=None, hi95=None))
        self.assertEqual(novel['reference']['mean'], 0.)
        self.assertEqual(novel['enhanced_minus_cut']['no_memory']['mean'], 1.)
        self.assertIsNone(report['novel']['image']['enhanced']['mean'])
        self.assertEqual(report['recursive']['joint']['reference']['cases'], 4)

    def test_ties_and_cluster_intervals(self):
        # Keep all four decisions in a pair perfectly correlated. Counting
        # sites separately would incorrectly shrink the standard error.
        for kind in ['image', 'sound']:
            self.raw['h8/within_' + kind] = [[1, 1]]*4
            self.enhanced['h8/within_' + kind] = [[0, 0], [0, 0], [2, 2], [2, 2]]
        row = score.summary(self.raw, self.enhanced)['primary']['joint']
        self.assertEqual(row['reference_ties'], 16)
        self.assertEqual(row['reference']['mean'], .5)
        delta = row['enhanced_minus_reference']
        self.assertAlmostEqual(delta['hi95'], 1.96 / np.sqrt(12))
        self.assertAlmostEqual(delta['lo95'], -1.96 / np.sqrt(12))

    def test_json_continuation(self):
        self.raw = json.loads(json.dumps(self.raw))
        self.enhanced = json.loads(json.dumps(self.enhanced))
        score.score_group(records(), baseline, self.raw)
        score.score_group(records(), predict, self.enhanced)
        self.assertEqual(score.summary(self.raw, self.enhanced)['pairs'], 8)

    def test_reject_short_nonfinite_and_altered_targets(self):
        inputs = records()
        inputs[0] = (inputs[0][0][:-1], *inputs[0][1:])
        with self.assertRaises(ValueError):
            score.score_group(inputs, predict, {})
        for field, value in [('pred', np.nan), ('target', 5)]:
            def invalid(batch, mode):
                result = predict(batch, mode)
                if mode == 'degraded':
                    result[field][0, 0, 0] = value
                return result
            untouched = {}
            with self.assertRaises(ValueError):
                score.score_group(records(), invalid, untouched)
            self.assertEqual(untouched, {})


if __name__ == '__main__':
    unittest.main()
