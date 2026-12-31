"""Synthetic CPU checks for the fixed-space 183 panel."""
import json
import unittest

import numpy as np

if __package__:
    from .metrics183 import Panel, WIDTHS
else:
    from metrics183 import Panel, WIDTHS


def pair(image, sound=None):
    values = (image, image if sound is None else sound)
    return tuple(np.broadcast_to(np.asarray(x)[:, None], (len(x), width))
                 for x, width in zip(values, WIDTHS))


def evaluate(*args):
    panel = Panel()
    panel.add(*args)
    result = panel.summary()
    json.dumps(result, allow_nan=False)
    return result


class PanelTests(unittest.TestCase):
    def test_order_and_cost(self):
        y = pair([1, -1, 2, -2])
        reverse = pair([-1, 1, -2, 2])
        mean = pair([0]*4)
        result = evaluate(y, reverse, mean, mean, y)
        for name in ('image', 'sound'):
            channel = result[name]
            self.assertEqual(channel['carry']['mse'], 10)
            self.assertEqual(channel['carry']['match'], 0)
            self.assertEqual(channel['mean']['ties'], 2)
            self.assertEqual(channel['mean']['match'], .5)
            self.assertEqual(channel['reference']['skill_vs_carry'], .75)
            self.assertEqual(channel['enhanced']['margin_vs_mean'], .5)
            self.assertEqual(channel['enhanced']['skill_vs_mean'], 1)
            self.assertEqual(channel['enhanced']['margin_vs_carry_ci95'], [1., 1.])
            self.assertEqual(channel['enhanced_vs_reference']['mse_difference'], -2.5)
        self.assertEqual(result['forecast_pass'], dict(reference=False, enhanced=True))
        self.assertTrue(result['math_advantage'])

    def test_shared_recording_draws_and_batching(self):
        # Per-record gains cancel across channels. Independent resampling
        # would instead show nonzero AV uncertainty.
        y = pair([1, 0]*10)
        rev = [0, 1]*5
        hit = [1, 0]*5
        reference = pair(hit+rev, rev+hit)
        enhanced = pair(rev+hit, hit+rev)
        args = (y, reference, reference, reference, enhanced)
        result = evaluate(*args)
        self.assertEqual(result['av']['enhanced_vs_reference']['match_gain_ci95'], [0., 0.])
        self.assertFalse(result['math_advantage'])
        self.assertEqual(result['sound']['reference']['margin_vs_carry_ci95'], [0., 0.])
        self.assertLess(result['image']['enhanced_vs_reference']['match_gain_ci95'][0], 0)
        panel = Panel()
        for window in (slice(0, 6), slice(6, None)):
            panel.add(*(tuple(a[window] for a in values) for values in args))
        self.assertEqual(panel.summary(), result)
        self.assertEqual(panel.summary(), result)

    def test_zero_and_sparse_denominators(self):
        y = pair([1, 0, 1, 0])
        sometimes = pair([1, 0, 0, 1])
        result = evaluate(y, y, y, y, sometimes)
        for name in ('skill_vs_carry', 'skill_vs_mean', 'skill_vs_carry_ci95'):
            self.assertIsNone(result['image']['enhanced'][name])
        self.assertFalse(result['forecast_pass']['enhanced'])
        result = evaluate(y, sometimes, y, y, y)
        self.assertEqual(result['sound']['enhanced']['skill_vs_carry'], 1.)
        self.assertIsNone(result['sound']['enhanced']['skill_vs_carry_ci95'])
        self.assertFalse(result['forecast_pass']['enhanced'])  # cannot beat mean

    def test_pooled_skill_and_per_modality_veto(self):
        y = pair([0, 1, 0, 1])
        carry = pair([1, 0, 2, 1])
        mean = pair([0]*4)
        ref = pair([1, 0]*2)
        enhanced = pair([0, 1]*2, [2, 3]*2)
        result = evaluate(y, carry, mean, ref, enhanced)
        self.assertEqual(result['sound']['enhanced']['skill_vs_carry'], 1 - 4/1.5)
        self.assertEqual(result['av']['enhanced_vs_reference']['match_gain'], 1)
        self.assertFalse(result['math_advantage'])  # worse sound MSE
        self.assertFalse(result['forecast_pass']['enhanced'])

    def test_match_threshold(self):
        y = pair([1, 0]*100)
        mean = pair([0]*200)
        for wrong in (2, 3):
            carry = pair([0, 1]*wrong + [1, 0]*(100-wrong))
            result = evaluate(y, carry, mean, y, y)
            self.assertEqual(result['forecast_pass']['reference'], wrong == 3)

    def test_invalid_batch_is_atomic(self):
        panel = Panel()
        y = pair([1, 0])
        for bad in (pair([0, np.nan]), pair([np.inf, 1]), pair([1, 0]*2),
                    y[::-1], y[:1], (y[0], y[1][:, :-1])):
            with self.assertRaises(ValueError):
                panel.add(y, y, y, y, bad)
        for x in ([], [1]):
            with self.assertRaises(ValueError):
                panel.add(*([pair(x)]*5))
        with self.assertRaises(ValueError):
            panel.summary()
        panel.add(*([y]*5))
        self.assertEqual(panel.summary()['records'], 1)


if __name__ == '__main__':
    unittest.main()
