"""Synthetic held-out forecaster checks. No simulator or game assets."""

import json
import unittest

from .forecast145 import conditional, score


def pair(light, sound, keep, change):
    x = ((light,)*35+(sound,)*5)*3
    def target(y):
        if y is None:
            return (0,)*40+(0, 255, 255)
        return (y,)*40+(255, 0, 0)
    return [(x, 0, target(keep)), (x, 1, target(change))]


class ForecastTests(unittest.TestCase):
    def test_live_conditioning_preserves_binary_forecasts_and_effects(self):
        self.assertEqual(conditional((90,)*40+(0, 0, 0)), (0,)*40)
        self.assertEqual(conditional((130,)*40+(128, 0, 0)), (255,)*40)
        # Half of the keep outcomes are terminal. The raw sensor mean of 50
        # must predict 100 when a sample is present. The raw flags stay 128.
        train = pair(9, 10, 100, 130)+pair(9, 10, None, 130)
        test = pair(9, 10, 100, 130)
        row = score({8: train}, {8: test})["modes"]["both"]
        self.assertEqual(row["visual_abs"]+row["sound_abs"]+row["effect_abs"], 0)
        self.assertEqual(row["live_sq"], (255-128)**2)
        self.assertEqual(row["exit538_sq"], 128**2)

    def test_sound_controls_forecast_and_shuffle_changes_the_pair(self):
        # All cameras match. Stereo distinguishes different action effects.
        rows = pair(1, 10, 0, 10)+pair(1, 20, 10, 0)
        result = score({16: rows}, {16: rows})
        modes = result["modes"]
        both = modes["both"]
        self.assertEqual((both["rows"], both["pairs"]), (4, 2))
        self.assertEqual((both["visual_n"], both["sound_n"], both["effect_n"]), (140, 20, 80))
        self.assertEqual(both["visual_abs"]+both["sound_abs"]+both["effect_abs"], 0)
        self.assertEqual(both["zero_effect_abs"], 800)
        self.assertEqual(modes["visual"]["visual_abs"], 700)
        self.assertEqual(modes["marginal"]["sound_abs"], 100)
        self.assertEqual(modes["shuffled"]["visual_abs"], 1400)
        self.assertEqual(modes["shuffled"]["effect_abs"], 1600)
        self.assertEqual(result["memory"]["rows"], 4)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_no_test_fit_live_masks_and_deadlines(self):
        lessons = pair(3, 9, 20, 50)
        test = pair(3, 9, None, 51)
        x, a, y = test[1]
        test[1] = x, a, y[:-1]+(255,)
        result = score({0: lessons}, {0: test})
        both = result["modes"]["both"]
        self.assertEqual((both["visual_n"], both["sound_n"], both["effect_n"]), (35, 5, 0))
        self.assertEqual((both["visual_abs"], both["sound_abs"]), (35, 5))
        self.assertEqual((both["live_sq"], both["exit538_sq"]), (255**2, 255**2))
        self.assertEqual(both["exit634_sq"], both["exit_n"])
        self.assertEqual(result["shuffle_skipped_pairs"], 1)
        self.assertEqual(result["modes"]["shuffled"]["rows"], 0)

    def test_offsets_are_separate_and_missing_offsets_skipped(self):
        a, b = pair(4, 3, 10, 100), pair(4, 3, 0, 50)
        result = score({0: a, 16: b, 32: []}, {0: a, 16: b, 32: b, 48: a})
        self.assertEqual((result["slots"], result["skipped_slots"]), (2, 2))
        self.assertEqual(result["modes"]["both"]["visual_abs"], 0)
        self.assertEqual(result["modes"]["marginal"]["sound_abs"], 0)
        self.assertEqual(score({}, {})["modes"]["both"]["exit_n"], 0)

    def test_must_match_before_fork_and_label_order(self):
        p, q = pair(4, 1, 2, 3), pair(4, 2, 2, 3)
        for broken in (p[:1], p[::-1], [p[0], q[1]], [(p[0][0], 0, (0,)), p[1]]):
            with self.assertRaises(ValueError):
                score({1: p}, {1: broken})


if __name__ == "__main__":
    unittest.main()
