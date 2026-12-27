"""Paired interventions and held-out control checks for the integer cart."""

import json
import unittest
from unittest.mock import patch

from binary import transfer145 as cart


class TransferTests(unittest.TestCase):
    def test_disjoint_physical_starts_and_noise_seeds(self):
        train, test = cart._split()
        self.assertEqual(len(train), cart.TRAIN)
        self.assertEqual(len(test), cart.TEST)
        self.assertEqual(len(set(train+test)), cart.TRAIN+cart.TEST)
        self.assertEqual(len({cart.SPLIT_SEED, cart.TRAIN_SEED, cart.TEST_SEED,
                              cart.SHUFFLE_SEED}), 4)

    def test_same_visual_observations_and_exact_audio_marginal_after_shuffle(self):
        _, starts = cart._split()
        samples = cart._sense(starts, cart.TEST_SEED)
        views = list(cart._contexts(samples))
        self.assertTrue(all(row["both"][:3] == row["shuffled"][:3] for row in views))
        self.assertCountEqual([row["shuffled"][3:] for row in views],
                              [row["stereo"] for row in views])
        self.assertNotEqual([row["shuffled"] for row in views], [row["both"] for row in views])

    def test_motor_effect_and_target_choice_from_predicted_positions_only(self):
        # A rightward impact on the centered cart demands a leftward pulse.
        initial = (0, 0, cart.MOTOR)
        forecasts = cart._labels([initial], cart.MOTOR)[0]
        self.assertEqual(forecasts[1], (cart.TARGET,)*4)
        self.assertEqual(cart._choose(forecasts), 1)
        self.assertEqual(cart._choose((forecasts[1], forecasts[2], forecasts[0])), 0)
        for row in cart._labels([(16, 3, 7), (-16, -3, -7)], cart.MOTOR):
            self.assertTrue(all(48 <= byte <= 208 for y in row for byte in y))

    def test_freeze_before_either_test_and_verify_retention(self):
        events = []
        labels, predict = cart._labels, cart._predict

        def observed_labels(starts, motor):
            events.append(("labels", len(starts), motor))
            return labels(starts, motor)

        def observed_predict(models, samples):
            events.append(("predict", len(samples)))
            return predict(models, samples)

        with (patch.object(cart, "_labels", observed_labels),
              patch.object(cart, "_predict", observed_predict)):
            result = cart.run()
        self.assertEqual(events, [("labels", cart.TRAIN, cart.MOTOR), ("predict", cart.TEST),
                                  ("labels", cart.TEST, cart.MOTOR),
                                  ("labels", cart.TEST, cart.WEAKER), ("predict", cart.TEST)])
        self.assertTrue(result["reload_identical"])
        self.assertEqual(result["full_memory"]["rows"], cart.TRAIN*len(cart.ACTIONS))
        self.assertEqual(json.loads(json.dumps(result)), result)
        for setting in ("normal", "weaker"):
            report = result[setting]
            self.assertEqual(report["forecast_values"], cart.TEST*3*4)
            for row in report["modes"].values():
                self.assertEqual(row["wins"]-report["fixed_wins"],
                                 row["gained_vs_fixed"]-row["lost_vs_fixed"])
                self.assertLessEqual(row["wins"], report["reachable"])
            self.assertLess(report["modes"]["both"]["absolute_error"],
                            report["modes"]["no_history"]["absolute_error"])
            self.assertGreater(report["modes"]["both"]["wins"], max(report["all_fixed"]))


if __name__ == "__main__":
    unittest.main()
