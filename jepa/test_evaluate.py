"""Evaluator checks using deterministic synthetic predictions and real inputs."""
import unittest

import numpy as np

from .evaluate import calibrate, dimmed_scores, percent, score
from .model import JEPA
from .world import panel, split_layouts


class EvaluationTests(unittest.TestCase):
    def test_ties_and_scaling(self):
        self.assertEqual(percent(np.array([-1., 0., 0., 1.])), 50.)
        self.assertEqual(percent(np.ones(5)), 100.)
        self.assertEqual(percent(-np.ones(5)), 0.)

    def test_visible_readout_and_negative_control(self):
        # A hand-written observer can recover each response from the
        # quadrant's brightness change. This catches candidate or sign swaps.
        class Observer:
            @staticmethod
            def encode(history):
                changes = (history - history[:, -1:]).sum(1).reshape(-1, 2, 8, 2, 8)
                signs = changes.sum((2, 4)).reshape(-1, 4)
                return np.sign(signs), None

            @staticmethod
            def predict(z):
                return z[..., None] * np.eye(4), None

            @staticmethod
            def targets(candidates):
                s = np.array([-1., 1.])[None, :, None, None] * np.eye(4)
                return np.repeat(s, len(candidates), axis=0)

        d = split_layouts()
        data = panel(d['test'][:3], seed=65)
        for model in [Observer(), JEPA(7)]:
            probes = calibrate(model, panel(d['train'][:4], seed=66))
            full = score(model, data, probes)
            self.assertEqual(full['no_cue_pct'], 50.)
            if isinstance(model, Observer):
                self.assertEqual(full['retrieval_pct'], 100.)
                self.assertEqual(full['calibrated_prediction_pct'], 100.)
                self.assertEqual(full['history_probe_pct'], 100.)
                for row in dimmed_scores(model, data, probes).values():
                    self.assertEqual(row['retrieval_pct'], 100.)
