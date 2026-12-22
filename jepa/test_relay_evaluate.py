"""End-to-end checks that the scorer can detect a correct delayed comparison."""
import unittest

import numpy as np

from .relay_evaluate import fit_probes, score
from .relay_probe import probe_inputs
from .world import panel, split_layouts


class QuadrantOracle:
    """A hand-coded ceiling reading pulses directly, with no learned parameters."""
    @staticmethod
    def encode(history):
        delta = (history - history[:, -1:]).sum(1)
        return np.sign(delta.reshape(-1, 2, 8, 2, 8).sum((2, 4)).reshape(-1, 4)), None

    @staticmethod
    def rollout(z, paths, architecture):
        # Index a different coordinate for each possible display.
        result = np.zeros((len(z), len(paths), 4))
        for n, (i, j, k) in enumerate(paths):
            result[:, n, k] = z[:, i]*z[:, j]
        return result, None

    @staticmethod
    def targets(images):
        return np.broadcast_to(np.stack([-np.eye(4), np.eye(4)]), (len(images), 2, 4, 4))


class EvaluationTests(unittest.TestCase):
    def test_oracle_and_controls(self):
        splits = split_layouts()
        model = QuadrantOracle()
        probes = fit_probes(model, panel(splits['train'][:3], 17))
        report = score(model, 'oracle', panel(splits['test'][:2], 18), probes)
        for k in ('held_out_pct', 'calibrated_pct', 'seen_pct', 'quarter_cue_pct'):
            self.assertEqual(report[k], 100.)
        for k in ('no_cues_pct', 'first_cue_removed_pct'):
            self.assertEqual(report[k], 50.)

    def test_transfer_panel(self):
        train, test = probe_inputs()
        self.assertEqual(train.shape, (192*16, 4, 256))
        self.assertEqual(test.shape, (128*16, 4, 256))


class FrozenTests(unittest.TestCase):
    def test_disjoint_panels(self):
        from .relay_transfer import transfer_layouts
        codes = np.random.default_rng(104729).permutation(16**4)[384:512]
        probes = (codes[:, None] // (16 ** np.arange(4))) % 16
        layouts = np.vstack([*split_layouts().values(), probes, transfer_layouts()])
        self.assertEqual(len(np.unique(layouts, axis=0)), 640)

    def test_frozen_update(self):
        from .relay import Relay, relay_batch
        from .relay_transfer import FrozenRelay, digest
        source = Relay(3)
        teacher = Relay(4).teacher
        before = digest(source.params), digest(teacher)
        model = FrozenRelay(2, source, teacher)
        self.assertEqual(sum(p.size for p in model.params.values()), 33280)
        h, y, paths = relay_batch(np.random.default_rng(21), split_layouts()['train'], 16)
        np.testing.assert_array_equal(model.encode(h)[0], source.encode(h)[0])
        np.testing.assert_array_equal(model.targets(y), Relay(4).targets(y))
        for arch in ('gated', 'recurrent'):
            init = digest(model.params)
            _, grads, _ = model.head_grad(model.encode(h)[0], model.targets(y), paths, arch)
            self.assertEqual(set(grads), set(model.params))
            model.update(grads, .0006, 1.)
            self.assertNotEqual(digest(model.params), init)
            self.assertEqual((digest(source.params), digest(teacher)), before)
