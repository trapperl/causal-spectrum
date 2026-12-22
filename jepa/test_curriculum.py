"""Check the selector task, matched schedules and prediction derivatives."""
from itertools import permutations
import unittest

import numpy as np

from .curriculum import TEST_PATHS, TRAIN_PATHS, Selector, batch, orders, outcomes
from .world import STATES


class CurriculumTests(unittest.TestCase):
    def test_split_and_branch_order(self):
        train, test = (set(map(tuple, p)) for p in (TRAIN_PATHS, TEST_PATHS))
        triples = set(permutations(range(4), 3))
        self.assertEqual((len(train), len(test)), (72, 24))
        self.assertEqual(train | test, {(*t, d) for t in triples for d in range(4)})
        self.assertEqual({p[:3] for p in test}, triples)
        np.testing.assert_array_equal(np.bincount(TEST_PATHS[:, 3]), [6]*4)
        for s, a, b, d in test:
            self.assertIn((s, b, a, d), test)
        selector, left, right, _ = TEST_PATHS.T
        y = outcomes(STATES, TEST_PATHS)
        reverse = outcomes(STATES, TEST_PATHS[:, [0, 2, 1, 3]])
        agree = STATES[:, left] == STATES[:, right]
        np.testing.assert_array_equal(y, np.where(STATES[:, selector] > 0,
                                                 STATES[:, left], STATES[:, right]))
        np.testing.assert_array_equal(reverse, np.where(agree, y, -y))
        # Always copying the left lamp gives 75% overall, only 50% on conflicts.
        correct = y == STATES[:, left]
        self.assertEqual(correct.mean(), .75)
        self.assertEqual(correct[~agree].mean(), .5)

    def test_matched_orders(self):
        schedules = orders(11)
        self.assertEqual(set(schedules), {'easy_first', 'hard_first', 'shuffled', 'direct'})
        for name, indices in schedules.items():
            np.testing.assert_array_equal(np.sort(indices), np.arange(320))
            np.testing.assert_array_equal(indices[160:], np.arange(160, 320))
            np.testing.assert_array_equal(indices, orders(11)[name])
        np.testing.assert_array_equal(np.sort(schedules['easy_first'][:80]), np.arange(80))
        np.testing.assert_array_equal(np.sort(schedules['hard_first'][:80]), np.arange(80, 160))
        self.assertTrue(0 < np.sum(np.asarray(schedules['shuffled'][:80]) < 80) < 80)

    def test_visible_inputs_and_outputs(self):
        for index, balanced, n_agree in [(0, False, 64), (79, False, 64), (80, False, 0),
                                         (159, False, 0), (160, False, 32), (319, False, 32),
                                         (0, True, 32), (80, True, 32)]:
            h, y, paths = batch(11, index, balanced=balanced)
            self.assertEqual(h.shape, (64, 4, 256))
            self.assertEqual(y.shape, (64, 4, 256))
            self.assertEqual(paths.shape, (4, 4))
            self.assertTrue(set(map(tuple, paths)) <= set(map(tuple, TRAIN_PATHS)))
            self.assertEqual(len({tuple(sorted(p[1:3])) for p in paths}), 1)
            # Recover each lamp directly from changes in its quadrant.
            rest = h[:, -1:]
            pulses = (h - rest).sum(1).reshape(64, 2, 8, 2, 8)
            signs = np.sign(pulses.sum((2, 4)).reshape(64, 4))
            s, a, b, d = paths.T
            np.testing.assert_array_equal((signs[:, a] == signs[:, b]).sum(0), [n_agree]*4)
            expected = np.where(signs[:, s] > 0, signs[:, a], signs[:, b])
            visible = (y - rest).reshape(64, 4, 2, 8, 2, 8).sum((3, 5)).reshape(64, 4, 4)
            np.testing.assert_array_equal(visible, 4 * expected[..., None] * np.eye(4)[d])
        for left, right in zip(batch(11, 160), batch(11, 160, balanced=True)):
            np.testing.assert_array_equal(left, right)

    def test_directional_derivatives(self):
        rng = np.random.default_rng(19)
        model = Selector(3)
        model.params = {k: p.astype(np.float64) for k, p in model.params.items()}
        z = rng.normal(size=(7, 64)) / 8
        target = rng.normal(size=(7, 24, 64)) / 8
        loss, grads, dz = model.head_grad(z, target, TEST_PATHS)

        def objective():
            error = model.predict_paths(z, TEST_PATHS) - target
            return (error**2).sum(-1).mean()

        np.testing.assert_allclose(loss, objective(), atol=1e-8)
        self.assertEqual(set(grads), {'u', 'd', 'q', 'e'})
        for name, grad in {**grads, 'z': dz}.items():
            with self.subTest(name=name):
                param = z if name == 'z' else model.params[name]
                base, eps = param.copy(), 1e-5
                direction = rng.normal(size=param.shape)
                direction /= np.linalg.norm(direction)
                param[:] = base + eps * direction
                high = objective()
                param[:] = base - eps * direction
                low = objective()
                param[:] = base
                np.testing.assert_allclose((high-low)/(2*eps), (grad*direction).sum(),
                                           atol=1e-8, rtol=1e-5)

    def test_new_layouts_and_display_roles(self):
        from .curriculum import test_layouts
        codes = np.random.default_rng(104729).permutation(16**4)[:640]
        earlier = (codes[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack([earlier, test_layouts()]), axis=0)), 768)
        for display in range(4):
            t = TEST_PATHS[TEST_PATHS[:, 3] == display, :3]
            self.assertEqual((t[:, 0] == display).sum(), 2)
            self.assertEqual((t[:, 1:] == display).sum(), 2)
            self.assertEqual((t != display).all(axis=1).sum(), 2)

    def test_score_and_selector_ablation(self):
        from .curriculum_evaluate import evaluate, inputs, metrics
        from .world import panel, split_layouts

        class Oracle:
            @staticmethod
            def encode(hist):
                delta = (hist - hist[:, -1:]).sum(1)
                return np.sign(delta.reshape(-1, 2, 8, 2, 8).sum((2, 4)).reshape(-1, 4)), None

            @staticmethod
            def predict_paths(z, paths):
                answers = outcomes(z, paths)
                return answers[..., None] * np.eye(4)[paths[:, 3]]

        hist, _ = panel(split_layouts()['train'][:3], 26)
        oracle = Oracle()
        gap = np.tile(np.eye(4), (3, 1, 1))
        result = evaluate(oracle, inputs(oracle, hist), gap, True)
        for k, v in result.items():
            self.assertEqual(v, 50. if k in ('masked_disagree', 'blind') else 100., k)
        # Always choose the left candidate. This shortcut can never get both
        # responses right when just the selector changes on disagreements.
        signed = STATES[:, TEST_PATHS[:, 1]] * outcomes(STATES, TEST_PATHS)
        report = metrics(signed[None], TEST_PATHS)
        self.assertEqual(report, dict(agree=100., disagree=50., overall=75., both_correct=0.))

    def test_diagnostic_panel_and_scores(self):
        from .curriculum_diagnostic import new_layouts, measure
        codes = np.random.default_rng(104729).permutation(16**4)[:768]
        earlier = (codes[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack([earlier, new_layouts()]), axis=0)), 896)
        sign = outcomes(STATES, TEST_PATHS)
        predictions = sign[..., None] * np.eye(4)[TEST_PATHS[:, 3]]
        targets = np.stack([-np.eye(4), np.eye(4)])[None]
        readout = np.eye(4), np.zeros(4)
        for flip in (1, -1):
            result = measure(predictions*flip, targets, readout)
            self.assertEqual(result['choice'], 50 + flip*50)
            self.assertEqual(result['calibrated'], 50 + flip*50)
            self.assertEqual(result['correct_cosine'], flip)
            self.assertEqual(result['other_cosine'], -flip)
            self.assertEqual(result['margin'], 2*flip)
