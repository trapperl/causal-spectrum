"""129. Exercise the actual Torch policies and teaching boundary on practice data."""
from dataclasses import replace
from unittest import TestCase, skipIf
from unittest.mock import patch

import numpy as np

import experiment129 as ex


torch = ex.torch


def neutral(x):
    return torch.zeros_like(x[..., :2])


@skipIf(torch is None, 'Requires PyTorch')
class Experiment(TestCase):
    def setUp(self):
        self.enterContext(torch.no_grad())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(129041)

    def test_calibration_fifth_board_only_in_decoder_training(self):
        e = ex.world.episode('smoke', 11, 6)
        original = e.boards.copy()
        prior, truth = ex.calibrate(e, 'cpu')
        training, _ = ex.calibrate(e, 'cpu', train_decoder=True)
        mask = ex.physics.observed_np(original, e.bits)
        np.testing.assert_array_equal(prior.known.numpy(), mask[:, :4].any(1))
        mask[::2, 4] = False
        np.testing.assert_array_equal(training.known.numpy(), mask.any(1))
        self.assertTrue(torch.equal(training.positive, training.known & truth))
        np.testing.assert_array_equal(e.boards, original)

    def test_hidden_links_and_futures_do_not_change_questions(self):
        e = ex.world.episode('stress', 19, 4)
        prior, _ = ex.calibrate(e, 'cpu')
        altered = replace(e, labels=e.labels ^ ~prior.known.numpy(),
                          start=~e.start, commands=1-e.commands)
        other, _ = ex.calibrate(altered, 'cpu')
        with patch.object(ex.physics, 'step', side_effect=AssertionError('Early reply')):
            f, x, b, controls = ex.propose(neutral, prior, 'stress', 19)
            g, y, c, alt = ex.propose(neutral, other, 'stress', 19)
        self.assertTrue(torch.equal(f, g) and torch.equal(x, y) and torch.equal(b, c))
        for k in controls:
            self.assertTrue(torch.equal(controls[k], alt[k]))
        readings = ex.physics.observed(x, b)
        self.assertTrue(torch.equal(f[..., 6:], readings.float()))
        self.assertFalse((readings & prior.known[:, None]).any().item())
        self.assertTrue((readings.sum((-3, -2, -1)) == 144).all().item())
        repeated = x.clone()
        repeated[:, 0] = torch.from_numpy(e.boards[:, 0])
        with patch.object(ex.menu, 'make', return_value=(repeated, b, controls)):
            with self.assertRaisesRegex(ValueError, 'known link'):
                ex.propose(neutral, prior, 'stress', 19)

    def test_completion_is_independent_for_each_question(self):
        e = ex.world.episode('smoke', 14, 2)
        prior, truth = ex.calibrate(e, 'cpu')
        _, x, b, _ = ex.propose(neutral, prior, 'smoke', 14)
        x, b = x[:, (0, 16)], b[:, (0, 16)]
        replies = ex.physics.step(x, truth[:, None], b)
        maps, known = ex.complete(neutral, prior, x, replies, b)
        expected = prior.known[:, None] | ex.physics.observed(x, b)
        self.assertTrue(torch.equal(known, expected))
        self.assertTrue(torch.equal(maps & known, truth[:, None] & known))
        # Replace the second response alone by another legal world's reply.
        replies[:, 1] = ex.physics.step(x[:, 1], ~truth, b[:, 1])
        changed, _ = ex.complete(neutral, prior, x, replies, b)
        self.assertTrue(torch.equal(changed[:, 0], maps[:, 0]))
        self.assertFalse(torch.equal(changed[:, 1], maps[:, 1]))

    def test_normalized_utility_and_nonfinite_guards(self):
        errors = torch.tensor([[[0, 0, 0, 8], [1, 1, 1, 1], [7, 7, 7, 7]],
                               [[3, 3, 3, 3], [3, 3, 3, 3], [3, 3, 3, 3]]])
        value = -errors.numpy().mean(axis=2)
        expected = (value-value.mean(1, keepdims=True))/np.maximum(1., value.std(1, keepdims=True))
        np.testing.assert_allclose(ex.targets(errors).numpy(), expected, atol=1e-6)
        with self.assertRaises(FloatingPointError):
            ex._predict(lambda z: neutral(z)+float('nan'), torch.ones(1, 24, 24, 4))
        with self.assertRaises(FloatingPointError):
            ex.select(lambda z: z+float('inf'), torch.ones(2, 32), {})

    def test_teacher_labels_all_candidates_on_four_shared_futures(self):
        with patch.object(ex.world, 'episode', side_effect=AssertionError('Forbidden draw')):
            with self.assertRaises(ValueError):
                ex.teach(neutral, 'validation', 0, 1, 'cpu')
        with (patch.object(ex, 'answer', wraps=ex.answer) as answer,
              patch.object(ex, 'targets', wraps=ex.targets) as targets):
            features, utility = ex.teach(neutral, 'smoke', 23, 2, 'cpu')
        answer.assert_called_once()
        self.assertEqual(tuple(answer.call_args.args[3].shape), (2, 32, 24, 24))
        self.assertEqual(tuple(features.shape), (2, 32, 24, 24, 8))
        self.assertEqual(tuple(utility.shape), (2, 32))
        self.assertEqual(tuple(targets.call_args.args[0].shape), (2, 32, 4))
        self.assertTrue(torch.isfinite(utility).all().item())
        torch.testing.assert_close(utility.mean(1), torch.zeros(2), atol=1e-5, rtol=0.)

    def test_evaluation_uses_one_selected_panel_per_policy(self):
        decoder = ex.net.build('decoder', tiny=True).eval()
        ranker = ex.net.build('ranker', tiny=True).eval()
        events = []
        def record(fn):
            def call(*args):
                result = fn(*args)
                events.append((fn.__name__, args, result))
                return result
            return call
        for name in ('propose', 'select', 'answer', 'rollouts'):
            self.enterContext(patch.object(ex, name, record(getattr(ex, name))))
        with patch.object(ex.world, 'futures', side_effect=AssertionError('Training futures')):
            metrics = ex.evaluate(decoder, ranker, 'smoke', 51, 2, 'cpu')
        self.assertEqual([r[0] for r in events], ['propose', 'select', 'answer', 'rollouts'])
        _, boards, bits, _ = events[0][2]
        chosen = events[1][2]
        self.assertEqual(tuple(chosen.shape), (2, len(ex.POLICIES)))
        for name, slot in (('horizontal', 1), ('vertical', 17)):
            self.assertTrue((chosen[:, ex.POLICIES.index(name)] == slot).all().item())
        row = torch.arange(2)[:, None]
        self.assertTrue(torch.equal(events[2][1][3], boards[row, chosen]))
        self.assertTrue(torch.equal(events[2][1][4], bits[row, chosen]))
        self.assertEqual(set(metrics), set(ex.POLICIES))
        for i, arm in enumerate(ex.POLICIES):
            score = metrics[arm]
            np.testing.assert_array_equal(score['new_links'], 144)
            np.testing.assert_array_equal(score['errors'], events[3][2]['errors'][:, i, 0].numpy())
            np.testing.assert_array_equal(score['path'], score['errors'] == 0)

    def test_multifuture_cpu_parity(self):
        self.assertEqual(ex.parity('cpu')['mismatches'], 0)
