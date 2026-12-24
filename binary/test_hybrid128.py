"""128. Smoke roots only. Synthetic model scores exercise the whole CPU evaluator."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import algebra128 as algebra
import hybrid128 as hybrid
import world126 as world


def _predict(name, context):
    """Different score fields for each model, sensitive to the chosen answer."""
    y, x = np.indices((world.N, world.N))
    slope = dict(large=3, small=5, transformer=7)[name]
    reply = context[..., 9]+context[..., 11]
    p = ((slope*x+y+4*reply) % 11)/10.
    return np.stack([p, np.roll(p, 1, axis=1)], axis=-1)


def _solve(data):
    return [algebra.solve(row) for row in data]


class Hybrid(TestCase):
    def test_same_generator_separate_streams(self):
        self.assertFalse(set(hybrid.SEEDS.values()) & set(world.SPLITS.values()))
        self.assertEqual(len(set(hybrid.SEEDS.values())), len(hybrid.SEEDS))
        self.assertEqual(hybrid.signature(),
                         'ed78d6e84da801be5a3ed88503c8ce2ad75ba5e7eb4ad7b4dfe680d43773b172')
        for smoke, alias in [('smoke', 'familiar'), ('smoke_region', 'regional')]:
            e = hybrid.episode(smoke, 2, 8)
            with patch.dict(world.SPLITS, {alias: hybrid.SEEDS[smoke]}):
                ref = world.episode(alias, 2, 8)
            for field in ('context', 'panels', 'labels', 'commands', 'start'):
                np.testing.assert_array_equal(getattr(e, field), getattr(ref, field))

    def test_menu_reveal_and_invalid_questions(self):
        e = hybrid.episode('smoke', 3, 8)
        k = np.arange(8)
        command, x = k//4, e.panels[k, k]
        expected = world.reveal(e, k)
        with patch.object(world, 'step', wraps=world.step) as step:
            actual = hybrid.reveal(e, command, x)
            self.assertEqual(sum(len(call.args[0]) for call in step.call_args_list), len(x))
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(e.context[..., 8:].any())
        for b, board in ((command[:-1], x), (command+1, x), (command, x[:-1]),
                         (command, x*0), (command, x*2), (command, x.astype(float))):
            with self.assertRaises(ValueError):
                hybrid.reveal(e, b, board)

    def test_canonical_uses_only_origins_and_proven_base_bits(self):
        e = hybrid.episode('smoke_region', 3, 8)
        data = world.reveal(e, np.arange(8))
        known = hybrid.fixed(_solve(data))
        # Conceal even some certified links. The synthesized board must
        # omit their senders and recompute collisions from scratch.
        known[:, ::3, :, 0] = -1
        other = known.copy()
        other[..., 1] = 1
        changed = data.copy()
        changed[..., 1::2] ^= 1
        with patch.object(world, 'step', side_effect=AssertionError('Hidden query')):
            encoded = hybrid.canonical(data, known)
            np.testing.assert_array_equal(hybrid.canonical(changed, other), encoded)
        links = np.repeat(e.labels[..., :1], 2, axis=-1)
        for j, b in algebra.PANELS:
            x = data[..., j]*(known[..., 0] >= 0)
            np.testing.assert_array_equal(encoded[..., j], x)
            np.testing.assert_array_equal(encoded[..., j+1], world.step(x, links, b))

    def test_neighbors_and_neutral_second_channel(self):
        known = np.full((1, world.N, world.N, 2), -1, 'i1')
        np.testing.assert_array_equal(hybrid.neighbors(known), .5)
        known[0, -1, 0, 0] = 1
        known[0, 1, -1, 0] = 0
        known[..., 1] = 1
        result = hybrid.neighbors(known)
        self.assertAlmostEqual(result[0, 0, 0, 0], 3/5)
        np.testing.assert_array_equal(result[..., 1], .5)

    def test_questions_preserve_unknown_count_and_resolve_placements(self):
        e = hybrid.episode('smoke_region', 4, 8)
        prior = _solve(e.context)
        known = hybrid.fixed(prior)
        with patch.object(world, 'step', side_effect=AssertionError('Premature reply')):
            plans = hybrid.questions(e.context, e.panels, prior, _predict)
        for model in hybrid.MODELS:
            k = world.choose(e.context, e.panels, _predict(model, e.context))['active']
            b, board = plans[model]
            np.testing.assert_array_equal(b, k//4)
            np.testing.assert_array_equal(board, e.panels[np.arange(len(k)), k])
        p = _predict('large', hybrid.canonical(e.context, known)).mean(-1)
        variance = np.rint(65535*4*p*(1-p))
        gains = {}
        for name in ('weighted', 'count'):
            b, board = plans[name]
            np.testing.assert_array_equal(board.sum((1, 2)), world.GRAINS)
            chosen = board & (np.where(b[:, None, None], known[..., 1], known[..., 0]) < 0)
            gains[name] = chosen.sum((1, 2)), (chosen*variance).sum((1, 2))
            after = hybrid.fixed(_solve(hybrid.reveal(e, b, board)))
            chosen_link = np.where(b[:, None, None], after[..., 1], after[..., 0])
            self.assertTrue((chosen_link[board == 1] >= 0).all())
        np.testing.assert_array_equal(gains['count'][0], gains['weighted'][0])
        bonus = gains['weighted'][1]-gains['count'][1]
        self.assertTrue((bonus >= 0).all() and (bonus > 0).any())

    def test_model_identity_and_same_question_controls(self):
        e = hybrid.episode('smoke_region', 5, 4)
        plans = hybrid.questions(e.context, e.panels, _solve(e.context), _predict)
        for q, plan in plans.items():
            data = hybrid.reveal(e, *plan)
            solved = _solve(data)
            known = hybrid.fixed(solved)
            encoded = hybrid.canonical(data, known)
            maps = hybrid.complete(q, data, solved, _predict)
            self.assertEqual(set(maps), {k for k, v in hybrid.INPUTS.items() if v == q})
            for name, result in maps.items():
                if name in (*hybrid.MODELS, 'same_raw'):
                    model = 'large' if name == 'same_raw' else name
                    expected = _predict(model, data) >= .5
                else:
                    if name in ('geometry', 'same_neighbors'):
                        scores = hybrid.neighbors(known)
                    elif name in ('same_projected', 'menu_projected'):
                        scores = _predict('large', data)
                    else:
                        model = dict(same_small='small', same_transformer='transformer').get(name, 'large')
                        scores = hybrid.base_scores(_predict(model, encoded).mean(-1))
                    expected = np.stack([s.decode(p) for s, p in zip(solved, scores, strict=True)])
                    self.assertTrue(hybrid.replay(data, result).all())
                np.testing.assert_array_equal(result, expected)

    def test_freeze_order_and_policy_isolation(self):
        e = hybrid.episode('smoke', 6, 4)
        events = []
        def log(fn):
            def invoke(*args):
                events.append(fn.__name__)
                return fn(*args)
            return invoke
        with (patch.object(hybrid, 'questions', log(hybrid.questions)),
              patch.object(hybrid, 'reveal', log(hybrid.reveal)),
              patch.object(hybrid, 'complete', log(hybrid.complete)),
              patch.object(world, 'score', log(world.score))):
            metrics, proof = hybrid.evaluate(e, _predict)
        self.assertEqual(events, ['questions']+['reveal', 'complete']*len(hybrid.QUESTIONS)
                         +['score']*len(hybrid.INPUTS))
        self.assertEqual(len(metrics), 13)
        self.assertEqual(set(proof), {'prior', *hybrid.QUESTIONS})
        # Reorder the policies and substitute a different valid response
        # for the large menu arm alone. Every other output must be identical.
        original = hybrid.reveal
        def other(episode, b, x):
            if order.pop(0) == 'large':
                return original(episode, 1-b, np.roll(x, 1, axis=1))
            return original(episode, b, x)
        order = list(reversed(hybrid.QUESTIONS))
        with (patch.object(hybrid, 'QUESTIONS', tuple(order)),
              patch.object(hybrid, 'reveal', other)):
            modified, _ = hybrid.evaluate(e, _predict)
        for name, row in metrics.items():
            self.assertNotIn('brier', row)
            if hybrid.INPUTS[name] != 'large':
                for key, vals in row.items():
                    np.testing.assert_array_equal(vals, modified[name][key])
        self.assertTrue((metrics['large']['links'] != modified['large']['links']).any())

    def test_reject_invalid_outputs_lost_evidence_and_unreadable_grain(self):
        e = hybrid.episode('smoke', 7, 1)
        z = np.zeros_like(e.labels, dtype=float)
        for bad in (z-1, z+2, z+np.nan, z+np.inf, z[..., 0]):
            with self.assertRaises(ValueError):
                hybrid.probability(lambda *args: bad, 'large', e.context)
        solved = _solve(e.context)
        truth = solved[0].fixed
        for wrong in (np.where(truth >= 0, 1-truth, -1), np.full_like(truth, -1)):
            with self.assertRaisesRegex(ValueError, 'certificate'):
                hybrid.audit(e, solved, [replace(solved[0], fixed=wrong)])
        with self.assertRaisesRegex(ValueError, 'not identified'):
            hybrid.audit(e, solved, solved, (np.array([0]), e.panels[:, 0]))
        with patch.object(hybrid, 'replay', return_value=np.zeros(1, bool)):
            with self.assertRaisesRegex(ValueError, 'contradicts'):
                hybrid.evaluate(e, _predict)
