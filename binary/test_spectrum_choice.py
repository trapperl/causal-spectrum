"""Public decisions on short tasks, including erroneous but plausible transfers."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import spectrum
import spectrum_choice_worlds as worlds
import spectrum_demo as demo


SEED = 32640100


def single(y=3, x=0):
    start = np.zeros((24, 24), bool)
    start[y, x] = True
    return start


def leave_one_unknown(world, actual):
    """Complete the vertical measurements except at row 3, column 0."""
    for phase in (1, 2, 3):
        board = np.indices((24, 24))[0] % 4 == phase
        if phase == 3:
            board[3, 0], board[2, 0] = False, True
        world.observe(1, board, worlds.reply(actual, 1, board))


class Choice(TestCase):
    def test_exact_forecast_only_certified_for_covered_path(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'valid')
        w = book.world('target')
        before = book.dumps()
        start = single()
        sensor = Mock(side_effect=AssertionError('Unexpected reset'))
        for cmd in (0, 1):
            goal = worlds.reply(actual, cmd, start)
            outcome = w.pursue(start, goal, 1, sensor, risk=0)
            self.assertEqual(outcome.decision.action, 'act')
            self.assertTrue(outcome.plan.exact)
            self.assertEqual(outcome.decision.exposed, cmd)
            self.assertEqual(outcome.unresolved, cmd)
            self.assertEqual(outcome.certified, cmd == 0)
            self.assertEqual(outcome.observed, 0)
            np.testing.assert_array_equal(outcome.forecast[-1], goal)
        sensor.assert_not_called()
        self.assertEqual(book.dumps(), before)

    def test_question_without_callback_then_one_real_reply(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'valid')
        w = book.world('target')
        before = book.dumps()
        start = single()
        goal = worlds.reply(actual, 1, start)
        pending = w.pursue(start, goal, 1, risk=1000, price=0)
        self.assertEqual(pending.decision.action, 'ask')
        self.assertEqual(pending.observed, 0)
        self.assertIsNone(pending.plan)
        self.assertIsNone(pending.forecast)
        self.assertFalse(pending.certified)
        b, board = pending.decision.query
        self.assertEqual(b, 1)
        self.assertTrue(board[3, 0])
        self.assertEqual(pending.decision.impact_sum, 2)
        self.assertEqual(book.dumps(), before)

        def sensor(probe, command):
            self.assertEqual(command, b)
            np.testing.assert_array_equal(probe, board)
            answer = worlds.reply(actual, command, probe)
            probe[:] = False  # The callback must receive its own copy.
            return answer

        read = Mock(side_effect=sensor)
        outcome = w.pursue(start, goal, 1, read, risk=1000, price=0)
        read.assert_called_once()
        self.assertTrue(outcome.certified and outcome.plan.exact)
        self.assertEqual((outcome.observed, outcome.unresolved), (1, 0))
        self.assertFalse(outcome.revised)
        self.assertTrue(w.observations()[0][3, 0, 1])
        self.assertGreater(w.status()['conditional'], 0)

    def test_risk_price_and_search_credit_at_exact_integer_boundary(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'valid')
        w = book.world('target')
        leave_one_unknown(w, actual)
        start = single()
        goal = worlds.reply(actual, 1, start)
        # A deliberately imperfect request. Reachability is not promised.
        goal[12, 12] = True
        before = book.dumps()
        for risk, price, credit, action in [(500, 1, 0, 'think'), (501, 1, 0, 'ask'),
                                            (501, 2, 0, 'think'), (501, 1, 1, 'think')]:
            d = w.decide(start, goal, 1, risk=risk, price=price, credit=credit)
            self.assertEqual((d.first.distance, d.unmeasured, d.exposed), (1, 1, 1))
            self.assertEqual((d.risk_numerator, d.risk_denominator), (risk*2, 1000))
            self.assertEqual(d.price, price+credit)
            self.assertFalse(d.incompatible)
            self.assertEqual(d.action, action)
            self.assertEqual(d.query is None, action != 'ask')
        self.assertEqual(book.dumps(), before)

    def test_promised_reachability_can_disprove_the_map(self):
        # The supplied rule traps pieces inside rows 2–3 and columns 0–1.
        # In reality the last unmeasured direction can leave that region.
        assumed = np.zeros((24, 24, 2), bool)
        assumed[2:4, 0, 0] = True
        assumed[2, :2, 1] = True
        actual = assumed.copy()
        actual[3, 0, 1] = True
        source, w = spectrum.World(), spectrum.World()
        demo._learn(source, assumed)
        w.offer(source.export_rule())
        demo._learn(w, actual, transfer=True)
        leave_one_unknown(w, actual)
        start = single()
        goal = worlds.reply(actual, 1, start)
        self.assertEqual(w.decide(start, goal, 1, risk=0).action, 'think')
        read = Mock(side_effect=lambda x, b: worlds.reply(actual, b, x))
        out = w.pursue(start, goal, 1, read, risk=0, reachable=True)
        self.assertTrue(out.decision.incompatible)
        self.assertEqual(out.decision.action, 'ask')
        self.assertTrue(out.plan.exact and out.certified)
        self.assertFalse(out.revised)
        read.assert_called_once()
        np.testing.assert_array_equal(w.resolve().links, actual)

    def test_single_exception_requires_opt_in_and_never_repairs_the_stored_rule(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'exception')
        prior = book.world('target').resolve(allow_transfer=True)
        y, x, _ = np.argwhere(prior.links != actual)[0]
        start = single(y, x)
        goal = worlds.reply(prior.links, 1, start)
        records = []
        for opt_in in (False, True):
            local = spectrum.Memory.loads(book.dumps())
            w = local.world('target')
            out = w.pursue(start, goal, 1, lambda x, b: worlds.reply(actual, b, x),
                           policy='targeted', allow_exception=opt_in)
            self.assertTrue(out.decision.first.exact)
            self.assertEqual(out.observed, 1)
            self.assertEqual(out.revised, opt_in)
            self.assertEqual(w.status()['conflicts'][prior.rule_id], 1)
            self.assertIsNone(w.status()['rule_id'])
            with self.assertRaises(spectrum.NeedObservation):
                w.resolve(allow_transfer=True)
            with self.assertRaises(spectrum.NeedObservation):
                w.export_rule()
            records.append(local.dumps())
            if opt_in:
                # The updated path can be certified despite missing this goal.
                self.assertTrue(out.certified)
                self.assertFalse(out.plan.exact)
                self.assertEqual((out.plan.distance, out.work['rescore']), (2, 1))
                truth = worlds.reply(actual, out.plan.commands[0], start)
                np.testing.assert_array_equal(out.forecast[0], truth)
            else:
                self.assertIsNone(out.plan)
                self.assertIsNone(out.forecast)
                self.assertFalse(out.certified)
        self.assertEqual(records[0], records[1])

    def test_multiple_conflicts_exceed_the_single_exception_model(self):
        book, actual, _, _, _ = worlds.setup(SEED+1, 'broken')
        w = book.world('target')
        start = single()
        out = w.pursue(start, worlds.reply(actual, 0, start), 1,
                       lambda x, b: worlds.reply(actual, b, x),
                       policy='fixed', allow_exception=True)
        self.assertGreater(max(w.status()['conflicts'].values()), 1)
        self.assertIsNone(out.plan)
        self.assertFalse(out.revised)
        self.assertEqual(out.observed, 1)

    def test_no_resolved_map_and_no_guesses(self):
        start = single()
        for kind in ('missing', 'rivals'):
            book, actual, _, _, _ = worlds.setup(SEED, kind)
            w = book.world('target')
            goal = worlds.reply(actual, 0, start)
            read = Mock(side_effect=lambda x, b: worlds.reply(actual, b, x))
            abstain = w.pursue(start, goal, 1, read, policy='think')
            self.assertEqual(abstain.decision.action, 'abstain')
            self.assertIsNone(abstain.plan)
            read.assert_not_called()
            answer = w.pursue(start, goal, 1, read)
            self.assertEqual(answer.decision.action, 'ask')
            self.assertIsNone(answer.decision.first)
            self.assertTrue(answer.plan.exact and answer.certified)
            read.assert_called_once()

    def test_invalid_settings_or_bad_reply_cannot_change_memory(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'valid')
        w = book.world('target')
        start = single()
        goal = worlds.reply(actual, 1, start)
        before = book.dumps()
        for settings in [dict(reachable=1), dict(price=-1), dict(credit=1.0), dict(risk=-1),
                         dict(risk=1001), dict(risk=True), dict(policy='other')]:
            with self.assertRaises(ValueError):
                w.decide(start, goal, 1, **settings)
        for steps in (0, 33, 1.0, True):
            with self.assertRaises(ValueError):
                w.pursue(start, goal, steps)
        with self.assertRaises(ValueError):
            w.pursue(start, goal, 1, allow_exception=1)
        with self.assertRaises(ValueError):
            w.pursue(start, goal, 1, lambda x, b: x[:-1], policy='targeted')
        self.assertEqual(before, book.dumps())
