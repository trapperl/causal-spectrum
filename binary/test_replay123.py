"""Independent replay tests using synthetic searches and archived layouts."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import replay123 as audit


def example(requested=22):
    # A single grain walks down a binary tree. Each five-bit word ends at
    # a different site. Prefix 11 survives the bonus and misses the log cut.
    start = np.zeros((48, 48), dtype='u1')
    start.flat[0] = 1
    routes = (2*np.arange(start.size) + np.array([[1], [2]])) % start.size
    goal = np.roll(start, 31+requested)
    digits = '0123456789abcdef'
    scores = {}
    for name in audit.ARMS:
        bonus = name in ('fixed', 'outcome')
        leaves = [*range(8), *range(16, 24)] if bonus else list(range(16))
        order = sorted(range(16), key=lambda i: leaves[i] != requested)
        terminal = ''.join(digits[i] for i in order)
        log = ['01', '0123', '01234567', digits, terminal]
        own = log[:3]+['08192a3b4c5d6e7f' if bonus else digits, terminal]
        chosen = leaves[order[0]]
        hit = chosen == requested
        error = 0 if hit else 2
        scores[name] = dict(orders=own, log_orders=log, chosen=chosen, reached=hit, original=hit,
                            drop=0 if hit else 4, saved=int(hit and requested >= 16),
                            cut=int(not hit and requested < 16), error=error, expected_error=error,
                            prediction=sha256(np.roll(start, 31+chosen)).hexdigest(), model_error=0,
                            transitions=46, estimates=52, leaves=16)
    selected = {k: k if scores[k]['expected_error'] < scores['log']['expected_error'] else 'log'
                for k in audit.ARMS[1:]}
    task = dict(scores=scores, selected=selected, depth=5, requested=requested,
                goal=sha256(goal).hexdigest(), start=sha256(start).hexdigest())
    return task, start, routes, routes, requested << 27


class Replay(TestCase):
    def test_retry_rescues_a_miss_but_skips_an_already_solved_goal(self):
        for request, gain, cost in ((22, 1, 196), (14, 0, 98), (0, 0, 98), (31, 0, 196)):
            result = audit._task(*example(request))
            retry = result['retry_outcome']
            self.assertEqual((retry['gains'], retry['losses'], retry['updates']), (gain, 0, cost))
            self.assertEqual(retry['replaced'], gain)
            self.assertEqual(result['outcome']['updates'], 98)

    def test_wrong_map_gate_uses_forecasts_and_replay_checks_both_endpoints(self):
        task, start, routes, inferred, word = example()
        # In truth the all-zero word reaches the same cell as the requested one.
        truth = routes.copy()
        truth[0, 15] = 31+task['requested']
        for score in task['scores'].values():
            score.update(error=0, reached=True, model_error=score['expected_error'])
        result = audit._task(task, start, truth, inferred, word)
        self.assertEqual(result['retry_outcome']['replaced'], 1)
        self.assertEqual(result['retry_outcome']['gains'], 0)
        task['scores']['log']['model_error'] = 0
        with self.assertRaisesRegex(ValueError, 'forecast'):
            audit._task(task, start, truth, inferred, word)

    def test_protected_tie_must_retain_log(self):
        task, *args = example(0)
        task['selected']['outcome'] = 'outcome'
        with self.assertRaisesRegex(ValueError, 'choice'):
            audit._task(task, *args)

    def test_cutoff_rule_is_checked_independently_of_following_steps(self):
        for name, step, code in [('outcome', 3, '0123456789abcdfe'),
                                 ('fixed', 3, '0123456789abcdef'), ('scheduled', 3, '08192a3b4c5d6e7f')]:
            task, *args = example()
            task['scores'][name]['orders'][step] = code
            with self.subTest(name=name, step=step), self.assertRaisesRegex(ValueError, 'schedule'):
                audit._task(task, *args)

    def test_outcome_switches_at_most_once_and_schedule_only_at_step_seven(self):
        log = ['01', '0123', '01234567']+['0123456789abcdef']*5
        own = log.copy()
        own[6] = '08192a3b4c5d6e7f'
        score = dict(log_orders=log, orders=own, saved=0, cut=0)
        audit._trace(score, 'scheduled', 8, 0, {})
        audit._trace(score, 'outcome', 8, 0, {})
        own[3] = own[6]
        with self.assertRaisesRegex(ValueError, 'repeated'):
            audit._trace(score, 'outcome', 8, 0, {})
        with self.assertRaisesRegex(ValueError, 'schedule'):
            audit._trace(score, 'scheduled', 8, 0, {})
        own[6] = own[3] = log[3]
        with self.assertRaisesRegex(ValueError, 'schedule'):
            audit._trace(score, 'scheduled', 8, 0, {})
        audit._trace(score, 'outcome', 8, 0, {})

    def test_corrupted_orders_counts_and_work_are_rejected(self):
        task, *args = example()
        for key in ('saved', 'cut', 'transitions', 'estimates', 'expected_error', 'chosen'):
            bad = deepcopy(task)
            bad['scores']['outcome'][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit._task(bad, *args)
        for key, name, code in (('orders', 'outcome', '00'), ('log_orders', 'fixed', '10')):
            bad = deepcopy(task)
            bad['scores'][name][key][0] = code
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit._task(bad, *args)
        del task['scores']['fixed']
        with self.assertRaisesRegex(ValueError, 'policy'):
            audit._task(task, *args)

    def test_incorrect_terminal_tie_below_first_is_rejected(self):
        task, *args = example()
        for score in task['scores'].values():
            for key in ('orders', 'log_orders'):
                code = score[key][-1]
                score[key][-1] = code[:-2]+code[-2:][::-1]
        with self.assertRaisesRegex(ValueError, 'ranking'):
            audit._task(task, *args)


class Control(audit.prior_planner.Planner):
    """Reuse 122's policies to exercise the attachment checker independently."""

    def plan(self, goal, depth, policies):
        if self.model is None:
            return super().plan(goal, depth, policies)
        plans = super().plan(goal, depth)
        return dict(plans, outcome=plans['local'], fixed=plans['kept'], scheduled=plans['log'])


class Retention(TestCase):
    @classmethod
    def setUpClass(cls):
        row = json.loads((audit.FOLDER.parent/'122-retain'/'summary.json').read_bytes())['result']['worlds'][0]
        cls.seed = row['seed']
        cls.graph = audit.worlds.design.frozen()
        src, cls.truth, cls.field = audit.worlds._setting(cls.seed, row['group'])
        cls.routes = audit.retention._calibrate(cls.graph, row, src, cls.truth, cls.field)

    def check(self, planner):
        return audit._retention(self.seed, self.graph, self.routes.copy(), self.truth, self.field,
                                planner, audit.prior_planner.load_model())

    def test_both_predecessors_and_detached_log(self):
        result = self.check(Control)
        self.assertEqual(result['identical_paths'], 2)
        for key in ('identical_121', 'identical_122_log', 'identical_122_learned',
                    'identical_122_floor', 'detached_log'):
            self.assertEqual(result[key], 1)

    def test_changed_input_fails_even_after_selecting_the_same_word(self):
        class Broken(Control):
            def plan(self, goal, depth, policies):
                plans = super().plan(goal, depth, policies)
                if self.model is None:
                    self.routes[0, 0] ^= 1
                return plans

        with self.assertRaisesRegex(ValueError, 'changed'):
            self.check(Broken)
