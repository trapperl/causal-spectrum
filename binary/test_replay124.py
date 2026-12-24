"""Small exact tree, changed maps and regression checks for 124's replay."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import replay124 as audit


DIGITS = '0123456789abcdef'
SWAP = '08192a3b4c5d6e7f'
GUARD = '01238ace45679bdf'


def example(request=44):
    # A single grain follows a binary tree with 64 distinct six-step goals.
    # Intervention at 4 admits ranks 9-12. Without protection, all four
    # admitted parents lose both children at 5. Protection keeps 16,18,20,22.
    start = np.zeros((48, 48), dtype='u1')
    start.flat[0] = 1
    routes = (2*np.arange(start.size)+np.array([[1], [2]])) % start.size
    goal = np.roll(start, 63+request)
    scores = {}
    for name in audit.ARMS:
        change, protect = name in audit.ARMS[3:], name in ('fixed', 'two')
        leaves = [*range(8), 32, 33, 36, 37, 40, 41, 44, 45] if protect else list(range(16))
        order = sorted(range(16), key=lambda j: leaves[j] != request)
        terminal = ''.join(DIGITS[j] for j in order)
        log = ['01', '0123', '01234567', DIGITS, DIGITS, terminal]
        own = log.copy()
        if change:
            own[3] = SWAP
        if protect:
            own[4] = GUARD
        chosen = leaves[order[0]]
        error = 2*int(chosen != request)
        trace = [[10, c] for c in [1, 2, 4, 4, 4]]
        scores[name] = dict(orders=own, log_orders=log, chosen=chosen, reached=error == 0,
                            error=error, expected_error=error, model_error=0, original=error == 0,
                            prediction=sha256(np.roll(start, 63+chosen)).hexdigest(),
                            saved=int(change and request == 44)+int(protect and request == 44),
                            cut=0, drop=0 if not error else 5 if change else 4,
                            transitions=62, estimates=98, leaves=16,
                            confidence=dict(trace=trace) if name == 'log' else dict(step=4))
    selected = {k: k if scores[k]['error'] < scores['log']['error'] else 'log' for k in audit.ARMS[1:]}
    if not scores['log']['expected_error']:
        scores = dict(log=scores['log'])
    task = dict(scores=scores, selected=selected, depth=6, requested=request,
                goal=sha256(goal).hexdigest(), start=sha256(start).hexdigest())
    weights = {k: [0]*len(audit.trace124.NAMES) for k in ('one', 'two')}
    return task, start, routes, routes, request << 26, dict(fixed={'6': 4}, weights=weights)


class Replay(TestCase):
    def test_protection_can_change_success_at_the_same_budget(self):
        totals = audit._task(*example())
        for name in audit.ARMS:
            self.assertEqual(totals[name]['updates'], 160 if name == 'log' else 320)
            self.assertEqual(totals[name]['gains'], int(name in ('fixed', 'two')))

    def test_no_retry_on_perfect_forecast(self):
        task, *args = example(0)
        for row in audit._task(task, *args).values():
            self.assertEqual((row['goals'], row['updates'], row['retries']), (1, 160, 0))
        task['scores']['one'] = task['scores']['log']
        with self.assertRaisesRegex(ValueError, 'uncharged'):
            audit._task(task, *args)

    def test_wrong_routes_preserve_forecast_based_selection(self):
        task, start, routes, learned, word, model = example()
        truth = routes.copy()
        truth[0, 31] = 63+44  # Zero word also solves the goal. The planner cannot know this.
        for score in task['scores'].values():
            score.update(error=0, reached=True, model_error=score['expected_error'])
        result = audit._task(task, start, truth, learned, word, model)
        self.assertEqual(result['two']['gains'], 0)
        self.assertEqual(result['two']['retries'], 1)
        task['scores']['log']['model_error'] = 0
        with self.assertRaisesRegex(ValueError, 'forecast'):
            audit._task(task, start, truth, learned, word, model)

    def test_guard_chooses_higher_ranked_sibling_and_best_remaining(self):
        # Four promoted parents 8-11 occupy word-sorted slots 4-7.
        parents = [0, 8, 1, 9, 2, 10, 3, 11]
        self.assertEqual(audit._guarded(DIGITS, parents), GUARD)
        self.assertEqual(audit._guarded('9012345678badcfe', parents), '90123bdf45678ace')
        self.assertEqual(audit._guarded(DIGITS[::-1], parents), DIGITS[::-1])

    def test_reject_wrong_second_decision(self):
        for name, code in [('two', DIGITS), ('fixed', '01239ace45678bdf'), ('one', GUARD),
                           ('same', GUARD), ('two', '10238ace45679bdf')]:
            task, *args = example()
            task['scores'][name]['orders'][4] = code
            with self.subTest(name=name, code=code), self.assertRaises(ValueError):
                audit._task(task, *args)

    def test_wrong_timing_or_controls_are_rejected(self):
        task, *args = example()
        wrong = dict(args[-1], fixed={'6': 5})
        with self.assertRaisesRegex(ValueError, 'step'):
            audit._task(task, *args[:-1], wrong)
        for name, step in [('one', 3), ('two', 5), ('fixed', True)]:
            bad = deepcopy(task)
            bad['scores'][name]['confidence']['step'] = step
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'step'):
                audit._task(bad, *args)

    def test_integer_timing_ties_and_opposite_preferences(self):
        trace = [[10, 4] for _ in range(7)]
        w = [0]*len(audit.trace124.NAMES)
        weights = dict(one=w.copy(), two=w.copy())
        self.assertEqual(audit._timing(trace, 256, 8, weights), dict(one=4, two=4))
        weights['one'][0] = 1
        weights['two'][0] = -1
        self.assertEqual(audit._timing(trace, 256, 8, weights), dict(one=6, two=4))

    def test_corrupted_trace_budget_totals_and_terminal_ties(self):
        task, *args = example()
        for key in ('cut', 'saved', 'transitions', 'estimates', 'leaves', 'expected_error', 'chosen'):
            bad = deepcopy(task)
            bad['scores']['two'][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit._task(bad, *args)
        for trace in ([[0, 3]]*5, [[65536, 1]]*5, []):
            bad = deepcopy(task)
            bad['scores']['log']['confidence']['trace'] = trace
            with self.assertRaises(ValueError):
                audit._task(bad, *args)
        bad = deepcopy(task)
        bad['selected']['same'] = 'same'
        with self.assertRaisesRegex(ValueError, 'choice'):
            audit._task(bad, *args)
        for s in task['scores'].values():
            for key in ('orders', 'log_orders'):
                code = s[key][-1]
                s[key][-1] = code[:-2]+code[-2:][::-1]
        with self.assertRaisesRegex(ValueError, 'ranking'):
            audit._task(task, *args)


class Control(audit.old.Planner):
    """Exercise retention with 123 as the attached model."""

    def plan(self, goal, depth, policies, force=False):
        if self.model is None:
            return super().plan(goal, depth, policies)
        if not force:
            raise AssertionError('Retention must also exercise retries on solved tasks')
        plans = super().plan(goal, depth, audit.ARMS[:3])
        return dict(plans, two=plans['outcome'])


class Retention(TestCase):
    @classmethod
    def setUpClass(cls):
        w = json.loads((audit.prior.FOLDER/'pilot.json').read_bytes())['result']['worlds'][0]
        cls.seed = w['seed']
        cls.graph = audit.worlds.design.frozen()
        src, cls.truth, cls.field = audit.worlds._setting(cls.seed, w['group'])
        cls.routes = audit.prior.retention._calibrate(cls.graph, w, src, cls.truth, cls.field)

    def check(self, planner):
        return audit._retention(self.seed, self.graph, self.routes.copy(), self.truth, self.field,
                                planner, audit.old.load_model())

    def test_both_old_retries_and_detached_log_are_preserved(self):
        row = self.check(Control)
        self.assertEqual((row['identical_paths'], row['exact_after']), (2, 2))
        for k in ('detached_log', 'identical_122_learned', 'identical_122_log',
                  'identical_123_log', 'identical_123_learned', 'identical_123_outcome'):
            self.assertEqual(row[k], 1)

    def test_reject_mutation_after_the_search(self):
        class Broken(Control):
            def plan(self, goal, depth, policies, force=False):
                result = super().plan(goal, depth, policies, force)
                if force:
                    self.routes[0, 0] ^= 1
                return result
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.check(Broken)
