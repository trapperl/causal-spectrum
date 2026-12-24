"""Synthetic successes, regressions and damaged trace checks for 122."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

import numpy as np

import replay122 as audit


HEX = '0123456789abcdef'


def fixture(requested=31):
    # Right and down commute on an empty board. All words with a specified
    # number of down steps have the same endpoint. The two extreme goals
    # (all right or all down) each have just one generating word.
    start = np.zeros((48, 48), dtype=np.uint8)
    start[0, 0] = 1
    routes = audit.flat._addresses(((0, 1), (1, 0)))
    down = requested.bit_count()
    goal = np.roll(start, (down, 5-down), (0, 1))
    scores = {}
    for k in audit.ARMS:
        alternate = k in ('learned', 'local')
        fourth = HEX[::-1] if alternate else HEX
        base = 16 if alternate else 0
        order = sorted(range(16), key=lambda i: (base+i).bit_count() != down)
        terminal = ''.join(HEX[i] for i in order)
        chosen = base + order[0]
        reached = chosen.bit_count() == down
        prediction = np.roll(start, (chosen.bit_count(), 5-chosen.bit_count()), (0, 1))
        raw = ['01', '0123', '01234567', HEX, terminal]
        survived = base <= requested < base+16
        scores[k] = dict(chosen=chosen, reached=reached, original=chosen == requested,
                         prediction=sha256(prediction).hexdigest(),
                         drop=(0 if order.index(requested-base) < 8 else 5) if survived else 4,
                         orders=raw[:3]+[fourth, terminal], log_orders=raw,
                         saved=int(alternate and survived), cut=int(alternate and not survived),
                         error=0 if reached else 2, expected_error=0 if reached else 2,
                         model_error=0, transitions=46, estimates=52, leaves=16)
    selected = {k: k if scores[k]['expected_error'] < scores['log']['expected_error'] else 'log'
                for k in audit.ARMS[1:]}
    task = dict(depth=5, requested=requested, start=sha256(start).hexdigest(),
                goal=sha256(goal).hexdigest(), scores=scores, selected=selected)
    return task, start, routes, requested << 27, True


class Replay(TestCase):
    def test_saved_solution_costs_another_search(self):
        checked, protected = audit._task(*fixture())
        self.assertEqual((checked['learned']['saved'], checked['learned']['gains']), (1, 1))
        self.assertEqual((protected['learned']['gains'], protected['learned']['replaced']), (1, 1))
        for result in protected.values():
            self.assertEqual((result['retries'], result['updates']), (1, 196))
            self.assertEqual(result['regressions'], 0)

    def test_protected_hit_skips_a_harmful_retry(self):
        checked, protected = audit._task(*fixture(0))
        self.assertEqual((checked['learned']['cut'], checked['learned']['regressions']), (1, 1))
        for result in protected.values():
            self.assertEqual((result['retries'], result['updates']), (0, 98))
            self.assertEqual((result['reached'], result['regressions']), (1, 0))

    def test_exact_goal_with_alternative_solution_retains_baseline(self):
        task, *args = fixture(16)
        checked, protected = audit._task(task, *args)
        self.assertEqual((checked['log']['original'], checked['log']['reached']), (0, 1))
        self.assertEqual(protected['learned']['replaced'], 0)
        task['selected']['learned'] = 'learned'
        with self.assertRaisesRegex(ValueError, 'choice'):
            audit._task(task, *args)

    def test_inexact_maps_cannot_guarantee_preservation(self):
        task, start, routes, word, _ = fixture(0)
        task['scores']['log']['expected_error'] = 3
        task['selected'] = {k: k for k in audit.ARMS[1:]}
        _, protected = audit._task(task, start, routes, word, False)
        self.assertEqual(protected['learned']['regressions'], 1)

    def test_reject_omission_and_mismatched_counters(self):
        task, *args = fixture()
        for key in ('saved', 'cut', 'transitions', 'leaves', 'estimates', 'chosen',
                    'drop', 'expected_error', 'error', 'model_error'):
            bad = deepcopy(task)
            bad['scores']['learned'][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit._task(bad, *args)
        del task['scores']['kept']
        with self.assertRaisesRegex(ValueError, 'policy'):
            audit._task(task, *args)

    def test_reject_invalid_orders_and_different_shared_ranks(self):
        task, *args = fixture()
        for key, name, code in (('orders', 'local', '00'), ('orders', 'log', '10'),
                                ('log_orders', 'floor', '10')):
            bad = deepcopy(task)
            bad['scores'][name][key][0] = code
            with self.subTest(key=key, name=name), self.assertRaises(ValueError):
                audit._task(bad, *args)
        task['scores']['learned']['orders'].pop()
        with self.assertRaisesRegex(ValueError, 'depth'):
            audit._task(task, *args)

    def test_recheck_terminal_hamming_below_chosen_word(self):
        task, *args = fixture()
        for score in task['scores'].values():
            for key in ('orders', 'log_orders'):
                code = score[key][-1]
                score[key][-1] = code[:-2]+code[-2:][::-1]
        with self.assertRaisesRegex(ValueError, 'Hamming'):
            audit._task(task, *args)
