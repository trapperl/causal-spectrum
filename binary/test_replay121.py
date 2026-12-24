"""Synthetic disagreement, counter and endpoint checks for 121."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

import numpy as np

import replay121 as audit


HEX = '0123456789abcdef'
PARENTS = {
    'cells': [0, 1, 2, 3, 4, 7, 10, 11],
    'log': list(range(8)),
    'one': [0, 1, 2, 3, 4, 5, 7, 10],
    'two': [0, 1, 2, 3, 4, 7, 10, 11],
    'near': [0, 1, 2, 3, 4, 5, 7, 8],
}


def fixture():
    # A single grain moves right or down. Words with the same number of
    # set bits tie exactly, so the lowest matching unsigned word must win.
    start = np.zeros((48, 48), dtype=np.uint8)
    start[0, 0] = 1
    goal = np.roll(start, (2, 3), (0, 1))
    routes = audit.flat._addresses(((0, 1), (1, 0)))
    scores = {}
    for name, parents in PARENTS.items():
        leaves = [2*w+b for w in parents for b in (0, 1)]
        order = sorted(range(16), key=lambda i: leaves[i].bit_count() != 2)
        terminal = ''.join(HEX[i] for i in order)
        ranks = [['01', '10'], ['0123', '0123'], ['01234567', '76543210'],
                 [HEX, '012347ab5689cdef'], [terminal, terminal]]
        scores[name] = dict(ranks=ranks, chosen=3, original=False, reached=True,
                            error=0, prediction=sha256(goal).hexdigest(), model_error=0,
                            expected_error=0, transitions=46, estimates=52, leaves=16,
                            drop=0 if 10 in parents else 4, disputes=1,
                            swaps={'one': 1, 'two': 2, 'near': 1}.get(name, 0),
                            saved=int(name in ('one', 'two')), cut=0)
    task = dict(depth=5, requested=20, goal=sha256(goal).hexdigest(),
                start=sha256(start).hexdigest(), scores=scores)
    return task, start, routes, 20 << 27, True


class Replay(TestCase):
    def test_same_goal_different_programs(self):
        task, *args = fixture()
        results = audit._task(task, *args)
        for name, score in task['scores'].items():
            expanded, _, _ = audit._trace(name, score, 5, 20, {})
            self.assertEqual(sorted(expanded['kept'][3]), PARENTS[name])
            self.assertEqual(results[name]['discarded'], int(10 not in PARENTS[name]))
            self.assertEqual((results[name]['reached'], results[name]['original']), (1, 0))

    def test_cut_excludes_shared_lowest_rank_and_near_uses_ninth(self):
        scores = fixture()[0]['scores']
        for name, requested, saved, cut in (('one', 12, 0, 1), ('one', 14, 0, 0),
                                             ('two', 10, 0, 1), ('near', 16, 1, 0)):
            score = dict(scores[name], saved=saved, cut=cut)
            audit._trace(name, score, 5, requested, {})

    def test_reject_corrupt_ranks_and_inconsistent_shared_order(self):
        task, *args = fixture()
        for code in ('00', '1', '02', '10'):
            bad = deepcopy(task)
            bad['scores']['one']['ranks'][0][0] = code
            with self.assertRaises(ValueError):
                audit._task(bad, *args)

    def test_recheck_hamming_ties_below_chosen_word(self):
        task, *args = fixture()
        last = task['scores']['log']['ranks'][-1]
        last[:] = [code[:-2]+code[-2:][::-1] for code in last]
        with self.assertRaisesRegex(ValueError, 'Hamming'):
            audit._task(task, *args)

    def test_reject_incorrect_counters_work_and_scores(self):
        task, *args = fixture()
        for k in ('swaps', 'disputes', 'saved', 'cut', 'drop', 'chosen', 'transitions',
                  'estimates', 'leaves', 'error', 'expected_error', 'model_error'):
            bad = deepcopy(task)
            bad['scores']['one'][k] += 1
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit._task(bad, *args)
