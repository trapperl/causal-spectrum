"""Synthetic checks of horizon costs, ancestry and realized program scores."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

import numpy as np

import replay120 as audit
import stencil_world as world


def fixture():
    # Keep words 0 through 7. The generating prefix 1111 drops at depth 4.
    moves = (((1, 5), (4, 3), (5, -5)), ((-1, 2), (0, 2), (0, -3)))
    labels = audit.flat.patches._field(15400120)
    routes = [audit.flat._addresses(t)[labels.ravel(), audit.flat.SITES] for t in moves]
    start = audit.flat.patches._scenes(15400120, 120101, 1)[0]
    goal = prediction = start
    for _ in range(8):
        goal = world.step(goal, labels, moves[1])
        prediction = world.step(prediction, labels, moves[0])
    error = int((goal != prediction).sum())
    kept = [list(range(min(1 << i, 8))) for i in range(1, 9)]
    score = dict(kept=kept, chosen=0, drop=4, transitions=94, estimates=238, leaves=16,
                 error=error, original=False, reached=error == 0, model_error=0,
                 expected_error=error, prediction=sha256(prediction).hexdigest())
    task = dict(scores={'cells': score}, depth=8, requested=255, goal=sha256(goal).hexdigest(),
                start=sha256(start).hexdigest())
    return task, start, routes, (1 << 32)-1, True


class Replay(TestCase):
    def test_flat_replay_matches_rolls(self):
        result = audit._task(*fixture())['cells']
        self.assertEqual((result['discarded'], result['original']), (1, 0))
        self.assertEqual(audit._budget(24), 4012)

    def test_wrong_goal_or_errors_rejected(self):
        task, *args = fixture()
        for key, value in [('error', 1), ('model_error', 1), ('expected_error', 1),
                           ('prediction', 'invalid'), ('original', True), ('reached', True)]:
            bad = deepcopy(task)
            bad['scores']['cells'][key] = value
            with self.assertRaises(ValueError):
                audit._task(bad, *args)
        with self.assertRaises(ValueError):
            audit._task(dict(task, requested=254), *args)

    def test_discarded_prefix_cannot_return(self):
        score = fixture()[0]['scores']['cells']
        for invalid in (255, 0, -2):
            bad = deepcopy(score)
            bad['kept'][-1][-1] = invalid
            with self.assertRaises(ValueError):
                audit._trace(bad, 8, 255)

    def test_work_and_drop_are_recomputed(self):
        score = fixture()[0]['scores']['cells']
        for key in ('transitions', 'estimates', 'leaves', 'chosen', 'drop'):
            with self.assertRaises(ValueError):
                audit._trace(dict(score, **{key: score[key]+1}), 8, 255)
        # Remove one stored prefix. Even an honest recount would be below budget.
        score['kept'][-2].pop()
        score.update(transitions=92, leaves=14)
        with self.assertRaisesRegex(ValueError, 'budget'):
            audit._trace(score, 8, 255)
