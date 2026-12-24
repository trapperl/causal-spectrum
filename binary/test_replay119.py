"""Counterfactual replay and long-goal checks independent of the fitted model."""
from hashlib import sha256
from unittest import TestCase

import numpy as np

import replay119 as audit
import stencil_world as world


FULL = ((0, 3), (1, 1), (1, 2))
HIDDEN = ((-1, 2), (0, 2), (0, -3))
SEED = 15400119


def _panels(triple, field):
    x = audit.flat.questions.four_boards(tuple(sorted(triple[:2])))
    y = world.step(x, field, triple)
    return x.reshape(4, -1), y.reshape(4, -1), None, None


class Audit(TestCase):
    def test_rebuild_all_alternatives_including_merge(self):
        field = audit.flat.patches._field(SEED+50000)
        actual = audit.flat._addresses(FULL)[field.ravel(), audit.SITES]
        a = dict(known=FULL[:2], answer=None, site=None)
        site = int(np.flatnonzero(field == 2)[0])
        a.update(answer=list(FULL[2]), site=site)
        labels = audit._classes(a, _panels(FULL, field), actual)
        np.testing.assert_array_equal(labels, field.ravel())
        b = dict(known=HIDDEN[:2], answer=None, site=None)
        choices = audit._options(b, _panels(HIDDEN, field), labels)
        self.assertEqual(len(choices), 23)
        self.assertIn(HIDDEN, choices)
        self.assertIn((HIDDEN[0], HIDDEN[2], HIDDEN[1]), choices)
        self.assertIn((HIDDEN[0], HIDDEN[1], HIDDEN[1]), choices)

    def test_whole_predicted_partition_including_unobserved_answers(self):
        routes = audit.flat._addresses([(0, -3), (0, 2)])
        x = np.zeros((48, 48), 'u1')
        x[0, 0] = 1
        hashes = [sha256(x.tobytes()+np.roll(x, shift, axis=1).tobytes()).hexdigest()
                  for shift in (-3, 2)]
        bins = {digest: [i] for i, digest in enumerate(hashes)}
        query = dict(sites=[0], before=2, after=1, xy=hashes[0], patterns=2,
                     outcomes=bins, worst=1)
        arm = dict(prior=[0, 1], queries=[query], choice=0, survivors=[0], certified=True)
        score = dict(wrong=0, false=0)
        self.assertEqual(audit._arm('safe', arm, score, routes, routes[0])['certified'], 1)
        bins[hashes[1]] = [0]
        with self.assertRaises(ValueError):
            audit._arm('safe', arm, score, routes, routes[0])

    def test_wrong_certainty_must_be_reported(self):
        routes = audit.flat._addresses([(0, -3), (0, 2)])
        arm = dict(prior=[1], queries=[], choice=1, survivors=[1], certified=True)
        score = dict(wrong=2304, false=2304)
        self.assertEqual(audit._arm('trust', arm, score, routes, routes[0])['exact'], 0)
        with self.assertRaises(ValueError):
            audit._arm('trust', arm, dict(score, false=0), routes, routes[0])
        with self.assertRaises(ValueError):
            audit._arm('safe', arm, score, routes, routes[0])

    def test_independent_goal_and_selected_outcome(self):
        field = audit.flat.patches._field(SEED+50000)
        triples = FULL, HIDDEN
        routes = [audit.flat._addresses(t)[field.ravel(), audit.SITES] for t in triples]
        word = int(np.random.default_rng([SEED, 119102]).integers(1 << 24))
        start = goal = audit.flat.patches._scenes(SEED, 119101, 1)[0]
        for b in f'{word:024b}':
            goal = world.step(goal, field, triples[int(b)])
        score = dict(chosen=word, error=0, reached=True, original=True,
                     prediction=sha256(goal).hexdigest(), expected_error=0, model_error=0)
        long = dict(requested=word, depth=24, goal=sha256(goal).hexdigest(),
                    start=sha256(start).hexdigest(), scores={'plan': score})
        models = {'safe': routes}
        self.assertEqual(audit._goals(SEED, long, routes, models), {'plan': 1})
        score['model_error'] = 1
        with self.assertRaises(ValueError):
            audit._goals(SEED, long, routes, models)
        score['model_error'] = 0
        score['error'] = 1
        with self.assertRaises(ValueError):
            audit._goals(SEED, long, routes, models)
        score.update(error=0, chosen=-1)
        with self.assertRaises(ValueError):
            audit._goals(SEED, long, routes, models)
