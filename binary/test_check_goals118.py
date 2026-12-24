"""Check the independent command-word audit against small fixtures."""
import copy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import check_goals118 as checker
import pair_challenge as task


class GoalAudit(TestCase):
    @staticmethod
    def fixture(seed, group):
        truth = task.world.draw(seed)
        field = task.patches._field(seed+50000)
        if group == 'shuffled':
            field = np.random.default_rng([seed, 117002]).permutation(field.ravel()).reshape(48, 48)
        routes = np.stack([task.design.indices(t, field) for t in truth])
        case = task.run(seed, task.design.frozen(),
                        dict(joint=routes, prior=routes[::-1]), field, truth)
        return dict(group=group, challenge=case, actions=[dict(truth=t) for t in truth])

    @classmethod
    def setUpClass(cls):
        cls.seed = 15400118
        cls.rows = [cls.fixture(cls.seed+i, name) for i, name in enumerate(('coupled', 'shuffled'))]

    def test_replay_and_record_integrity(self):
        result = dict(seed=self.seed, pilot=True, worlds=self.rows,
                      challenge=task.summarize([w['challenge'] for w in self.rows]),
                      digest=checker.flat._digest(self.rows))
        record = dict(study=118, result=result, sha256=checker.flat._digest(result))
        with patch.object(task.world, 'step', side_effect=AssertionError), \
                patch.object(task.design, 'predict', side_effect=AssertionError):
            out = checker.audit(record)
        self.assertEqual(out['total']['scores']['joint']['exact_goals'], 8)
        self.assertEqual(out['total']['endpoints'], 512)
        self.assertEqual(out['groups']['shuffled']['scores']['joint']['exact_tables'], 1)
        record['sha256'] = ''
        with self.assertRaises(ValueError):
            checker.audit(record)
        result['challenge']['random_rate'] = 0
        record['sha256'] = checker.flat._digest(result)
        with self.assertRaises(ValueError):
            checker.audit(record)

    def test_changed_goals_outputs_and_counters(self):
        for k in ('truth', 'matches', 'requested', 'exact_goals', 'chosen', 'prediction'):
            w = copy.deepcopy(self.rows[0])
            c = w['challenge']
            obj = c if k in c else c['scores']['joint']
            if k == 'chosen':
                obj[k][0] ^= 1
            else:
                obj[k] = None
            with self.assertRaises(ValueError):
                checker._world(self.seed, w)

    def test_program_collision_is_a_goal_hit(self):
        blank = np.zeros((1, 48, 48), 'u1')
        with patch.object(task.patches, '_scenes', return_value=blank):
            row = checker._world(931, self.fixture(931, 'coupled'))
        self.assertEqual(row['scores']['joint']['exact_goals'], 4)
        self.assertLess(row['scores']['joint']['exact_programs'], 4)
        self.assertEqual(row['ambiguous_goals'], 4)
        self.assertEqual(checker._totals([row])['random_rate'], 1)
