"""Matched controls and scoring independent of the fitted controller."""
import unittest
import numpy as np

from .active_experiment import score, streams
from .active_policy import THRESHOLD, fixed
from .active_revisit import acquire
from .active_world import clean


def levels(times, passes=None, k=3):
    return [dict(views=t, strength=THRESHOLD if t==passes else 0., proposed=k)
            for t in times]


def sample():
    return dict(seed=11,display=0,k=3,sigma_a=.38,sigma_b=.35,
                a_discrete=levels((1,2,4,8),4), a_smooth=levels((1,2,4,8)),
                b_discrete=levels((1,2,4),4), b_smooth=levels((1,2,4)))


class ActiveExperimentTests(unittest.TestCase):
    def test_same_a_and_different_b(self):
        case = sample()
        a, b = streams(case,'hidden')
        c, d = streams(case,'continuous')
        self.assertIs(a[1],c[1])
        self.assertNotEqual(b,d)
        self.assertIs(d[1],streams(case,'direct')[1][1])

    def test_separate_pausing_too_soon_from_bad_switch(self):
        case = sample()
        paused = score(case,'direct',fixed(2,0))
        self.assertTrue(paused['missed'] and paused['premature'])
        switched = score(case,'direct',fixed(2,4))
        self.assertTrue(switched['missed'])
        self.assertFalse(switched['premature'])
        late = score(case,'hidden',fixed(4,2))
        self.assertTrue(late['missed'])
        self.assertFalse(late['premature'])
        self.assertEqual(score(case,'hidden',fixed(2,4))['outcome'],'correct')

    def test_false_pass_is_never_a_hidden_success(self):
        case = dict(sample(),a_smooth=levels((1,2,4,8),1))
        for family in ('hidden','continuous'):
            self.assertEqual(score(case,family,fixed(1,4))['outcome'],'wrong')

    def test_first_pass_cannot_be_skipped_in_counterfactual(self):
        case = sample()
        case['a_discrete'][1].update(strength=.8,proposed=7)
        row = score(case,'direct',fixed(1,0))
        self.assertFalse(row['missed'])
        self.assertEqual(score(case,'direct',fixed(8,0))['outcome'],'wrong')

    def test_return_cost_and_causal_order(self):
        order = []
        def get(sensor):
            order.append(sensor)
            return dict(strength=sensor,proposed=3)
        result = acquire(get)
        self.assertEqual(order,[0,1])
        self.assertEqual((result['decision'],result['extra_cost']),(3,3))
        quick = acquire(lambda i: {0:dict(strength=1.,proposed=4)}[i])
        self.assertEqual((quick['decision'],quick['extra_cost']),(4,1))

    def test_signal_energy_and_unseen_split(self):
        data = clean(11,0,'test',3,0)
        x = data[-1]
        for patch in x.values():
            np.testing.assert_allclose(np.linalg.norm(patch,axis=1),2.,atol=1.e-7)
        self.assertEqual(len(np.unique(x['b_discrete'],axis=0)),3)
        self.assertEqual(len(np.unique(x['a_smooth'],axis=0)),512)
        self.assertNotEqual(data[0][0],clean(11,0,'fit',2,0)[0][0])


if __name__=='__main__':
    unittest.main()
