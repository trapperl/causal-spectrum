"""133. End-to-end practice checks. None of the tests generates a final world."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import assess133 as a
import study133 as s


class Study(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = s.bridge131.load_table()
        cls.e, cls.practice = s.inputs('pilot', 0, 6)
        cls.k, cls.x = s.study130.calibration(cls.e)
        cls.plans = s.choose(cls.k, cls.x, cls.table, cls.practice)

    def test_uncertainty_is_130(self):
        old = s.study130.questions(self.k, self.x, self.table)
        for key in ('commands', 'boards'):
            np.testing.assert_array_equal(getattr(old, key)[:, 2], getattr(self.plans, key)[:, 0])
        np.testing.assert_array_equal(old.scores[:, 2], self.plans.metrics['uncertainty'][:, 0])
        np.testing.assert_array_equal(old.scores[:, 2], self.plans.metrics['uncertainty'][:, -1])

    def test_hidden_inputs_cannot_change_questions(self):
        e = replace(self.e, labels=self.e.labels ^ ~self.k, commands=1-self.e.commands,
                    start=np.roll(self.e.start, 2, axis=-1))
        other = s.choose(*s.study130.calibration(e), self.table, self.practice)
        for name in ('commands', 'boards', 'pair'):
            np.testing.assert_array_equal(getattr(other, name), getattr(self.plans, name))

    def test_no_shared_reply(self):
        b, c = self.plans.boards, self.plans.commands
        replies = s.motion.step_np(b, self.e.labels[:, None], c)
        old = s.complete(self.k, self.x, self.table, self.plans, replies)[0]
        replies[:, 4] = s.motion.step_np(b[:, 4], ~self.e.labels, c[:, 4])
        changed = s.complete(self.k, self.x, self.table, self.plans, replies)[0] ^ old
        np.testing.assert_array_equal(changed.any((2, 3, 4)),
                                      np.tile(np.arange(len(s.ARMS)) == 4, (len(b), 1)))

    def test_shuffle_conserves_each_eligible_line(self):
        v = np.arange(self.k.size).reshape(self.k.shape)
        shuffled = s.shuffle(v, self.k, self.practice.order)
        np.testing.assert_array_equal(shuffled[self.k], v[self.k])
        self.assertTrue((shuffled != v).any())
        for d in (0, 1):
            axis = 2-d
            np.testing.assert_array_equal(np.sort(v[..., d], axis=axis),
                                          np.sort(shuffled[..., d], axis=axis))

    def test_matched_ties_and_fallbacks(self):
        k = np.ones((3, 1, 6, 2), bool)
        k[:2, 0, :, 0] = False
        k[2, 0, 2, 1] = False
        u = np.zeros(k.shape, int)
        u[0, 0, :, 0] = [3, 2, 2, 2, 2, 3]
        u[1, 0, :, 0] = [1, 1, 2, 2, 3, 4]
        pairs, sizes = s.matched(k, u, np.zeros_like(u), [0, 0, 1])
        np.testing.assert_array_equal(pairs, [[2, 8], [4, 6], [5, 5]])
        np.testing.assert_array_equal(sizes, [4, 2, 1])

    def test_reference_digest_and_summaries(self):
        for split in s.PILOT:
            args = (*s.inputs(split, 1, 8), self.table)
            row = s.evaluate(*args)
            ref = s.evaluate(*args, s.spread133.measure_reference)
            self.assertEqual(a.summarize([row], 8), a.summarize([ref], 8))
            row[0]['errors'][0, 0] += 1
            with self.assertRaises(ValueError):
                a.summarize([row], 8)

    def test_joint_rule_and_sign(self):
        x = np.array([1, 2, 3])
        gain = a.compare(2*x, x)
        self.assertTrue(gain['supported'])
        self.assertAlmostEqual(gain['relative'], .5)
        self.assertTrue(a.compare(x, 2*x)['adverse'])
        self.assertFalse(a.compare(x, x)['supported'])
        with patch.object(s, 'PRACTICE', 1):
            def mock():
                return dict(worlds=s.BATCH, vs_combined={k: gain.copy() for k in s.PRIMARY},
                            diagnostic=dict(high_minus_low=gain))
            study = {k: mock() for k in s.PILOT}
            self.assertTrue(a.decision(study, pilot=True)['passed'])
            study['stress']['vs_combined']['shuffled'] = a.compare(x, x)
            self.assertFalse(a.decision(study, pilot=True)['passed'])
            with self.assertRaises(ValueError):
                a.decision(study, pilot=False)
