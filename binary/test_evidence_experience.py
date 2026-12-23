"""Check that validation rewards, not supplied ambiguity flags, drive the control."""
import unittest

import numpy as np

from evidence_experience import apply, fit_actions


class ExperienceTests(unittest.TestCase):
    def test_value_of_a_probe_depends_on_what_it_predicts(self):
        panels = np.tile([[1,-1],[0,-1]],(8,1))
        state = np.arange(len(panels))//2 % 2
        state[1::2] = 0
        # Only column 1 can help and only in the first context.
        readings = np.zeros((len(state),2,3),np.uint8)
        readings[:,1] = state[:,None]
        data = (state,panels,readings)
        policy = fit_actions(data,data)
        self.assertEqual(apply(policy,0,[1,-1],lambda j: j),(1,True,[(1,1)]))
        self.assertEqual(apply(policy,1,[0,-1],self.fail),(0,True,[]))
        self.assertEqual(apply(policy,1,[-1,-1],self.fail),(1,False,[]))
        # Same fit, but the apparent correlation disappears in validation.
        changed = (state,panels,np.zeros_like(readings))
        reject = fit_actions(data,changed)
        self.assertEqual(apply(reject,1,[1,-1],self.fail)[2],[])
        expensive = fit_actions(data,data,loss=1)
        self.assertEqual(apply(expensive,1,[1,-1],self.fail)[2],[])

    def test_select_repeat_count(self):
        panels = np.tile([[1,-1]],(8,1))
        state = np.arange(8)%2
        readings = np.zeros((8,2,5),np.uint8)
        readings[:,1] = state[:,None]
        readings[:2,1,0] ^= 1
        data = (state,panels,readings)
        policy = fit_actions(data,data)
        self.assertEqual(policy['1?'][:2],[3,1])
        observed = iter([0,1,1])
        self.assertEqual(apply(policy,0,[1,-1],lambda _:next(observed)),
                         (1,True,[(1,0),(1,1),(1,1)]))


if __name__ == '__main__':
    unittest.main()
