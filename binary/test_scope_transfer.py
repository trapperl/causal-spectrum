import unittest
from unittest.mock import patch

import numpy as np
import scope_transfer as t


class Transfer(unittest.TestCase):
    def test_compiled_plans_match_direct_graph(self):
        stride,start,cmd,test,slots = t._draw(16)
        x,y = t.lengths._stream(start,cmd,(*stride,3))
        model = t.state.fit(x,y,16,'both')
        with patch.object(t.jump,'_target',side_effect=AssertionError):
            direct = t.plans._lock(model,test,slots)
            fast = t._lock(model,test,slots)
        for a,b in zip(direct,fast,strict=True):
            np.testing.assert_equal(a,b)
            self.assertFalse(b.flags.writeable)

    def test_rule_is_unknown_and_lengths_matched(self):
        stride,start,cmd,test,slots = t._draw(17)
        self.assertEqual(len(np.unique(slots)),16)
        self.assertFalse(np.array_equal(start,test))
        np.testing.assert_equal(cmd[::2],1-cmd[1::2])
        data = [t.lengths._stream(start,cmd,(*stride,k)) for k in t.LENGTHS]
        np.testing.assert_equal(data[0][0][:4096],data[1][0][:4096])
        self.assertFalse(np.array_equal(data[0][1],data[1][1]))

    def test_truth_after_four_choices(self):
        marks = []
        lock,ref = t._lock,t.jump._target
        def record(*args):
            marks.append('lock')
            return lock(*args)
        def check(board,*args):
            if len(board)==64:
                marks.append('truth')
            return ref(board,*args)
        with patch.object(t,'_lock',side_effect=record),patch.object(t.jump,'_target',side_effect=check):
            case = t._case(15400105)
        self.assertEqual(marks,['lock']*4+['truth']*24)
        t._stats([case,case])
        case['cases'][1]['choices'][0][1] ^= 1
        with self.assertRaises(ValueError):
            t._stats([case,case])
