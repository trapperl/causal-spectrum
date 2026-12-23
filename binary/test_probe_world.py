"""Check the action simulator, reference anchors and noisy calibration."""
import unittest

import numpy as np

from probe_world import calibrate,describe,menus,moves,physical_moves
from recovery_verify import key
from sense_world import SEEDS


class ProbeWorldTests(unittest.TestCase):
    def test_physical_actions_and_labels(self):
        self.assertEqual(len({tuple(describe(seed)) for seed in SEEDS}),len(SEEDS))
        for seed in SEEDS:
            labels = describe(seed)
            self.assertEqual(len(set(labels)),12)
            physical = physical_moves(seed)
            self.assertEqual(physical.shape,(12,8))
            self.assertEqual(physical.dtype,np.uint8)
            for x in range(8):
                v,a,t = f'{x:03b}'
                expected = {'Toggle vision':x^4, 'Toggle audio':x^2, 'Toggle touch':x^1,
                            'Swap vision and audio':int(a+v+t,2),
                            'Swap vision and touch':int(t+a+v,2),
                            'Swap audio and touch':int(v+t+a,2),
                            'Invert all three':7-x, 'Rotate bits left':int(a+t+v,2),
                            'Rotate bits right':int(t+v+a,2),
                            'Set vision to zero':int('0'+a+t,2),
                            'Set audio to zero':int(v+'0'+t,2),
                            'Set touch to zero':int(v+a+'0',2)}
                self.assertEqual(dict(zip(labels,physical[:,x].tolist())),expected)

    def test_internal_coordinates_and_symmetry(self):
        for seed in SEEDS:
            _,lookup = key(seed)
            m = moves(seed)
            self.assertEqual(m.dtype,np.uint8)
            np.testing.assert_array_equal(m[:,lookup],lookup[physical_moves(seed)])
            for action,row in enumerate(m):
                if action<9:
                    self.assertEqual(len(set(row)),8)
                    np.testing.assert_array_equal(row[::-1],7-row)
                else:
                    self.assertEqual(len(set(row)),4)
                    np.testing.assert_array_equal(row[row],row)
                    self.assertTrue((row[::-1]!=7-row).all())

    def test_noisy_single_action_calibration(self):
        for seed in SEEDS:
            clean = calibrate(seed,noise=0)
            flipped = calibrate(seed,noise=100)
            mixed = calibrate(seed)
            for name,value in mixed.items():
                self.assertEqual(value.dtype,np.uint8)
                self.assertEqual(value.shape,(12*8*31,))
                if name!='after':
                    np.testing.assert_array_equal(value,clean[name])
                    np.testing.assert_array_equal(value,flipped[name])
            a,b = mixed['action'],mixed['before']
            np.testing.assert_array_equal(np.bincount(8*a+b),np.full(96,31))
            expected = moves(seed)[a,b]
            np.testing.assert_array_equal(expected,clean['after'])
            np.testing.assert_array_equal(expected^7,flipped['after'])
            error = (expected^mixed['after'])[:,None] & [4,2,1]
            rates = (error!=0).mean(0)
            self.assertTrue(((.07<rates)&(rates<.13)).all())
            simultaneous = ((error!=0).sum(1)>=2).mean()
            self.assertTrue(.015<simultaneous<.045)

    def test_menu_sampling(self):
        for seed in SEEDS:
            ids = menus(seed,5000)
            self.assertEqual(ids.shape,(5000,3))
            self.assertEqual(ids.dtype,np.uint8)
            self.assertTrue((ids<9).all())
            self.assertTrue((np.diff(np.sort(ids,axis=1),axis=1)>0).all())
            self.assertEqual(len({tuple(row) for row in np.sort(ids,axis=1)}),84)
            np.testing.assert_array_equal(ids,menus(seed,5000))
            self.assertEqual(menus(seed,0).shape,(0,3))

    def test_invalid_inputs(self):
        for count in (-1,False,2.5):
            with self.assertRaises(ValueError):
                menus(11,count)
        for repeats,noise in [(0,10),(True,10),(2,-1),(2,101),(2,3.5)]:
            with self.assertRaises(ValueError):
                calibrate(11,repeats,noise)


if __name__=='__main__':
    unittest.main()
