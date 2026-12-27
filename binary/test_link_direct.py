"""Unit, provenance and held-response checks for the new two-link path."""
import ast
import inspect
import unittest
from unittest.mock import patch

import numpy as np

import link_direct as direct
import link_direct_run as run
import link_direct_eye
import link_direct_score
import link_spectrum as core
import link_spectrum_ear


def bench(x, a):
    # Passive displacement varies with position. The second coordinate also
    # changes the response to a command. All calculations here are exact.
    base = x[:,2:] + x[:,:2]//8
    effects = np.stack([a*(1+x[:,1:2]//16), np.broadcast_to(-a,(len(x),len(a)))],axis=2)
    return base[:,None,:]+effects


class MenuTests(unittest.TestCase):
    def test_joint_quotient(self):
        # A conflict on the very last command at only one receiver must split.
        row = np.zeros((4,41,2),dtype=np.int64)
        row[1,-1,1] = 1
        row[3,-1,0] = 1
        compact, labels = direct.compress(row)
        self.assertEqual(len(compact),3)
        np.testing.assert_array_equal(compact[labels],row)
        self.assertEqual(labels[0],labels[2])
        for bad in (row[:,:40], row[:0], row.astype(float), row[:,:,:1]):
            with self.assertRaises(ValueError):
                direct.compress(bad)

    def test_table_roundtrip(self):
        atlas = direct.Atlas(bench, np.zeros((2,4),dtype=np.int64),bins=8)
        events = atlas.audit()
        self.assertLess(events['classes'],events['raw_classes'])
        # The measured single-block effects compose exactly for this bench.
        x = np.array([[64, -128, 8, -8], [128,128,-16,0],[-128,64,16,24]])
        a = np.array([-20,0,20])
        forecast = atlas.predict(x,0)
        np.testing.assert_array_equal(forecast[:,:,2:],bench(x,core.MENU))
        np.testing.assert_array_equal(forecast[:,:,:2],
                                      core.wrap(x[:,None,:2]+bench(x,core.MENU)))
        np.testing.assert_array_equal(forecast[np.arange(3),a+20],atlas.predict(x,0,a))
        np.testing.assert_array_equal(atlas.predict(x,1),atlas.predict(x,200))
        shifted = x.copy()
        shifted[:,0] += core.TICK
        np.testing.assert_array_equal(forecast,atlas.predict(shifted,0))

    def test_missing_rows_and_bad_commands(self):
        ref = np.zeros((1,4),dtype=np.int64)
        with self.assertRaises(ValueError):
            direct.Atlas(lambda s,a: bench(s,a[:-1]),ref,bins=8)
        atlas = direct.Atlas(bench,ref,bins=8)
        for u in (np.array([-21]),np.array([21]),np.array([0,1]),np.zeros(1)):
            with self.assertRaises(ValueError):
                atlas.predict(ref,0,u)
        with self.assertRaises(ValueError):
            atlas.predict(ref.astype(float),0)
        with self.assertRaises(ValueError):
            atlas.predict(ref,-1)

    def test_partial_acquisition(self):
        ref = np.zeros((1,4),dtype=np.int64)
        log = []
        def instrument(x, menu):
            log.append(len(x)*len(menu))
            return bench(x,menu)
        survey = direct.Survey(instrument)
        small = direct.Atlas(survey,ref,bins=8)
        self.assertEqual(survey.profiles,[[True,False,True,True]])
        self.assertEqual(survey.cost,sum(log))
        full = direct.Atlas(bench,ref,bins=8)
        evidence = run.validate_survey(full,small,survey)
        self.assertEqual(evidence['withheld'],3*8*40)
        self.assertEqual(evidence['exact'],evidence['withheld'])
        self.assertEqual(evidence['max_error'],0)

    def test_false_borrow_is_detected(self):
        ref = np.zeros((1,4),dtype=np.int64)
        def trap(x, menu):
            y = bench(x,menu)
            y[:,:,1] += ((x[:,:1] == 256) & (menu == 17))*8
            return y
        survey = direct.Survey(trap)
        small = direct.Atlas(survey,ref,bins=8)
        full = direct.Atlas(trap,ref,bins=8)
        evidence = run.validate_survey(full,small,survey)
        self.assertEqual(evidence['exact'],evidence['withheld']-1)
        self.assertEqual(evidence['max_error'],8)

    def test_integer_paths(self):
        for obj in (direct, link_direct_eye, link_direct_score, link_spectrum_ear,
                    core.terminal, core.swing, core.Stream, core.markers, core.error, core.wrap):
            for n in ast.walk(ast.parse(inspect.getsource(obj))):
                self.assertNotIsInstance(n,ast.Div)
                if isinstance(n,ast.Constant):
                    self.assertNotIsInstance(n.value,(float,complex))
                if isinstance(n,ast.Attribute):
                    self.assertNotIn(n.attr,('gradient','diff','backward','feedback',
                                              'jacobian','gains','maps','autograd'))
        self.assertNotIn('bridge_rig', inspect.getsource(direct))

    def test_no_legacy_controller_or_oracle_after_calibration(self):
        words = np.zeros(core.HORIZON,dtype=np.int64)
        path = np.zeros((core.HORIZON+1,4),dtype=np.int64)
        observed = run.measure(words,path)
        with patch.object(core,'feedback',side_effect=AssertionError), \
             patch.object(run.bridge_rig,'plant',side_effect=AssertionError):
            score = link_direct_score.Score(words,path,observed,backups=2)
            atlas = direct.Atlas(bench,score.ref,bins=8)
            brain = direct.Controller(score,atlas)
            self.assertFalse(any(callable(x) for x in vars(atlas).values()))
            action = brain.command(path[:1],0)
            self.assertIn(int(action[0]),core.MENU)
            future = brain.forecast(path[:1],action,0)
            self.assertEqual(future.dtype,np.int64)
            self.assertEqual(future.shape,(1,4))


if __name__ == '__main__':
    unittest.main()
