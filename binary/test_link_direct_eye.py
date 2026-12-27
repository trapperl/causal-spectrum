"""Camera calibration and replay on the project's original RGB renderer."""
import ast
import inspect
import unittest

import numpy as np

import av_camera
import link_direct_eye as eye
from link_spectrum import TICK, markers, wrap


def _render(ticks):
    # The external instrument takes radians, the fitted observer takes RGB.
    return av_camera.frame(ticks * (2*np.pi/TICK))


def _joints(ticks):
    return wrap(np.column_stack((ticks[:, 0], ticks[:, 1]-ticks[:, 0])))


class DirectEye(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.view = eye.fit_stream(_render)

    def test_grid_and_circle(self):
        report = self.view.audit()
        self.assertEqual(report['frames'], 16384)
        self.assertEqual([r['merged'] for r in report['readouts']], [0, 0])
        labels = eye.calibration_labels()
        for i in range(0, len(labels), 256):
            batch = labels[i:i+256]
            observed = self.view.observe(_render(batch))
            np.testing.assert_array_equal(observed, _joints(batch))

    def test_fresh_angles(self):
        fresh = np.random.default_rng(9863).integers(0, TICK, (4096, 2))
        pred = self.view.observe(_render(fresh))
        self.assertEqual(pred.dtype, np.dtype('int64'))
        err = np.sort(abs(wrap(pred - _joints(fresh))), axis=0)
        self.assertTrue(np.all(err[2048] <= [24, 64]))
        self.assertTrue(np.all(err[-1] <= [96, 384]))

    def test_cyclic_midpoints(self):
        views = []

        def instrument(labels):
            views.append(len(labels))
            return _render(labels)

        sparse = eye.synthesized(instrument)
        report = sparse.audit()
        self.assertEqual(views, [512])
        self.assertEqual(report['frames'], 512)
        self.assertEqual(report['synthesized_per_link'], 15872)
        self.assertEqual(report['lookup_entries_per_link'], 16384)
        self.assertEqual(report['lookup_merges'], [0, 0])
        for measured, dense in zip(sparse.measured.readouts, sparse.readouts):
            self.assertEqual(measured.audit['observations'], 512)
            np.testing.assert_array_equal(dense.xy[::32], measured.xy)
            # Check the wrap interval and every interior template against
            # independently computed exact rational mixtures.
            for j in range(1, 32):
                expected = (measured.xy*(32-j) +
                            np.roll(measured.xy, -1, axis=0)*j + 16)//32
                np.testing.assert_array_equal(dense.xy[j::32], expected)
        fresh = np.random.default_rng(9863).integers(0, TICK, (4096, 2))
        pred = sparse.observe(_render(fresh))
        err = np.sort(abs(wrap(pred - _joints(fresh))), axis=0)
        self.assertTrue(np.all(err[2048] <= [32, 64]))
        self.assertTrue(np.all(err[-1] <= [128, 384]))

    def test_exact_search_and_fallback(self):
        fresh = np.random.default_rng(801).integers(0, TICK, (128, 2))
        seen = markers(_render(fresh))
        for j, table in enumerate(self.view.readouts):
            xy = np.vstack([seen[:, j], [[0, 0], [4096*63, 4096*63]]])
            np.testing.assert_array_equal(table.nearest(xy), table._full(xy))

    def test_collisions_and_ties(self):
        table = eye._Readout(np.array([[8, 0], [10, 0], [10, 0]]),
                             np.array([100, 50, 150]))
        self.assertEqual(table.aliases, [(150, 50)])
        self.assertEqual(table.audit['merged'], 1)
        np.testing.assert_array_equal(table.nearest(np.array([[9, 0], [8, 0]])), [50, 100])

    def test_bad_calibration(self):
        labels = eye.calibration_labels(64)
        rgb = _render(labels)
        eye.View(rgb, labels)
        with self.assertRaises(ValueError):
            eye.View(rgb, labels.astype(float))
        with self.assertRaises(ValueError):
            eye.View(rgb, labels[:-1])
        labels[1] = labels[2]
        with self.assertRaises(ValueError):
            eye.View(rgb, labels)
        with self.assertRaises(ValueError):
            self.view.observe(np.zeros_like(rgb))

    def test_integer_arithmetic(self):
        for source in (eye, markers, wrap):
            for node in ast.walk(ast.parse(inspect.getsource(source))):
                self.assertNotIsInstance(node, ast.Div)
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, float)


if __name__ == '__main__':
    unittest.main()
