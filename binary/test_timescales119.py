"""Check the paired horizon diagnostic and plot independently of the score."""
from unittest import TestCase
from xml.etree import ElementTree

import numpy as np

import plot119
import timescales119 as t


class Horizons(TestCase):
    def test_all_scales_conserve_grain_count(self):
        rows = t.study.patches._scenes(15400119, 119103, 3) == 1
        for k in t.SCALES:
            count = t._pool(rows, k).sum((-1, -2))*k*k
            np.testing.assert_allclose(count, rows.sum((-1, -2)))

    def test_paired_suffix_interventions(self):
        _, truth, target = t.study._setting(15400119, 'paired')
        start = t.study.patches._scenes(15400119, 119103, 1)[0]
        suffixes = np.array([[0]*63, [1]*63, [0, 1]*31+[0]])
        actual = t._outcomes(start, truth, target, suffixes)
        for b in (0, 1):
            for i, row in enumerate(suffixes):
                x = start
                for h, cmd in enumerate([b, *row], start=1):
                    x = t.study.world.step(x, target, truth[cmd])
                    if h in t.HORIZONS:
                        np.testing.assert_array_equal(x, actual[t.HORIZONS.index(h), b, i])

    def test_tied_identical_predictions_have_half_credit(self):
        start = np.zeros((48, 48), 'u1')
        start[0, 1] = 1
        outcome = np.broadcast_to(start, (1, 2, 3, 48, 48))
        r = t._metrics(outcome[:, :, 0], outcome, start, 4)
        self.assertEqual(r['choice'], [.5])
        self.assertEqual(r['tied'], [1.])
        self.assertEqual(r['mse'], [0.])

    def test_render_validates_all_curves(self):
        record = dict(horizons=list(t.HORIZONS),
                      summary=[dict(scale=k, choice=[.8]*8) for k in t.SCALES])
        svg = ElementTree.fromstring(plot119.render(record))
        self.assertEqual(len(svg.findall('.//{*}polyline')), 3)
        record['summary'][0]['choice'][2] = 1.01
        with self.assertRaises(ValueError):
            plot119.render(record)
