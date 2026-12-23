"""Check interpretation, out-of-range measurements and state-only controls."""
import unittest

import numpy as np

import pend_discover as local
import pend_gravity as g
from glide_scene import stream


BASE = 6400300


class GravityTests(unittest.TestCase):
    def test_recover_from_exact_local_map(self):
        params = local.draw(BASE, 16)
        values = np.linspace(3., 14., 16)
        x = np.eye(5, dtype=complex)*1.e-16j
        matrices = []
        for scale in (1., .7):
            out = local.step(params[:, None], local.LENGTHS, x[:, :4], x[:, 4],
                             gravity=scale*values[:, None])
            m = (out.imag/1.e-16).transpose(0, 2, 1)
            np.testing.assert_allclose(g.mechanical(m), scale*values, rtol=1.e-12)
            matrices.append(m)
        np.testing.assert_allclose(g.ratio(g.response(matrices[1]), g.response(matrices[0])), .7)

    def test_readout_reproducible_without_labels(self):
        trace = {}
        scores, model = g.experiment(BASE, 16, lambda: None, trace)
        original = np.array(trace['original'])
        shifted = np.array(trace['shifted'])
        self.assertEqual(len(trace['test']), 16)
        self.assertEqual(sum(v < 6 for v in trace['test']), 8)
        self.assertEqual(sum(v > 11 for v in trace['test']), 8)
        self.assertEqual(scores['gravity_shift']['fixed']['correct'], 0)
        np.testing.assert_allclose(g.mechanical(shifted), trace['absolute']['mechanical'])
        np.testing.assert_allclose(g.response(shifted)/g.response(original),
                                   trace['relative']['response'])
        pred = shifted.reshape(16, -1)@model['slope']+model['intercept']
        np.testing.assert_allclose(pred, trace['absolute']['calibrated'])
        for k in scores:
            self.assertEqual(set(scores[k]), set(g.GROUPS['052'][k]))
            for v in scores[k].values():
                self.assertEqual(v['n'], 8 if k in ('gravity_low', 'gravity_high') else 16)

    def test_singular_input_is_not_a_hit(self):
        x = np.zeros((16, 4, 5))
        np.testing.assert_array_equal(g.mechanical(x), np.zeros(16))
        np.testing.assert_array_equal(g.ratio(g.response(x), g.response(x)), np.zeros(16))

    def test_measurements_only(self):
        inputs = g.observations(local.draw(BASE, 16), np.full(16, 9.81), stream(BASE, 52408))
        self.assertEqual([v.shape for v in inputs], [(16, 256, 5, 4), (16, 256, 4)])
        np.testing.assert_array_equal(local.fit_transition(*inputs)[:1],
                                      local.fit_transition(*(v[:1] for v in inputs)))


if __name__ == '__main__':
    unittest.main()
