"""An exact calibration replay can be preferable to a marginal compact pass."""
from types import SimpleNamespace
import unittest

import numpy as np

from .curve import prefer_padded, series


def metrics(vetoes=0, drift=.01):
    return dict(tv_vetoes=vetoes, prefixes=4, net_saved_bytes=64,
                fit_tv_max=drift, fit_tv_mean=drift/2, fit_kl_mean_nats=drift**2,
                fit_top1_changes=0)


class LayoutChoice(unittest.TestCase):
    def test_no_compromise_on_confirmation_or_storage(self):
        slim = metrics()
        better = metrics(drift=.001)
        self.assertTrue(prefer_padded(slim, better))
        self.assertTrue(prefer_padded(metrics(1, 0.), better))
        self.assertFalse(prefer_padded(slim, slim))
        self.assertFalse(prefer_padded(better, slim))
        for key in ("fit_tv_mean", "fit_kl_mean_nats", "fit_top1_changes", "tv_vetoes"):
            self.assertFalse(prefer_padded(slim, better | {key: 1}))
        self.assertFalse(prefer_padded(slim, better | {"net_saved_bytes": 0}))
        self.assertFalse(prefer_padded(slim, slim | {"confirm_tv_max": 0.}))

    def test_replay_chosen_shape_and_revoke(self):
        job = SimpleNamespace(m={}, private={}, save=lambda boundary: None)
        calls = []

        def oracle(n, k, kind, mode):
            trial = (n, k, kind, mode)
            repeat = trial in calls
            calls.append(trial)
            broken = np.zeros(4, dtype=bool)
            if mode in ("fold", "padded") and (k == 8 or repeat):
                broken[2] = True
            return metrics(int(broken.sum()), 0. if mode == "padded" else .01), broken

        self.assertEqual(series(job, [(1, 1), (1, 8), (1, 32)], oracle), -1)
        self.assertEqual(job.m["first_veto"], 1)
        self.assertEqual(job.m["revoked_steps"], 1)
        self.assertEqual(job.private["witnesses"], [2])
        self.assertEqual(calls[4], (1, 1, "mlp", "padded"))
        self.assertIn((1, 1, "mlp", "padded_delete"), calls)
        self.assertEqual(job.m["sealed_layout"], "original")
        self.assertTrue(job.private["curve_complete"])
