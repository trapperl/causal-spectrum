import json
import unittest
from types import SimpleNamespace

import numpy as np

from .curve import series


class CurveTest(unittest.TestCase):
    def setUp(self):
        self.job = SimpleNamespace(m={}, private={}, save=lambda boundary: None)
        self.steps = [(1, i) for i in range(1, 6)]
        self.calls = []

    def oracle(self, n, k, kind, mode):
        self.calls.append((n, k, kind, mode))
        veto = np.zeros(11, dtype=bool)
        if kind == "mlp" and mode in ("fold", "padded"):
            if k == 3:
                veto[[4, 10]] = True
            if k == 2 and self.calls.count((n, k, kind, mode)) > 1:
                veto[5] = True
        return dict(prefixes=len(veto), tv_vetoes=int(veto.sum())), veto

    def test_revoke_and_never_select_later_clean_cut(self):
        self.assertEqual(series(self.job, self.steps, self.oracle), 0)
        self.assertEqual(self.job.private["witnesses"], [4, 5, 10])
        self.assertEqual(self.job.m["revoked_steps"], 1)
        self.assertEqual(self.job.m["replayed_steps"], 2)
        self.assertEqual(self.job.m["first_veto"], 2)
        self.assertEqual(len(self.calls), 28)
        self.assertEqual(self.job.private["frozen"], 0)
        self.assertNotIn("witness_masks", json.dumps(self.job.m))
        self.assertEqual([r["role"] for r in self.job.m["curve"]][:6],
                         ["proposal"]*4 + ["replay"]*2)

    def test_pause_at_conflict(self):
        def pause(boundary):
            if len(self.calls) == 3:
                raise InterruptedError
        self.job.save = pause
        with self.assertRaises(InterruptedError):
            series(self.job, self.steps, self.oracle)
        self.job.save = lambda boundary: None
        self.assertEqual(series(self.job, self.steps, self.oracle), 0)
        self.assertEqual(len(self.calls), 28)

    def test_first_rejected_and_all_accepted(self):
        self.assertEqual(series(self.job, self.steps[2:], self.oracle), -1)
        self.assertEqual(self.job.m["replayed_steps"], 0)
        self.job.m, self.job.private, self.calls = {}, {}, []
        self.assertEqual(series(self.job, self.steps[:2], self.oracle), 1)
        self.assertEqual(self.job.m["stop"], "end_of_schedule")
