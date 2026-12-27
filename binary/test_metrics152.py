"""Synthetic checks for 152's pre-registered development decision and diagnostics."""

from copy import deepcopy
from itertools import combinations
import json
import unittest

import numpy as np

from binary import metrics152 as study


def _copies(pages):
    return np.broadcast_to(pages, (2, 2, *pages.shape)).copy()


def _activity(counts, n=80):
    pages = np.zeros((10, n, 28, 28), np.uint8)
    repaired = _copies(pages)
    # All pages change at first. Only the specified counts retain eight dots.
    repaired[:, :, :, :, 0, :8] = 1
    for i, count in enumerate(counts):
        repaired[0, 1, i, count:, 0, 7] = 0
    return pages, repaired


def _known(animals=6, spoiled=5):
    clean = np.zeros((10, 40, 28, 28), np.uint8)
    damaged = clean.copy()
    damaged[:animals, 0, 0, 0] = 1
    fixed = _copies(clean)
    fixed[0, 1, -1, 0, 1, :spoiled] = 1
    return clean, damaged, fixed


class DevelopmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exactly 400 active pages, six animals at or above 40, six
        # improving on known damage with a pooled improvement of one dot.
        cls.counts = [80, 80, 40, 40, 40, 40, 20, 20, 20, 20]
        result = study.development(*_activity(cls.counts), *_known())
        cls.gate = json.loads(json.dumps(result, allow_nan=False))

    def test_exact_full_thresholds(self):
        gate = self.gate
        self.assertTrue(study.validate_gate(gate))
        self.assertIs(gate["passed"], True)
        self.assertEqual(gate["activity"]["changed_at_least_8"], 400)
        self.assertEqual(gate["activity"]["animals_at_half"], 6)
        self.assertEqual(gate["recovery"]["before_wrong"], 6)
        self.assertEqual(gate["recovery"]["after_wrong"], 5)
        self.assertEqual(gate["recovery"]["improved_animals"], 6)
        second = gate["drafts"]["totals"]["surrounding"]["pass2"]
        self.assertEqual((second["additions"], second["erasures"]), (6000, 0))
        self.assertEqual((second["step_additions"], second["step_erasures"]), (0, 400))
        self.assertEqual(second["reversals"], 400)

    def test_both_activity_criteria_and_only_surrounding_final(self):
        # Earlier and first-pass results always pass, and cannot rescue either failure.
        for counts in ([79, *self.counts[1:]], [80]*5+[1]*5):
            result = study.development(*_activity(counts), *_known())
            self.assertFalse(result["activity_passed"])
            self.assertTrue(result["recovery_passed"])
            self.assertFalse(result["passed"])
            self.assertFalse(study.validate_gate(result))

    def test_recovery_requires_strict_improvement_and_six_animals(self):
        for improved, spoiled in ((6, 6), (5, 0)):
            result = study.development(*_activity(self.counts), *_known(improved, spoiled))
            self.assertTrue(result["activity_passed"])
            self.assertFalse(result["recovery_passed"])
            self.assertFalse(result["passed"])
            self.assertFalse(study.validate_gate(result))

    def test_incomplete_tampered_and_smoke_never_open_the_full_gate(self):
        smoke = study.development(*_activity([4]*10, n=8), *_known())
        self.assertTrue(smoke["passed"])
        for bad in (smoke, None, {}, {"passed": True}, dict(self.gate, passed=1),
                    dict(self.gate, activity_passed=False)):
            self.assertFalse(study.validate_gate(bad))
        bad = deepcopy(self.gate)
        bad["damage"]["by_animal"]["bird"]["surrounding"]["pass2"]["wrong"] = 1
        self.assertFalse(study.validate_gate(bad))
        bad = deepcopy(self.gate)
        bad["drafts"]["totals"]["surrounding"]["pass2"]["changed_at_least_8"] = 399
        self.assertFalse(study.validate_gate(bad))
        bad = deepcopy(self.gate)
        bad["activity"]["by_animal"]["cat"] = 0
        self.assertFalse(study.validate_gate(bad))


class DiagnosticsTest(unittest.TestCase):
    def test_gap_lengths_orientations_and_intact_endpoints(self):
        x = np.zeros((10, 8, 28, 28), np.uint8)
        lines = [(0, 0, 0, 1, 1), (24, 27, 1, 0, 2), (23, 23, 1, 1, 3),
                 (0, 2, 1, -1, 1), (0, 0, 0, 1, 4)]
        for i, (r, c, dr, dc, length) in enumerate(lines):
            x[0, i, r, c] = x[0, i, r+(length+1)*dr, c+(length+1)*dc] = 1
        x[0, 5, 3, (0, 2, 4)] = 1  # Two runs on the same page.
        x[0, 6, 0, (0, 26)] = 1  # No wrap.
        x[0, 7, (0, 1), (1, 0)] = 1  # A diagonal neighbor prevents isolation.
        repaired = _copies(x)
        for i, (r, c, dr, dc, length) in enumerate(lines):
            for j in range(1, length+1):
                repaired[0, :, 0, i, r+j*dr, c+j*dc] = 1
        repaired[0, :, 0, 5, 3, :5] = 1
        repaired[0, 1, 0, 0, 0, 0] = 0  # Erase an endpoint.
        repaired[0, 1, 0, 2, 25, 25] = 0  # Reopen a gap.
        repaired[0, 1, 0, 7] = 0
        data = study.inspect_drafts(x, repaired)
        bird = data["by_animal"]["bird"]
        self.assertEqual(bird["draft"]["gaps"], 6)
        self.assertEqual(bird["draft"]["isolated"], 15)
        first, second = (bird["surrounding"][step] for step in study.PASSES)
        self.assertEqual((first["closed_gaps"], first["pages_closing_gaps"]), (6, 5))
        self.assertEqual((second["closed_gaps"], second["pages_closing_gaps"]), (4, 3))
        self.assertEqual(second["isolated_removed"], 1)
        self.assertEqual(second["share_closing_gaps"], 3/8)
        self.assertEqual(data["totals"]["surrounding"]["pass2"]["share_closing_gaps"], 3/80)
        self.assertEqual(data["totals"]["earlier"]["pass2"]["closed_gaps"], 0)

    def test_hamming_unique_grids_and_collapse(self):
        x = np.zeros((10, 3, 28, 28), np.uint8)
        x[0, 0, 0, :3] = 1
        x[0, 1, :2, 1] = 1
        x[1] = 1
        copies = _copies(x)
        copies[0, 1] = 0
        data = study.inspect_drafts(x, copies)
        totals = data["totals"]
        expected = [int((a != b).sum()) for pages in x for a, b in combinations(pages, 2)]
        self.assertEqual(totals["draft"]["mean_pairwise_hamming"], sum(expected)/len(expected))
        self.assertEqual(totals["draft"]["within_animal_pairs"], 30)
        self.assertEqual(totals["draft"]["unique_grids"], 4)
        self.assertEqual((totals["draft"]["blank"], totals["draft"]["full"]), (25, 3))
        bird = data["by_animal"]["bird"]["draft"]
        self.assertEqual((bird["horizontal_pairs"], bird["vertical_pairs"]), (2, 1))
        self.assertEqual(totals["surrounding"]["pass2"]["blank"], 30)
        self.assertEqual(totals["surrounding"]["pass2"]["mean_pairwise_hamming"], 0)
        self.assertEqual(totals["earlier"]["pass2"]["unchanged_drawings"], 30)

    def test_known_damage_measured_against_original_corruption(self):
        clean = np.zeros((10, 1, 28, 28), np.uint8)
        clean[0, 0, 1, :3] = 1
        damaged = clean.copy()
        damaged[0, 0, 1, :2] = 0
        damaged[0, 0, 3, :2] = 1
        fixed = _copies(clean)
        fixed[0, 1, 0, 0, 1, 2] = 0
        fixed[0, 1, 0, 0, 3, 0] = 1
        row = study.development(*_activity([0]*10, n=1), clean, damaged, fixed)["damage"]["totals"]
        self.assertEqual(row["before_wrong"], 4)
        self.assertEqual(row["surrounding"]["pass1"]["net_fixed"], 4)
        self.assertEqual(row["surrounding"]["pass2"],
                         dict(recovered_missing=2, removed_stray=1, new_errors=1, wrong=2, net_fixed=2))

    def test_malformed_batches(self):
        pages = np.zeros((10, 2, 28, 28), np.uint8)
        for bad in (pages[:9], pages[:, :0], pages[..., :27], pages.astype(float), pages+2):
            with self.assertRaises(ValueError):
                study.inspect_drafts(bad, _copies(bad))
        with self.assertRaises(ValueError):
            study.inspect_drafts(pages, _copies(pages)[:, :1])
        with self.assertRaises(ValueError):
            study.development(pages, _copies(pages), pages[:9], pages, _copies(pages))


if __name__ == "__main__":
    unittest.main()
