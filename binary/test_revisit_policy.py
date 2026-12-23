"""Cross-check causal access and every decision against an exact scalar replay."""
from fractions import Fraction
import unittest

import numpy as np

from revisit_policy import DELAY, RECENT, WARM, run


def reference(primary, feedback, reports, plan, delay):
    """Recount the relevant past events from scratch. Never read an unchosen report."""
    choices, outputs = [], []
    width, weight = (0, 0) if isinstance(plan, str) else plan
    for t, signal in enumerate(primary):
        if t < 96 or plan == 'cycle':
            choice = t % 3
        elif t > 96 and plan == 'frozen':
            choice = choices[96]
        else:
            # Observations dated t-delay are released before the current choice.
            end = t-delay+1
            start = max(0, end-width) if width else 0
            scores = []
            for source in range(3):
                mature = [i for i in range(start, end) if choices[i] == source]
                seen = [i for i in range(t-12, t) if choices[i] == source]
                hits = sum(outputs[i] == feedback[i] for i in mature)
                shared = sum(outputs[i] == primary[i] for i in seen)
                reliability = Fraction(hits+3, len(mature)+4)
                agreement = Fraction(shared+1, len(seen)+2)
                scores.append(reliability - Fraction(weight, 4)*agreement)
            choice = scores.index(max(scores))
        choices.append(choice)
        outputs.append(reports[t][choice])
    return choices, outputs


def replay(primary, feedback, reports, plans, delay=16):
    def ask(t, worlds, ids):
        return reports[worlds, t, ids]
    return run(primary, feedback, ask, plans, delay=delay)


class SourceSelectionTests(unittest.TestCase):
    def test_fraction_replay_across_all_expiry_boundaries(self):
        rng = np.random.default_rng(89193)
        primary, feedback = rng.integers(2, size=(2, 2, 487), dtype=np.int8)
        reports = rng.integers(2, size=(2, 487, 3), dtype=np.int8)
        plans = [(48, -2), (144, 1), (432, 4), (0, 0), (0, 2), 'frozen', 'cycle']
        chosen, output = replay(primary, feedback, reports, plans)
        self.assertEqual(chosen.shape, (len(plans), 2, 487))
        self.assertEqual(output.shape, chosen.shape)
        for p, plan in enumerate(plans):
            for w in range(2):
                picks, bits = reference(primary[w].tolist(), feedback[w].tolist(),
                                        reports[w].tolist(), plan, delay=16)
                np.testing.assert_array_equal(chosen[p, w], picks)
                np.testing.assert_array_equal(output[p, w], bits)

    def test_warmup_and_exact_feedback_release(self):
        self.assertEqual((DELAY, WARM, RECENT), (16, 96, 12))
        primary = np.zeros((1, 224), np.int8)
        reports = np.zeros((1, 224, 3), np.int8)
        plans = [(0, 0), 'frozen', 'cycle']
        baseline, _ = replay(primary, primary, reports, plans)
        changed = primary.copy()
        changed[:, 81] = 1
        picks, _ = replay(primary, changed, reports, plans)
        cycle = np.arange(224) % 3
        np.testing.assert_array_equal(picks[:, 0, :96], np.tile(cycle[:96], (3, 1)))
        np.testing.assert_array_equal(picks[2, 0], cycle)
        # Up to and including 96, each source has 27 equally good checks or fewer.
        np.testing.assert_array_equal(picks[:, :, :97], baseline[:, :, :97])
        self.assertEqual((baseline[0, 0, 97], picks[0, 0, 97]), (0, 1))
        np.testing.assert_array_equal(picks[1, 0, 96:], 0)

    def test_no_unreleased_feedback_or_current_reading(self):
        rng = np.random.default_rng(89204)
        primary, feedback = rng.integers(2, size=(2, 3, 240), dtype=np.int8)
        reports = rng.integers(2, size=(3, 240, 3), dtype=np.int8)
        plans = [(48, -2), (0, 4), (144, 0), 'frozen']
        chosen, output = replay(primary, feedback, reports, plans)
        for start in (0, 130):
            # At a hidden change the first 16 choices cannot use any new checks.
            changed = feedback.copy()
            changed[:, start:] ^= 1
            altered = replay(primary, changed, reports, plans)
            for old, new in zip((chosen, output), altered):
                np.testing.assert_array_equal(old[:, :, :start+16], new[:, :, :start+16])
        t = 158
        primary[:, t:] ^= 1
        reports[:, t:] ^= 1
        later, bits = replay(primary, feedback, reports, plans)
        np.testing.assert_array_equal(chosen[:, :, :t+1], later[:, :, :t+1])
        np.testing.assert_array_equal(output[:, :, :t], bits[:, :, :t])
        np.testing.assert_array_equal(output[:, :, t], bits[:, :, t] ^ 1)

    def test_one_requested_source_per_world_and_no_other_bits(self):
        rng = np.random.default_rng(89205)
        primary, feedback = rng.integers(2, size=(2, 3, 240), dtype=np.int8)
        reports = rng.integers(2, size=(3, 240, 3), dtype=np.int8)
        for plan in ((48, 2), (0, -2), 'frozen'):
            picks, bits = replay(primary, feedback, reports, [plan])
            other = np.arange(3) != picks[0, :, :, None]
            changed = reports ^ other
            calls = []

            def ask(t, worlds, ids):
                self.assertEqual(t, len(calls))
                self.assertEqual(worlds.tolist(), [0, 1, 2])
                self.assertEqual(ids.tolist(), picks[0, :, t].tolist())
                calls.append(t)
                return changed[worlds, t, ids]

            after, outputs = run(primary, feedback, ask, [plan])
            self.assertEqual(len(calls), primary.shape[1])
            np.testing.assert_array_equal(after, picks)
            np.testing.assert_array_equal(outputs, bits)


if __name__ == '__main__':
    unittest.main()
