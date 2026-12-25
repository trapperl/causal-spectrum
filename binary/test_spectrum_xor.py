"""The compositional mechanism, independent of the saved scores."""
from unittest import TestCase

import numpy as np

import spectrum
import spectrum_columns as columns
import spectrum_demo as demo
import spectrum_share_check as check
import spectrum_xor as xor
import spectrum_xor_worlds as fixture


class Composite(TestCase):
    def test_product_and_cancellation(self):
        rng = np.random.default_rng(1753)
        a, b = rng.integers(2, size=(2, 24, 24)).astype(bool)
        # Explicit Boolean arrays, independent of the packed rotation code.
        truth = [np.roll(a, i, 0) ^ np.roll(b, j, 0) for i in columns.SHIFTS for j in columns.SHIFTS]
        expected = [set(int(x) for x in col) for col in np.array([columns._columns(t) for t in truth]).T]
        for bank in (xor.Bank([a, b], []), xor.Bank([b, a], []),
                     xor.Bank([a], truth[:3]), xor.Bank([], truth[:3])):
            self.assertEqual([set(map(int, col)) for col in bank.patterns], expected)
        # With two target orientations, swapping which of two offsets
        # produced them leaves a second consistent factor. Keep the two
        # measured orbits when the votes tie.
        ambiguous = xor.Bank([a], truth[:2])
        self.assertTrue(all(len(p) == 8 for p in ambiguous.patterns))
        expanded = xor.Bank([a], truth[:2], keep_ties=True)
        for correct, possible in zip(expected, expanded.patterns, strict=True):
            self.assertTrue(correct.issubset(set(map(int, possible))))
        # Repeating an orientation gives no additional information.
        repeated = xor.Bank([a], [np.roll(truth[0], i, 0) for i in columns.SHIFTS])
        self.assertTrue(all(len(p) == 4 for p in repeated.patterns))
        self.assertFalse(any(map(len, xor.Bank([], []).patterns)))
        with self.assertRaises(ValueError):
            xor.Bank([a, a, b], [])

    def test_learn_then_remove(self):
        seed = 120971
        a, b = xor.Station(), xor.Station()
        check._train(a, fixture.source(seed, 'a'))
        packet = check._train(b, fixture.source(seed, 'b'))
        a.offer(packet)
        task = next(t for t in fixture.targets(seed) if t.kind == 'mixed')
        result = a.calibrate(0, task.read, task.start, task.goal, allowance=5, reachable=True)
        self.assertTrue(result.accepted)
        self.assertEqual(result.used, 5)
        np.testing.assert_array_equal(result.snapshot.links, task.links)
        self.assertEqual(int(result.snapshot.measured.sum()), 720)
        with self.assertRaises(spectrum.NeedObservation):
            a.book.world('target-0').export_rule()
        raw = a.dumps()
        a = xor.Station.loads(raw)
        a.withdraw()
        old_map, counts = a.recall(0)
        self.assertFalse(counts.any())
        keep = old_map.measured
        np.testing.assert_array_equal(old_map.links[keep], task.links[keep])
        a.offer(packet)
        self.assertEqual(a.dumps(), raw)
        snapshot, counts = a.recall(0)
        self.assertTrue((counts == 1).all())
        commands = tuple(range(2))*16
        np.testing.assert_array_equal(snapshot.forecast(task.start, commands),
                                      demo._replay(task.links, task.start, commands))

    def test_conflict_uses_direct_evidence(self):
        seed = 120971
        a = xor.Station()
        check._train(a, fixture.source(seed, 'a'))
        a.offer(check._train(xor.Station(), fixture.source(seed, 'b')))
        task = next(t for t in fixture.targets(seed) if t.kind == 'unrelated')
        result = a.calibrate(0, task.read, task.start, task.goal, allowance=8, reachable=True)
        self.assertEqual(result.reason, 'conflict')
        self.assertEqual(result.used, 8)
        self.assertTrue(result.snapshot.measured.all())
        a.withdraw()
        np.testing.assert_array_equal(a.recall(0)[0].links, task.links)
