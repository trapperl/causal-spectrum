"""Check packet composition and one-board discrimination on real observations."""
from itertools import combinations
from unittest import TestCase

import numpy as np

import read130
import spectrum
import spectrum_columns as columns
import spectrum_demo as demo


def packet(mask):
    source = spectrum.World()
    y, x = np.indices((24, 24))
    horizontal = (3*x + 7*y) % 11 < 5
    demo._learn(source, np.stack((horizontal, horizontal ^ mask), axis=-1))
    return source.export_rule()


class ColumnTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7403)
        cls.a, cls.b, cls.horizontal = rng.integers(2, size=(3, 24, 24), dtype='u1').astype(bool)
        cls.packets = packet(cls.a), packet(cls.b)

    def setUp(self):
        self.lib = columns.Library()
        self.known = np.zeros(spectrum.SHAPE, bool)
        self.known[..., 0] = True
        self.values = np.zeros_like(self.known)
        self.values[..., 0] = self.horizontal

    def test_real_five_boards_and_withdrawal(self):
        # Each target column comes from a different origin and shift.
        relation = np.column_stack([np.roll((self.a, self.b)[j % 2][:, j], 6*((j//2) % 4))
                                    for j in range(24)])
        actual = np.stack((self.horizontal, self.horizontal ^ relation), axis=-1)
        book = spectrum.Memory()
        target = book.world('deployment')
        for _ in range(4):
            cmd, board = target.next_probe()
            self.assertEqual(cmd, 0)
            target.observe(cmd, board, demo._replay(actual, board, (cmd,))[0])
        for p in self.packets:
            self.lib.add(p)
        board = self.lib.propose(*target.observations())
        self.assertTrue(read130.legal(board.T).all())
        self.assertEqual(target.observe(1, board, demo._replay(actual, board, (1,))[0]), 144)
        raw = book.dumps()
        links, counts = self.lib.infer(*target.observations())
        np.testing.assert_array_equal(counts, np.ones(24, int))
        np.testing.assert_array_equal(links, actual)
        with self.assertRaises(spectrum.NeedObservation):
            target.export_rule()
        self.lib.discard(self.packets[0])
        _, counts = self.lib.infer(*target.observations())
        np.testing.assert_array_equal(counts, np.arange(24) % 2)
        self.assertEqual(book.dumps(), raw)
        restored = spectrum.Memory.loads(raw).world('deployment')
        self.lib.add(self.packets[0])
        np.testing.assert_array_equal(self.lib.infer(*restored.observations())[0], actual)

    def test_probe_optimum_independent_enumeration(self):
        for p in self.packets:
            self.lib.add(p)
        answer = self.lib.propose(self.known, self.values)
        # Enumerate six-subsets directly, independently of the packed scorer.
        all_sets = np.array(list(combinations(range(24), 6)), dtype=int)
        sets = all_sets[(np.diff(all_sets, axis=1) >= 2).all(1)
                        & (all_sets[:, -1]-all_sets[:, 0] < 23)]
        self.assertEqual(len(sets), 24752)
        patterns = [np.roll(mask[:, 3], shift) for mask in (self.a, self.b)
                    for shift in (0, 6, 12, 18)]
        distances = np.stack([(a[sets] != b[sets]).sum(axis=1)
                              for a, b in combinations(patterns, 2)])
        score = zip(distances.min(0), (distances > 0).sum(0), distances.sum(0))
        best = max(enumerate(score), key=lambda t: t[1])[0]
        np.testing.assert_array_equal(np.flatnonzero(answer[:, 3]), sets[best])

    def test_no_candidates_and_direct_evidence(self):
        self.known[1, :, 1] = True
        self.values[1, :, 1] = ~self.horizontal[1]
        expected = self.horizontal.copy()
        expected[1] ^= True
        for use_packet in (False, True):
            if use_packet:
                self.lib.add(packet(np.zeros((24, 24), bool)))
            links, counts = self.lib.infer(self.known, self.values)
            self.assertFalse(counts.any())
            np.testing.assert_array_equal(links[..., 1], expected)
            np.testing.assert_array_equal(links[self.known], self.values[self.known])
            self.assertFalse(np.shares_memory(links, self.values))

    def test_deduplicate_rotations_and_preserve_local_evidence(self):
        mask = np.zeros((24, 24), bool)
        mask[0, 0] = True
        mask[::12, 1] = True
        selector = np.arange(24) < 2
        self.lib.add_columns(mask, selector)
        self.lib.add_columns(np.roll(mask, 6, axis=0), selector)
        p = packet(mask)
        self.lib.add(p)
        self.lib.add(p)
        _, counts = self.lib.infer(self.known, self.values)
        np.testing.assert_array_equal(counts, [4, 2]+[1]*22)
        self.lib.discard(p)
        mask[:] = False
        _, counts = self.lib.infer(self.known, self.values)
        np.testing.assert_array_equal(counts, [4, 2]+[0]*22)

    def test_ties_disagreement_and_unknown_values(self):
        self.known[:3, :, 1] = True
        self.values[:3, :, 1] = ~self.horizontal[:3]
        self.values[2, :, 1] = self.horizontal[2]
        # Neither all-equal nor all-opposite matches all three direct readings.
        packets = [packet(np.full((24, 24), v, bool)) for v in (False, True)]
        for order in (packets, packets[::-1]):
            library = columns.Library()
            for p in order:
                library.add(p)
            links, counts = library.infer(self.known, self.values)
            self.assertFalse(counts.any())
            np.testing.assert_array_equal(links[3:, :, 1], ~self.horizontal[3:])
            horizontal_only = self.known.copy()
            horizontal_only[..., 1] = False
            ambiguous, counts = library.infer(horizontal_only, self.values)
            self.assertTrue((counts == 2).all())
            np.testing.assert_array_equal(ambiguous[..., 1], self.horizontal)
            self.values[~self.known] ^= True

    def test_large_candidate_bank_and_validation(self):
        rng = np.random.default_rng(121)
        selected = np.arange(24) == 3
        for _ in range(5):
            mask = rng.integers(2, size=(24, 24), dtype='u1').astype(bool)
            self.lib.add_columns(mask, selected)
        self.assertEqual(self.lib.infer(self.known, self.values)[1][3], 20)
        board = self.lib.propose(self.known, self.values)
        self.assertTrue(read130.legal(board.T).all())
        self.assertEqual(len(set(np.flatnonzero(board[:, 3]) % 2)), 1)
        for p in (b'invalid', self.packets[0][:-1], spectrum._seal(spectrum.RULE, b'x')):
            with self.assertRaises(ValueError):
                self.lib.add(p)
        with self.assertRaises(ValueError):
            self.lib.add_columns(mask, selected[:3])
        with self.assertRaises(ValueError):
            self.lib.infer(self.known.astype(float), self.values)
        self.known[0, 0, 0] = False
        with self.assertRaises(spectrum.NeedObservation):
            self.lib.propose(self.known, self.values)
        self.known[0, 0] = True
        with self.assertRaises(ValueError):
            self.lib.propose(self.known, self.values)
