"""Independent dense checks of the packed warning search on small streams."""
from fractions import Fraction
import unittest

import numpy as np

from warning_discover import contexts, discover, strength, tables, windows


def unpack(value, shape):
    """Read the stream in row-major order, excluding trailing byte padding."""
    size = int(np.prod(shape))
    width = (size+7)//8*8
    return np.array([(value >> (width-i-1)) & 1 for i in range(size)]).reshape(shape)


def dense_labels(chosen, bits, check):
    valid = np.zeros_like(bits, dtype=bool)
    bad = np.zeros_like(valid)
    for i, t in np.ndindex(bits.shape):
        # The earliest of twenty flags needs two older observations.
        # The fourth future prediction must mature before the last round ends.
        if t-21 < 96 or t+4+16 >= bits.shape[1]:
            continue
        valid[i, t] = len(set(chosen[i, t-21:t+5])) == 1
        errors = bits[i, t+1:t+5] != check[i, t+1:t+5]
        bad[i, t] = valid[i, t] and errors.sum() >= 2
    return valid, bad


class WarningDiscoveryTests(unittest.TestCase):
    def test_enumerates_all_essential_boolean_functions(self):
        for arity, count in [(1, 2), (2, 10), (3, 218)]:
            expected = []
            for code in range(1 << (2**arity)):
                values = np.array(list(format(code, f'0{2**arity}b')), dtype=int)
                cube = values.reshape((2,)*arity)
                if all(np.diff(cube, axis=i).any() for i in range(arity)):
                    expected.append(code)
            self.assertEqual(len(expected), count)
            self.assertEqual(list(tables(arity)), expected)

    def test_nonbyte_aligned_lags_switches_and_event_windows(self):
        rng = np.random.default_rng(8011)
        p, bits, check = rng.integers(2, size=(3, 3, 233), dtype=np.int8)
        chosen = np.zeros_like(bits)
        chosen[0, 149:186] = 2
        chosen[1, 107:110] = 1
        chosen[1, 164] = 2
        # Repeated matches, one short interruption, then two interruptions.
        bits[2] = p[2]
        bits[2, [129, 161, 162]] ^= 1
        all_rows, cols, valid, bad = contexts(p, chosen, bits, check)
        mask, failures = dense_labels(chosen, bits, check)
        self.assertEqual(all_rows.bit_count(), bits.size)
        self.assertEqual(valid.bit_count(), mask.sum())
        np.testing.assert_array_equal(unpack(valid, p.shape), mask)
        np.testing.assert_array_equal(unpack(bad, p.shape), failures)
        for key, col in enumerate(cols):
            lag = key//2
            src = bits if key % 2 else p
            np.testing.assert_array_equal(unpack(col, p.shape)[:, lag:], src[:, :233-lag])

        cases = [(all_rows ^ (cols[0] ^ cols[1]), p == bits),
                 (cols[1] ^ cols[2] ^ cols[4],
                  bits ^ np.roll(p, 1, axis=1) ^ np.roll(p, 2, axis=1))]
        for flags, dense in cases:
            found = list(windows(flags, valid, all_rows))
            self.assertEqual([(k, m) for k, m, _ in found],
                             [(k, m) for k in (8, 12, 16, 20) for m in (0, 1)])
            for k, m, event in found:
                expected = np.zeros_like(mask)
                for i, t in zip(*np.where(mask)):
                    expected[i, t] = dense[i, t-k+1:t+1].sum() >= k-m
                self.assertEqual(event.bit_count(), expected.sum())
                np.testing.assert_array_equal(unpack(event, p.shape), expected)

    def test_exact_time_boundaries_and_unreleased_checks(self):
        # Only t=117 can have a full post-warmup history and four released checks.
        x = np.zeros((7, 138), np.int8)
        chosen, check = x.copy(), x.copy()
        for row, j in enumerate([95, 96, 117, 121, 122]):
            chosen[row, j] = 1
        check[:, [118, 121]] = 1
        check[5:, 121] = 0
        check[5, 117] = 1  # current error is excluded
        check[6, 122] = 1  # the first unreleased error is excluded
        _, _, valid, bad = contexts(x, chosen, x, check)
        self.assertEqual(valid.bit_count(), 4)
        self.assertEqual(bad.bit_count(), 2)
        np.testing.assert_array_equal(unpack(valid, x.shape)[:, 117], [1, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(unpack(bad, x.shape)[:, 117], [1, 0, 0, 0, 1, 0, 0])
        with self.assertRaises(ValueError):
            contexts(*[x[:, :-1]]*4)
        with self.assertRaises(ValueError):
            contexts(x, chosen, x[:, :-1], check)

    def test_score_counts_false_alarms_and_rejects_nonpositive_associations(self):
        # Rows ordered as true positives, false negatives, false positives,
        # true negatives. Use the contingency table determinant independently.
        for tp, fn, fp, tn in [(58, 22, 6, 114), (58, 22, 24, 96), (84, 0, 0, 116)]:
            n = tp+fn+fp+tn
            event = (1 << tp)-1 | (((1 << fp)-1) << (tp+fn))
            bad = (1 << (tp+fn))-1
            score, count, hits = strength(event, bad, n, tp+fn)
            self.assertEqual((hits, count-hits), (tp, fp))
            expected = Fraction((tp*tn-fp*fn)**2, (tp+fp)*(tn+fn))
            self.assertEqual(score, expected)
        for support in (0, 63, 200):  # too rare or ubiquitous
            self.assertIsNone(strength((1 << support)-1, 2**80-1, 200, 80))
        self.assertIsNone(strength(2**100-1, (2**100-1) << 50, 200, 100))
        self.assertIsNone(strength(2**100-1, (2**100-1) << 51, 200, 100))

    def test_search_discovers_hidden_parity_without_named_gate(self):
        rng = np.random.default_rng(325)
        p = rng.integers(2, size=(4, 201), dtype=np.int8)
        bits = p ^ np.roll(p, 1, axis=1)
        bits[:2] ^= 1
        check = bits.copy()
        check[2:] ^= 1
        result = discover(p, np.zeros_like(bits), bits, check)
        self.assertEqual((result['programs'], result['candidates']), (4522, 36176))
        self.assertEqual((result['eligible'], result['failures']), (256, 128))
        self.assertEqual(len(result['rules']), 1)
        rule = result['rules'][0]
        self.assertEqual((rule['triggered'], rule['failures']), (128, 128))
        self.assertEqual(rule['keys'], [0, 1, 2])
        self.assertEqual(rule['table'], 105)  # 000, 011, 101, 110


if __name__ == '__main__':
    unittest.main()
