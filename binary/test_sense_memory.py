"""Checks for causal binary memory, program ties and context-dependent use."""
from itertools import product
import json
import unittest

import numpy as np

import sense_memory as memory


def episodes(lengths):
    """All short tone/tap histories, with two extra unlabeled channels."""
    histories = [s for n in lengths for s in product((1, 2), repeat=n)]
    cases = list(product((0, 1), histories, histories))
    x = np.zeros((len(cases), 12, 5), dtype=np.uint8)
    y = np.empty((len(cases), 2), dtype=np.uint8)
    rng = np.random.default_rng(45)
    x[:, 2, 1] = rng.integers(1, 3, len(x))
    x[:, 7, 3] = rng.integers(1, 3, len(x))
    for i, (lane, tones, taps) in enumerate(cases):
        x[i, :len(tones), 0] = tones
        x[i, 5:5+len(taps), 2] = taps
        x[i, -1, 4] = lane + 1
        last, odd = tones[-1]-1, taps.count(2) % 2
        y[i] = (odd if lane else last, lane ^ last ^ odd)
    return x, y


class MemoryTests(unittest.TestCase):
    def test_all_sixteen_updates_and_silence(self):
        bank = [(0, i) for i in range(16)]
        for old, event in product((0, 1), (0, 1, 2)):
            state = np.full((1, 16), old, dtype=np.uint8)
            result = memory.update(state, [[[event]]], bank)
            expected = [old if event == 0 else (i >> (2*old + event-1)) & 1
                        for i in range(16)]
            np.testing.assert_array_equal(result, [expected])
            np.testing.assert_array_equal(state, np.full_like(state, old))

    def test_complement_orientation_and_unseen_silence(self):
        # Last symbol and its complement agree after correcting orientation.
        # With no symbols their common initial value breaks that equivalence.
        x = np.array([[[2]], [[1]]], dtype=np.uint8)
        m = memory.train(x, [[1], [0]], codes=(5, 10))
        self.assertEqual(len(m['groups']), 1)
        self.assertEqual({tuple(p) for p in m['groups'][0]}, {(0, 5, 0), (0, 10, 1)})
        np.testing.assert_array_equal(memory.predict(m, x), [[1], [0]])
        np.testing.assert_array_equal(memory.predict(m, [[[0]]]), [[-1]])

    def test_order_breaks_program_tie(self):
        # "Last one" and "ever one" agree on constant histories.
        m = memory.train([[[1], [1]], [[2], [2]]], [[0], [1]], codes=(10, 14))
        self.assertEqual(len(memory.programs(m)), 2)
        q = [[[1], [2]], [[2], [1]], [[2], [0]]]
        np.testing.assert_array_equal(memory.predict(m, q), [[1], [-1], [1]])

    def test_ignore_ambiguous_input_only_when_irrelevant(self):
        rows = list(product((0, 1), repeat=3))
        x = np.array([[[0, a+1, t+1], [v+1, a+1, t+1]] for v,a,t in rows])
        y = np.array([[t if v else a, v ^ a ^ t] for v,a,t in rows])
        m = memory.train(x, y, codes=(10, 14))
        # Audio is ambiguous. Only the second lane selects the clear tactile bit.
        q = [[[0, 2, 2], [1, 1, 2]], [[0, 2, 2], [2, 1, 2]]]
        np.testing.assert_array_equal(memory.predict(m, q), [[-1, -1], [1, -1]])

    def test_learn_anonymous_channels_and_longer_histories(self):
        x, y = episodes(range(1, 4))
        q, truth = episodes([4])
        m = memory.train(x, y)
        self.assertEqual({p[0] for p in memory.programs(m)}, {0, 2, 4})
        np.testing.assert_array_equal(memory.predict(m, q), truth)
        order = [2, 4, 3, 0, 1]
        shuffled = memory.train(x[:, :, order], y)
        np.testing.assert_array_equal(memory.predict(shuffled, q[:, :, order]), truth)

    def test_causal_restart_and_retention(self):
        x, y = episodes(range(1, 4))
        m = memory.train(x, y)
        # Paired rows have identical histories and opposite final lane cues.
        n = len(x)//2
        before = memory.remember(m, x[:, :-1])
        np.testing.assert_array_equal(before[:n], before[n:])
        restored = json.loads(json.dumps(m))
        state = np.array(json.loads(json.dumps(before.tolist())), dtype=np.uint8)
        padding = np.zeros((len(x), 43, x.shape[2]), dtype=np.uint8)
        held = memory.remember(restored, padding, state)
        np.testing.assert_array_equal(held, before)
        final = memory.remember(restored, x[:, -1:], held)
        np.testing.assert_array_equal(final, memory.remember(m, x))
        np.testing.assert_array_equal(memory.readout(restored, final), y)
        self.assertTrue(np.any(y[:n, 0] != y[n:, 0]))

    def test_malformed(self):
        m = memory.train([[[1]], [[2]]], [[0], [1]], codes=(10,))
        for bad in ([[[3]]], [[[-1]]], [[1]], [[[1.0]]], np.zeros((1, 0, 1), int)):
            with self.assertRaises(ValueError):
                memory.predict(m, bad)
        with self.assertRaises(ValueError):
            memory.predict(m, [[[2, 1]]])
        for bank in ([(-1, 10)], [(1, 10)], [(0, 16)], [(0, -1)]):
            with self.assertRaises(ValueError):
                memory.update(np.zeros((1, 1), int), [[[1]]], bank)
        with self.assertRaises(ValueError):
            memory.remember(m, [[[1]]], np.array([[2]]))
        with self.assertRaises(ValueError):
            memory.readout(m, np.zeros((1, 3), int))


if __name__ == '__main__':
    unittest.main()
