"""Synthetic coverage of one-group lookahead and paired training transforms."""
import threading
import unittest

import numpy as np

if __package__:
    from . import stream175 as stream
else:
    import stream175 as stream


class Tape:
    train_count = 32

    def __init__(self):
        self.reads = []
        self.threads = set()
        self.ready = threading.Event()

    def read(self, i):
        self.reads.append(i)
        self.threads.add(threading.get_ident())
        if i == 8:
            self.ready.set()
        return i


class Prefetch(unittest.TestCase):
    def test_order_overlap_and_early_exit(self):
        tape = Tape()
        requested = []

        def groups():
            for i in range(0, 32, 8):
                requested.append(i)
                yield np.arange(i, i+8)
        with stream.prefetch(tape, groups()) as it:
            records, decode_s, wait_s = next(it)
            self.assertEqual(records, list(range(8)))
            self.assertTrue(tape.ready.wait(timeout=2))
            self.assertEqual(requested, [0, 8])
            self.assertGreaterEqual(min(decode_s, wait_s), 0.)
        self.assertEqual(tape.reads, list(range(len(tape.reads))))
        self.assertLessEqual(len(tape.reads), 16)
        self.assertEqual(len(tape.threads), 1)
        self.assertNotIn(threading.get_ident(), tape.threads)
        self.assertEqual(list(it), [])

    def test_all_groups(self):
        tape = Tape()
        groups = [[7, 5, 3], [19, 0, 26], [12]]
        with stream.prefetch(tape, iter(groups)) as it:
            self.assertEqual([records for records, _, _ in it], groups)
        self.assertEqual(tape.reads, sum(groups, []))
        with stream.prefetch(tape, []) as it:
            self.assertEqual(list(it), [])

    def test_invalid_schedules_and_errors(self):
        tape = Tape()
        for group in ([], [1, -1], [1, 32], [2, 2], list(range(9)), [0.1], [True]):
            with stream.prefetch(tape, [group]) as it, self.assertRaises(RuntimeError):
                list(it)
        self.assertEqual(tape.reads, [])

        def failed(i):
            tape.reads.append(i)
            if i == 8:
                raise ValueError('synthetic failure')
            return i
        tape.read = failed
        with stream.prefetch(tape, [[0], [8, 9], [13]]) as it:
            self.assertEqual(next(it)[0], [0])
            with self.assertRaises(ValueError):
                next(it)
        self.assertEqual(tape.reads, [0, 8])


def inputs(n):
    # An identical horizontal ramp on every tick makes reflections easy to detect.
    frames = np.broadcast_to(np.linspace(-1., 1., 96, dtype=np.float32), (n, 16, 3, 96, 96))
    sounds = np.full((n, 16, 2000), .5, np.float32)
    words = np.zeros((n, 256), np.int64)
    return frames, sounds, words, np.full(n, 8, np.int64), frames[:, 0], sounds[:, 0]


class Augment(unittest.TestCase):
    def test_paired_transforms(self):
        args = inputs(8)
        x, a, t, h, y, b = stream.augment(args, -1, 16, 8, 0)
        for i in (0, 9, 15):
            np.testing.assert_array_equal(x[:, i], y)
            np.testing.assert_array_equal(a[:, i], b)
        self.assertEqual(len(np.unique(b[:, 0])), 8)
        self.assertTrue(np.all((b >= .425) & (b <= .575)))
        self.assertTrue(np.all(args[1] == .5))
        self.assertTrue(np.any(y[:, 0, 0, 0] > y[:, 0, 0, -1]))
        self.assertTrue(x.flags.c_contiguous and y.flags.c_contiguous)
        self.assertEqual((x.dtype, a.dtype), (np.float32, np.float32))
        np.testing.assert_array_equal(t, args[2])
        np.testing.assert_array_equal(h, args[3])
        # Future-only changes must have no effect on the transformed input.
        changed = args[:4] + (np.zeros_like(args[4]), np.zeros_like(args[5]))
        check = stream.augment(changed, -1, 16, 8, 0)
        np.testing.assert_array_equal(check[0], x)
        np.testing.assert_array_equal(check[1], a)
        self.assertFalse(check[4].any() or check[5].any())
        args[2][:, 65] = 77
        no_flip = stream.augment(args, -1, 16, 8, 0)
        self.assertTrue(np.all(no_flip[4][:, 0, 0, 0] < no_flip[4][:, 0, 0, -1]))
        np.testing.assert_array_equal(no_flip[1], a)
        self.assertFalse(np.array_equal(stream.augment(args, 0, 16, 8, 0)[1], a))

    def test_resume_and_batch_shape_invariance(self):
        for size in (16, 32):
            batch = inputs(size)
            batch[2][1::3, 0] = 1
            combined = stream.augment(batch, 4, 8, 8, 12)
            starts = size//8
            for j in range(starts):
                piece = tuple(a[j::starts] for a in batch)
                small = stream.augment(piece, 4, 8, 8, 12+j)
                for expected, actual in zip(combined, small):
                    np.testing.assert_array_equal(actual, expected[j::starts])
        with self.assertRaises(RuntimeError):
            stream.augment(inputs(8), 0, 0, 1, 0)


if __name__ == '__main__':
    unittest.main()
