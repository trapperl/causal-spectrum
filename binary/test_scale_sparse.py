"""Compare sparse storage to dense 074 votes, including every output byte."""
import unittest

import numpy as np

import scale_sparse as sparse
import shared_tables as dense


GROUPS = [tuple(range(i)) for i in range(1, 7)]


def examples():
    rng = np.random.default_rng(15171077)
    x = rng.integers(8, size=(600, 6), dtype=np.uint8)
    x[0] = 255
    x[1:257] = 0
    y = rng.integers(256, size=len(x), dtype=np.uint8)
    y[0] = 255
    y[1:257] = np.arange(256, dtype=np.uint8)
    query = np.vstack([x[::9], x[:3], 255-x[:3], x[:5, ::-1]])[::-1]
    return x, y, query


def rounded():
    x = np.full((65537, 6), 255, dtype=np.uint8)
    y = np.zeros(len(x), dtype=np.uint8)
    y[0] = 255
    return x, y, np.vstack([x[:1], x[:1]-1])


class Sparse(unittest.TestCase):
    def test_dense_match_and_storage(self):
        x, y, q = examples()
        ref = dense.fit(x, y, GROUPS, 256, 256)
        model = sparse.fit(x, y)
        np.testing.assert_array_equal(model.scores(q), ref.scores(q))
        meta = model.describe()
        self.assertEqual(meta, sparse.fit(x[::-1], y[::-1]).describe())
        self.assertEqual(meta['rows'], ref.describe()['rows'])
        self.assertEqual(meta['entries'], sum(np.count_nonzero(v) for _, v in ref.tables))
        self.assertEqual(meta['parameter_bytes'], 2112 + 10*meta['entries'])
        self.assertLess(meta['parameter_bytes'], ref.describe()['parameter_bytes'])

    def test_rounding_after_support(self):
        x, y, q = rounded()
        model = sparse.fit(x, y)
        self.assertEqual(model.describe()['entries'], 6)
        votes = model.scores(q)
        np.testing.assert_array_equal(votes, dense.fit(x, y, GROUPS, 256, 256).scores(q))
        self.assertEqual(int(votes[0, 0]-votes[1, 0]), 63*(65536*65536//65539))
        self.assertTrue((votes[:, 255] == 1).all())

    def test_absent_prefix_and_batch_boundary(self):
        x = np.full((1, 6), 255, np.uint8)
        y = np.array([123], dtype=np.uint8)
        q = np.zeros((sparse.BATCH+1, 6), np.uint8)
        q[-1] = 255
        votes = sparse.fit(x, y).scores(q)
        self.assertEqual(votes.dtype, np.int64)
        self.assertTrue((votes[:-1, 123] == 65537).all())
        self.assertEqual(votes[-1, 123], 65537 + 63*(65536//3))
        self.assertTrue((votes[:, 255] == 1).all())

    def test_checks(self):
        x, y, q = examples()
        for a, b in ((x[:, :-1], y), (x.astype(float), y), (x, y[:-1]),
                     (x, y.astype(int)), (x[:0], y[:0])):
            with self.assertRaises(ValueError):
                sparse.fit(a, b)
        with self.assertRaises(ValueError):
            sparse.fit(x, y, device='unknown')
        with self.assertRaises(ValueError):
            sparse.fit(x, y).scores(q[:, :-1])

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        for x, y, q in (examples(), rounded()):
            cpu, gpu = sparse.fit(x, y), sparse.fit(x[::-1], y[::-1], 'cuda')
            self.assertEqual(cpu.describe(), gpu.describe())
            ref = dense.fit(x, y, GROUPS, 256, 256)
            for inputs in (q, np.full((10, 6), 239, dtype=np.uint8)):
                np.testing.assert_array_equal(gpu.scores(inputs), ref.scores(inputs))
