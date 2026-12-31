"""Independent block equality, resource and collision checks on small matrices."""
from collections import defaultdict
from unittest.mock import patch
import unittest

import numpy as np

from ..qwen177.source import SHAPES, TENSOR_BYTES
from . import blocks as b


def _sign_key(x):
    return (x ^ (int(x[0]) & 32768)).tobytes()


def _bag(x):
    return np.sort(x & 32767).tobytes()


def oracle(tables):
    """Exhaustive literal keys for both axes. Independent of the fast fingerprints."""
    keys = defaultdict(list)
    for a in tables:
        for matrix in (a, a.T):
            for line in matrix:
                keys["ordered_vectors", len(line)].append(_sign_key(line))
                keys["permuted_vectors", len(line)].append(_bag(line))
                for n in (32, 128):
                    for x in line.reshape(-1, n):
                        keys["aligned_chunks", n].append(_bag(x))
    return {key: (len(rows), len(set(rows))) for key, rows in keys.items()}


def measure(tables, step=128, limit=17 << 30):
    scan = b.Survey({i: t.shape for i, t in enumerate(tables)})
    for i, a in enumerate(tables):
        scan.matrix(i, (a[j:j+step] for j in range(0, len(a), step)), lambda: None)
    return scan.finish(limit, lambda: None)


class BoundTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(182)
        self.enterContext(patch.object(b, "PAGE", 128))

    def matrix(self, shape=(256, 512)):
        return self.rng.integers(0, 65536, shape, dtype=np.uint16)

    def test_both_orientations_global_and_batch_invariance(self):
        x = self.matrix()
        x[0, 0] = 0
        y = np.ascontiguousarray(x.T ^ 32768)
        y[:, 33] = y[::-1, 33].copy()
        y[::7, 10] ^= 32768
        y[0, :32] = x[3, :32][::-1]
        y[-128:, -1] = x[0, :128][::-1]
        tables = [x, y]
        expected = oracle(tables)
        got = measure(tables)
        self.assertEqual(got, measure(tables[::-1], step=512))
        visited = set()
        for group in ("ordered_vectors", "permuted_vectors", "aligned_chunks"):
            for row in got[group]["by_length"]:
                key = group, row["words_per_block"]
                self.assertEqual((row["occurrences"], row["distinct_at_least"]), expected[key])
                self.assertEqual(row["untracked"], 0)
                visited.add(key)
        self.assertEqual(set(expected), visited)
        self.assertGreater(got["permuted_vectors"]["savings_at_most"],
                           got["ordered_vectors"]["savings_at_most"])

    def test_signed_zero_orientation_and_cross_slice_first_sign(self):
        x = self.matrix((512, 256))
        x[0, 0] = 0
        x[:, 1] = x[:, 0] ^ 32768
        x[:, 2] = x[:, 0]
        x[128:, 2] ^= 32768
        row = measure([x])["ordered_vectors"]["by_length"][-1]
        self.assertEqual(row["words_per_block"], 512)
        self.assertEqual(row["excess_at_most"], 1)

    def test_planted_joint_gate_up_down_and_independent_control(self):
        aa, bb, cc = (self.matrix((256, 256)) for _ in range(3))
        gate, up, down = (self.matrix((256, 256)) for _ in range(3))
        a, d, c = aa[0], bb[0], cc[0]
        gate[:4] = [a, a ^ 32768, d, d ^ 32768]
        up[:4] = [d, d, a, a]
        down[:, :4] = np.stack([c, c ^ 32768, c ^ 32768, c], axis=1)
        record = measure([gate, up, down])
        # Three unique signed representatives for the twelve planted occurrences.
        self.assertEqual(record["ordered_vectors"]["savings_at_most"], 9*256*2)
        self.assertEqual(measure([aa, bb, cc])["ordered_vectors"]["savings_at_most"], 0)
        self.assertGreaterEqual(record["mixed_savings_at_most"], 9*256*2)

    def test_cap_savings_and_strict_decision_at_limit(self):
        a = np.ones((256, 256), dtype=np.uint16)
        result = measure([a], limit=0)
        self.assertEqual(result["mixed_savings_at_most"], a.nbytes)
        self.assertFalse(result["excluded_for_this_family"])
        self.assertEqual(result["mixed_bytes_at_least"], 0)
        a = self.matrix()
        result = measure([a], limit=a.nbytes-1)
        self.assertTrue(result["excluded_for_this_family"])
        self.assertEqual(result["shortfall_at_least"], 1)
        self.assertFalse(measure([a], limit=a.nbytes)["excluded_for_this_family"])

    def test_fingerprint_collision_and_bucket_skew_only_raise_savings(self):
        # Drop the high bits and deliberately overflow one tiny test bucket.
        keys = np.array([0, 1 << 40, 256, 512, 768, (1 << 40)+255], np.uint64)
        for capacity, upper, untracked in ((100, 1, 0), (3, 3, 2)):
            counter = b.ChunkKeys(32)
            with patch.object(b, "MAX_BUCKET", capacity), patch.object(b, "PAGE", 2):
                counter.add(keys[:1])
                counter.add(keys[1:])
                record = counter.finish(lambda: None)
            self.assertEqual(record["untracked"], untracked)
            self.assertEqual(record["excess_at_most"], upper)
            self.assertEqual(record["savings_at_most"], upper*64)
            with self.assertRaises(ValueError):
                counter.finish(lambda: None)
        a = self.matrix()
        normal = measure([a])
        with patch.object(b, "MAX_BUCKET", 2):
            capped = measure([a])
        self.assertLessEqual(capped["mixed_bytes_at_least"], normal["mixed_bytes_at_least"])

    def test_geometry_and_fail_closed(self):
        vectors, matrices, norms = b.geometry(SHAPES.values())
        self.assertEqual(matrices+norms, TENSOR_BYTES)
        self.assertEqual(sum(vectors.values()), 8_702_720)
        self.assertEqual(norms, 1_353_728)
        with patch.object(b, "PAGE", 65536):
            stats = b.count_storage(SHAPES.values())
        self.assertEqual(stats["chunks"], 2_559_488_000)
        self.assertEqual(stats["count_arrays_at_most"], 10_779_848_704)
        with self.assertRaises(ValueError):
            b.geometry([(257, 512)])
        a = self.matrix()
        with self.assertRaises(ValueError):
            measure([a], 129)
        with self.assertRaises(ValueError):
            measure([a.astype(float)])
        with self.assertRaises(ValueError):
            b.Survey({"x": a.shape}).finish(1, lambda: None)
        scan = b.Survey({"x": a.shape})
        with self.assertRaises(ValueError):
            scan.matrix("x", [a[:128]], lambda: None)
