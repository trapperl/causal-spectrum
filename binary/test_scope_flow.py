"""119. Check the approximate ranking separately from exact predictions."""
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_flow as search
import scope_patches as patches


def fixture():
    rng = np.random.default_rng(1193)
    start = patches._scenes(15400119, 119101, 1)[0]
    field = rng.integers(3, size=start.shape)
    routes = np.stack([search.design.indices(t, field) for t in (
        ((1, 5), (4, 3), (5, -5)), ((-1, 2), (0, 2), (0, -3)))])
    return search.design.frozen(), routes, start


def endpoint(graph, routes, start, word, depth):
    board = start
    for shift in reversed(range(depth)):
        bit = (word >> shift) & 1
        board = search.design.predict(graph, board, routes[bit], bit)
    return board


class FlowTest(TestCase):
    def test_compiled_graph_matches_direct_execution(self):
        graph, routes, _ = fixture()
        boards = patches._scenes(15400119, 119103, 12)
        for b in (0, 1):
            table = search._compile(graph, b)
            result = search._advance(table, boards, routes[b], b)
            np.testing.assert_array_equal(result, search.design.predict(graph, boards, routes[b], b))

    def test_grouping_skips_each_sender_exactly_once(self):
        routes = np.array([2, 2, 4, 2, 2, 4, 1])
        others = [[] for _ in routes]
        for origins, rivals in search._rivals(routes):
            for i, j in zip(origins, rivals, strict=True):
                others[i].append(j)
        for i, got in enumerate(others):
            self.assertEqual(sorted(got), [j for j, d in enumerate(routes)
                                          if j != i and d == routes[i]])

    def test_first_step_is_exact_expectation(self):
        graph, routes, start = fixture()
        boards = np.stack([start, np.where(start == 2, 2, start == 0).astype('u1')])
        expected = np.mean([search.design.predict(graph, boards, r, b) == 1
                            for b, r in enumerate(routes)], axis=0)
        result = search.Flow(routes, start).project(boards, 1)
        np.testing.assert_array_equal(result, expected)

    def test_approximation_preserves_mass_and_obstacles(self):
        _, routes, start = fixture()
        result = search.Flow(routes, start).project(start, 24)
        self.assertLessEqual(result.max(), 1.+1e-13)
        self.assertGreaterEqual(result.min(), -1e-13)
        self.assertTrue((result[start == 2] == 0).all())
        self.assertAlmostEqual(result.sum(), int((start == 1).sum()), places=9)

    def test_exhaustive_short_search_hits_same_least_word(self):
        graph, routes, start = fixture()
        table = [endpoint(graph, routes, start, w, 4) for w in range(16)]
        target = table[13]
        for method in ('flow', 'hamming'):
            word, board, stats = search.plan(graph, routes, start, target, 4, 8, method)
            self.assertEqual(word, next(i for i, x in enumerate(table) if np.array_equal(x, target)))
            np.testing.assert_array_equal(board, target)
            self.assertFalse(board.flags.writeable)
            self.assertEqual((stats['transitions'], stats['leaves']), (30, 16))
            self.assertEqual(stats['estimates'], 22 if method == 'flow' else 0)

    def test_ties_and_work_counts(self):
        graph, routes, start = fixture()
        empty = np.zeros_like(start)
        trace = sha256()
        for k in range(1, 25):
            trace.update(np.arange(min(1 << k, 8), dtype='<u8').tobytes())
        word, board, stats = search.plan(graph, routes, empty, empty)
        self.assertEqual(word, 0)
        np.testing.assert_array_equal(board, empty)
        self.assertEqual(stats, dict(transitions=350, leaves=16, estimates=3662,
                                     digest=trace.hexdigest()))

    def test_returned_endpoint_uses_only_the_word(self):
        graph, routes, start = fixture()
        target = endpoint(graph, routes, start, 162, 8)
        for method in ('flow', 'hamming'):
            word, board, _ = search.plan(graph, routes, start, target, 8, 2, method)
            np.testing.assert_array_equal(board, endpoint(graph, routes, start, word, 8))

    def test_unverified_graph_cannot_use_flow(self):
        graph, routes, start = fixture()
        with patch.object(search.certify118, 'audit', side_effect=ValueError('uncertified')):
            with self.assertRaisesRegex(ValueError, 'uncertified'):
                search.plan(graph, routes, start, start, depth=2)
