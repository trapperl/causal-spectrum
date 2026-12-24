"""Bitwise comparison of native and NumPy projections on development inputs."""
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import fast120
import scope_counter as previous
import scope_flow


def _fixture(index, group):
    seed = 15400119+index
    _, truth, field = previous._setting(seed, group)
    routes = np.stack([previous.design.indices(law, field) for law in truth])
    start = previous.patches._scenes(seed, 119103, 1)[0]
    # A batch represents branches from one start, sharing all obstacles.
    raw = np.random.default_rng(seed).integers(3, size=(17, *start.shape))
    boards = np.where(start == 2, 2, raw == 0).astype('u1')
    return routes, start, boards


class NativeProjection(TestCase):
    def test_source_digest(self):
        self.assertEqual(fast120.DIGEST, sha256(fast120.SOURCE.read_bytes()).hexdigest())

    def test_native_matches_reference_in_all_six_families(self):
        if fast120._backend() is None:
            self.skipTest('Native compiler unavailable')
        for i, group in enumerate(previous.GROUPS):
            routes, start, boards = _fixture(i, group)
            native = fast120.Flow(routes, start)
            reference = scope_flow.Flow(routes, start)
            self.assertIsNotNone(native.kernel)
            for k, steps in ((1, 1), (2, 2), (7, 5), (8, 8), (9, 13), (16, 24), (17, 32)):
                with self.subTest(group=group, width=k, steps=steps):
                    x = boards[:k]
                    y = native.project(x, steps)
                    z = reference.project(x, steps)
                    self.assertTrue(np.array_equal(y, z))
                    self.assertTrue(y.tobytes() == z.tobytes())

    def test_zero_steps_and_non_contiguous_views(self):
        routes, start, boards = _fixture(1, 'changed')
        original = boards.copy()
        native = fast120.Flow(routes, start)
        reference = scope_flow.Flow(routes, start)
        for batch in (boards[0], boards[::2], boards[:12].reshape(3, 4, 48, 48)):
            for steps in (0, 6):
                np.testing.assert_array_equal(native.project(batch, steps), reference.project(batch, steps))
        np.testing.assert_array_equal(boards, original)

    def test_fallback_when_compiler_unavailable(self):
        routes, start, x = _fixture(2, 'merged')
        with patch.object(fast120, '_backend', return_value=None):
            flow = fast120.Flow(routes, start)
        np.testing.assert_array_equal(flow.project(x, 4), scope_flow.Flow(routes, start).project(x, 4))

    def test_high_degree_falls_back_and_invalid_routes_fail(self):
        x = np.array([[1, 0, 1], [2, 0, 0]], dtype=np.uint8)
        routes = np.array([[4, 4, 4, 4, 0, 4], [1, 2, 3, 4, 5, 0]])
        flow = fast120.Flow(routes, x)
        self.assertIsNone(flow.kernel)
        np.testing.assert_array_equal(flow.project(x, 5), scope_flow.Flow(routes, x).project(x, 5))
        for bad in (routes-1, routes+1, routes[:1]):
            with self.assertRaises(ValueError):
                fast120.Flow(bad, x)
