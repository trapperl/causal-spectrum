import unittest

import numpy as np

from binary.doom import route, route_first


def frames(n, seed):
    """Gray blocks, since a jump in red would look like being hurt."""
    rng = np.random.default_rng(seed)
    return [np.repeat(np.repeat(np.repeat(rng.integers(0, 256, (15, 20, 1), dtype=np.uint8), 3, 2), 16, 0), 16, 1) for _ in range(n)]


class RouteTest(unittest.TestCase):
    def test_follows_a_remembered_run_exactly(self):
        moves = [("MOVE_FORWARD",), ("MOVE_FORWARD", "TURN_LEFT"), ("ATTACK",)] * 5
        for module in (route, route_first):
            views = frames(len(moves), 1)
            follower = module.Follower(module.Memory([list(zip(map(module.sketch, views), moves))]), 1)
            got, last = [], ()
            for view in views:
                last, _ = follower.choose((view, None), last)
                got.append(tuple(sorted(last)))
            self.assertEqual(got, [tuple(sorted(m)) for m in moves], module.__name__)

    def test_offset_finds_a_sideways_shift(self):
        view = route.sketch(frames(1, 2)[0])
        memory = route.Memory([[(view, ())]])
        gap, offset = memory.compare(np.roll(view, 3, axis=1), np.array([0]))
        self.assertEqual(int(offset[0]), 3)

    def test_memory_is_integer(self):
        self.assertTrue(np.issubdtype(route.sketch(frames(1, 3)[0]).dtype, np.integer))


if __name__ == "__main__":
    unittest.main()
