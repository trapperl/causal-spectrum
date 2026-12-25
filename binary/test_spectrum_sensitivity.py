"""Check causal path support and endpoint changes by independent execution."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum_sensitivity as sensitive
import world126


def replay(links, start, commands):
    boards = np.broadcast_to(start, (len(links), 24, 24)).astype('u1')
    path = []
    for b in commands:
        boards = world126.step(boards, links, b)
        path.append(boards)
    return np.stack(path, axis=1).astype(bool)


class Sensitivity(TestCase):
    def setUp(self):
        self.links = np.zeros((24, 24, 2), bool)
        self.start = np.zeros((24, 24), bool)

    def test_competing_arrivals_across_both_seams(self):
        for cmd in (0, 1):
            x = self.start.copy()
            links = self.links.copy()
            h = x.T if cmd else x
            signs = links[..., cmd].T if cmd else links[..., cmd]
            h[0, [22, 23, 1]] = True
            signs[0, 23] = True
            # Two occupied senders compete for empty site 0. The sender at
            # 23 has no private vacant landing and still affects the outcome.
            path = replay(links[None], x, (cmd,))[0]
            self.assertFalse(path[0, 0, 0])
            support = sensitive.dependencies(x, (cmd,), path)
            np.testing.assert_array_equal(support[..., cmd], x)
            self.assertFalse(support[..., 1-cmd].any())
            known = np.ones_like(links)
            y, z = (23, 0) if cmd else (0, 23)
            known[y, z, cmd] = False
            scores = sensitive.impact(links, x, (cmd,), path, known)
            self.assertEqual(scores[y, z, cmd], 2)
            self.assertEqual(scores.sum(), 2)

    def test_single_stationary_sign_revisited_after_reconvergence(self):
        self.start[0, 1] = self.links[0, 0, 0] = True
        commands = (0, 0, 0)
        path = replay(self.links[None], self.start, commands)[0]
        known = np.ones_like(self.links)
        known[0, 1, 0] = False
        for n, distance in enumerate((2, 0, 2), 1):
            args = self.start, commands[:n], path[:n]
            self.assertTrue(sensitive.dependencies(*args)[0, 1, 0])
            actual = sensitive.impact(self.links, *args, known)
            self.assertEqual(actual[0, 1, 0], distance)

    def test_all_completions_of_six_unknown_signs_on_short_paths(self):
        self.start[0, [0, 2, 23]] = True
        sites = [(0, 0, 0), (0, 1, 0), (0, 2, 0), (0, 23, 0), (0, 0, 1), (23, 0, 1)]
        choices = np.array(list(product((0, 1), repeat=len(sites))), bool)
        maps = np.broadcast_to(self.links, (len(choices), 24, 24, 2)).copy()
        maps[(slice(None),)+tuple(zip(*sites))] = choices
        for commands in product((0, 1), repeat=3):
            paths = replay(maps, self.start, commands)
            support = sensitive.dependencies(self.start, commands, paths[0])
            flags = np.array([support[site] for site in sites])
            changed = (paths != paths[0]).any(axis=(1, 2, 3))
            self.assertFalse(changed[~choices[:, flags].any(axis=1)].any())
            single = choices.sum(1) == 1
            np.testing.assert_array_equal(changed[single], choices[single][:, flags].any(1))

    def test_random_individual_reversals_and_late_activation(self):
        rng = np.random.default_rng(231)
        x = rng.integers(4, size=(24, 24)) == 0
        links = rng.integers(2, size=(24, 24, 2)).astype(bool)
        known = rng.integers(2, size=links.shape).astype(bool)
        commands = rng.integers(2, size=9, dtype='u1')
        path = replay(links[None], x, commands)[0]
        # Independent simulator replays every reversal from the beginning.
        maps = np.broadcast_to(links, (links.size,)+links.shape).copy()
        np.fill_diagonal(maps.reshape(links.size, -1), ~links.ravel())
        changed = replay(maps, x, commands) != path
        support = changed.any(axis=(1, 2, 3)).reshape(links.shape)
        np.testing.assert_array_equal(sensitive.dependencies(x, commands, path), support)
        first = changed.any(axis=(2, 3))
        expected = changed[:, -1].sum((1, 2)).reshape(links.shape)
        expected[known] = 0
        with patch.object(world126, 'predict', wraps=world126.predict) as graph, \
                patch.object(world126, 'step', side_effect=AssertionError('Simulator leaked')):
            result = sensitive.impact(links, x, iter(commands), path, known)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, expected)
        # One baseline plus all unmeasured alternatives active by that step.
        counts = 1+np.logical_or.accumulate(first[~known.ravel()], axis=1).sum(axis=0)
        np.testing.assert_array_equal([len(c.args[0]) for c in graph.call_args_list], counts)

    def test_empty_word_full_board_and_input_checks(self):
        for commands in ((), (1, 0)):
            path = np.ones((len(commands), 24, 24), dtype=bool)
            self.assertFalse(sensitive.dependencies(~self.start, commands, path).any())
            self.assertFalse(sensitive.impact(self.links, ~self.start, commands,
                                              path, self.links).any())
        path = self.start[None]
        for args in [(self.start, [1.0], path), (self.start, [2], path),
                     (self.start[:-1], [1], path), (self.start, [1], path[0]),
                     (self.start, [], path), (self.start, [0], path.astype(int)+2)]:
            with self.assertRaises(ValueError):
                sensitive.dependencies(*args)
        for links, trace, known in [(self.links[..., 0], path, self.links),
                                    (self.links, path, self.start),
                                    (self.links, ~path, self.links)]:
            with self.assertRaises(ValueError):
                sensitive.impact(links, self.start, (0,), trace, known)
