"""Fresh, minimum-length completion questions on both cyclic board axes."""
from unittest import TestCase

import numpy as np

import read130
import spectrum
from spectrum_coverage import questions
import spectrum_choice_worlds as env


def layout(cmd, positions):
    known = np.ones(spectrum.SHAPE, bool)
    lines = known[..., cmd].T if cmd else known[..., cmd]
    lines[:, positions] = False
    return known


class Coverage(TestCase):
    def check_partition(self, known, cmd, priority=None):
        original = known.copy()
        probes = questions(known, priority)
        np.testing.assert_array_equal(known, original)
        self.assertIsInstance(probes, tuple)
        self.assertEqual(len(probes)*144, (~original).sum())
        for action, board in probes:
            self.assertIs(type(action), int)
            self.assertEqual(action, cmd)
            self.assertEqual(board.dtype, np.bool_)
            self.assertTrue(read130.legal(board.T if cmd else board).all())
            self.assertFalse((board & original[..., cmd]).any())
            original[..., cmd] |= board
        self.assertTrue(original.all())
        return probes

    def test_first_probe_takes_every_high_priority_fresh_site(self):
        for cmd in (0, 1):
            known = layout(cmd, np.arange(24) % 4 != 0)
            desired = ~layout(cmd, np.arange(1, 24, 4))[..., cmd]
            weights = np.zeros(spectrum.SHAPE, np.int64)
            weights[known] = 100_000_000
            weights[..., cmd][desired] = 1
            probes = self.check_partition(known, cmd, weights)
            np.testing.assert_array_equal(probes[0][1], desired)
            self.assertEqual(len(probes), 3)

    def test_alternation_across_seam_and_per_line_priority(self):
        for cmd in (0, 1):
            known = layout(cmd, [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23])
            weights = np.zeros(spectrum.SHAPE, np.uint8)
            lines = weights[..., cmd].T if cmd else weights[..., cmd]
            lines[::2, 0] = 7
            lines[1::2, 23] = 6
            probes = self.check_partition(known, cmd, weights)
            first = probes[0][1].T if cmd else probes[0][1]
            self.assertTrue(first[::2, 0].all() and first[1::2, 23].all())
            for _, board in probes:
                self.assertFalse((board & np.roll(board, 1, axis=1-cmd)).any())

    def test_arbitrary_remaining_sites_and_zero_ties(self):
        rng = np.random.default_rng(1590)
        for cmd in (0, 1):
            for n in (12, 18):
                known = np.ones(spectrum.SHAPE, bool)
                lines = known[..., cmd].T if cmd else known[..., cmd]
                for line in lines:
                    line[rng.choice(24, n, replace=False)] = False
                self.check_partition(known, cmd, np.zeros(spectrum.SHAPE, int))
                self.check_partition(known, cmd, rng.integers(0, 200, spectrum.SHAPE))

    def test_completion_from_real_replies_and_reload(self):
        for kind in ('broken', 'missing'):
            memory, actual, _, _, initial = env.setup(32640100, kind)
            world = memory.world('target')
            probes = self.check_partition(world.observations()[0], 1)
            self.assertEqual(initial+len(probes), 8)
            for cmd, board in probes:
                self.assertEqual(world.observe(cmd, board, env.reply(actual, cmd, board)), 144)
            restored = spectrum.Memory.loads(memory.dumps()).world('target')
            self.assertEqual(questions(restored.observations()[0]), ())
            np.testing.assert_array_equal(restored.resolve().links, actual)
            if kind == 'broken':
                self.assertEqual(list(restored.status()['conflicts'].values()), [6])

    def test_unsupported_layouts_request_fallback(self):
        mixed = layout(1, np.arange(0, 24, 2))
        mixed[0, 0, 1] = True
        for mask in (mixed, np.zeros(spectrum.SHAPE, bool), layout(0, [1, 2]),
                     layout(1, [0, 1, 6, 10, 14, 23]), layout(0, np.arange(24))):
            with self.assertRaises(spectrum.NeedObservation):
                questions(mask)

    def test_invalid_arguments(self):
        good = layout(1, np.arange(0, 24, 2))
        for bad in (good[..., 0], good.astype(float)):
            with self.assertRaises(ValueError):
                questions(bad)
        for bad in (good, np.zeros(2, int), np.zeros(spectrum.SHAPE, float),
                    np.full(spectrum.SHAPE, -1), np.full(spectrum.SHAPE, 100_000_001)):
            with self.assertRaises(ValueError):
                questions(good, bad)
