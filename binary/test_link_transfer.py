import unittest

import numpy as np

import link_transfer as core


class TestTransfer(unittest.TestCase):
    def test_block_search_keeps_parity(self):
        x = np.tile(np.arange(128), (4, 1))
        y = (x & 15) ^ ((x ^ (x >> 6)) & 1)
        table, blocks = core.clean_panel(x, y)
        self.assertEqual(blocks[0], (0, 6))
        for setting in range(16):
            for state in range(16):
                self.assertEqual(table[setting, state, 3], state ^ ((state ^ (setting >> 2)) & 1))
        bad = y.copy()
        bad[0, 0] ^= 1
        with self.assertRaises(ValueError):
            core.clean_panel(x, bad)

    def test_no_future_crosses_session_boundary(self):
        m = core.Memory([np.array([0, 1]), np.array([1])])
        self.assertEqual(m.table.row((0, 0), 2), (((0, 1), 1),))
        self.assertEqual(m.table.support((0, 0), 2), 1)
        self.assertIsNone(m.table.label((1, 0)))
        self.assertTrue(np.array_equal(m.rates(), m.rates(pool=False)))

    def test_ambiguity_is_not_a_reversal(self):
        y = core.evidence(np.array([0, 3, 3]), np.array([3, 0, 3]))
        self.assertEqual(y.tolist(), [0, 1, 2])
        self.assertEqual(core.Memory([y]).table.support((0, 0), 1), 2)

    def test_joint_suffix_witness(self):
        # Rows for suffixes 10 and 11 agree on next symbol, differ one step later.
        # There are four different suffixes of depth two. Only the first
        # occurrence in each stream supplies both future measurements.
        m = core.Memory([np.array([1, 0, 0, 1]), np.array([1, 1, 0, 0])])
        self.assertEqual(m.table.probe((2, 3), (2, 4)), 2)

    def test_shared_effect_changes_both_command_alphabets(self):
        local = [np.array([0, 1, 0, 0])] * 8
        other = [np.array([0, 1, 1, 0])] * 24
        key = (core.SIZE - 1)*9 % core.SIZE + 1
        a = core.Memory(local).rates()[key]
        b = core.Memory(local + other).rates()[key]
        self.assertEqual(int(core.rig_command(4, a)), 4)
        self.assertEqual(int(core.rig_command(4, b)), -4)
        panel = np.broadcast_to(np.arange(4), (16, 16, 4))
        cmd = core.panel_command(panel, np.array([0, 0]), np.array([0, 0]),
                                 np.array([0, 0]), 1, np.array([a, b]))
        self.assertEqual(cmd.tolist(), [0, 1])


if __name__ == '__main__':
    unittest.main()
