"""132. Exercise every chooser, decoder and parity column on practice worlds."""
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import bridge131 as old
import cross132 as c
import reference129
import test_bridge131


def predict(i, k, x):
    """Five distinguishable policies. The first two force opposite axes."""
    p = np.random.default_rng(132800+i).random(k.shape, dtype=np.float32)
    if i < 2:
        p[..., 1-i] = 0
    p = np.where(k, x, p)
    return p, p >= .5


class Cross(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = old.load_table()
        cls.e = old.episode('stress', 7, 4)
        cls.k, cls.x = c.study130.calibration(cls.e)
        cls.plans = c.choose(cls.k, cls.x, cls.table, predict)
        cls.replies = c.motion.step_np(cls.plans.boards, cls.e.labels[:, None], cls.plans.commands)

    def test_blind_choices(self):
        altered = replace(self.e, labels=self.e.labels ^ ~self.k, boards=self.e.boards.copy(),
                          start=~self.e.start, commands=1-self.e.commands)
        altered.boards[:, 4] = False
        k, x = c.study130.calibration(altered)
        with patch.object(c.motion, 'step_np', side_effect=AssertionError('Early reply')):
            p = c.choose(k, x, self.table, predict)
        np.testing.assert_array_equal(p.boards, self.plans.boards)
        np.testing.assert_array_equal(p.commands, self.plans.commands)

    def test_all_pairs_including_parity(self):
        # Independent map assembly uses truth only at the 144 selected links.
        plans = self.plans
        placed = c.motion.observed_np(plans.boards, plans.commands)
        maps = {}
        for j in range(12):
            k = self.k | placed[:, j]
            x = self.e.labels & k
            if j >= 7:
                maps[f'm{j-6}_parity'] = predict(j-7, k, x)[1]
                continue
            name = c.audit.NAMES[j]
            probabilities = []
            for i in range(5):
                p, maps[f'{name}_m{i+1}'] = predict(i, k, x)
                probabilities.append(p.astype('f8'))
            maps[name+'_pool'] = sum(probabilities) >= 2.5
            maps[name+'_table'] = c.table130.infer(k, x, self.table)[0] >= 2048
        expected = np.stack([maps[a] for a in c.audit.ARMS], axis=1)
        actual = c.complete(self.k, self.x, self.table, predict, plans, self.replies)[0]
        np.testing.assert_array_equal(expected, actual)
        e = self.e
        ref = reference129.rollouts(e.start[:, None], e.commands[:, None], e.labels, expected)
        row = c.evaluate(e, self.table, predict)
        for key in ('errors', 'last'):
            np.testing.assert_array_equal(row[key], ref[key][..., 0])
        np.testing.assert_array_equal(row['new_links'], 144)
        np.testing.assert_array_equal(row['overlap'][:, 0, 1], 0)
        for i in range(5):
            np.testing.assert_array_equal(row['overlap'][:, i, i], 144)
            for j in range(5):
                common = (placed[:, i] & placed[:, j]).sum((1, 2, 3))
                np.testing.assert_array_equal(row['overlap'][:, i, j], common)

    def test_one_reply_changes_one_row(self):
        plans = self.plans
        replies = self.replies.copy()
        maps, mask, _ = c.complete(self.k, self.x, self.table, predict, plans, replies)
        replies[:, 3] = c.motion.step_np(plans.boards[:, 3], ~self.e.labels, plans.commands[:, 3])
        other = c.complete(self.k, self.x, self.table, predict, plans, replies)[0]
        for j, name in enumerate(c.audit.ARMS):
            if name.startswith('m4_') and name != 'm4_parity':
                np.testing.assert_array_equal((maps[:, j] ^ other[:, j]) & mask[:, 3], mask[:, 3])
            else:
                np.testing.assert_array_equal(maps[:, j], other[:, j])

    def test_pool_threshold_and_individual_logit_ties(self):
        # FP32 sigmoid can round a slightly negative logit to exactly one half.
        def near_half(i, k, x):
            p = np.full(k.shape, .5, dtype='f4')
            if i == 0:
                p[..., 0] = np.nextafter(np.float32(.5), np.float32(0))
            return np.where(k, x, p), x.copy()
        maps, added, _ = c.complete(self.k, self.x, self.table, near_half, self.plans, self.replies)
        unknown = ~(self.k | added[:, 0])
        np.testing.assert_array_equal(maps[:, 0][unknown], False)
        np.testing.assert_array_equal(maps[:, 6, ..., 0][unknown[..., 0]], False)
        np.testing.assert_array_equal(maps[:, 6, ..., 1][unknown[..., 1]], True)

    def test_pool_design_and_quantization(self):
        p = [predict(i, self.k, self.x)[0].astype('f8') for i in range(5)]
        q = np.rint(4096*sum(p)/5).astype('i8')
        self.assertTrue((q != np.rint(sum(np.rint(4096*z) for z in p)/5)).any())
        command, board, _ = c.forest130.design(~self.k, q*(4096-q)//1024)
        np.testing.assert_array_equal(self.plans.commands[:, 6], command)
        np.testing.assert_array_equal(self.plans.boards[:, 6], board)
        ties = np.array([100.5, 101.5], 'f4')/4096
        np.testing.assert_array_equal(c._utility(ties), c.table130.utility([100, 102]))

    def test_131_replay_and_digest(self):
        vote = test_bridge131.Vote()
        def duplicate(i, k, x):
            return vote.decode(k, x), vote.complete(k, x)
        e = old.episode('smoke', 3, 4)
        baseline = old.evaluate(e, self.table, vote, old.MENU_BASE['smoke']+3)
        digests = [sha256(), sha256()]
        rows = [c.evaluate(e, self.table, duplicate, digest) for digest in digests]
        self.assertEqual(digests[0].digest(), digests[1].digest())
        for index, arm in enumerate(c.audit.ARMS):
            a, b = arm.split('_')
            if b == 'parity':
                target = 'parity'
            elif a == 'table':
                target = 'table' if b == 'table' else 'table_board_neural'
            else:
                target = 'neural_board_table' if b == 'table' else 'hybrid'
            j = old.audit.ARMS.index(target)
            for key in ('errors', 'last', 'first', 'link_errors', 'command'):
                np.testing.assert_array_equal(rows[0][key][:, index], baseline[key][:, j])
        np.testing.assert_array_equal(rows[0]['overlap'], 144)

    def test_invalid_predictions(self):
        for bad in (lambda i, k, x: (np.full(k.shape, np.nan, 'f4'), x),
                    lambda i, k, x: (x.astype('f4'), ~x),
                    lambda i, k, x: (x.astype('f8'), x)):
            with self.assertRaises(ValueError):
                c.choose(self.k, self.x, self.table, bad)
