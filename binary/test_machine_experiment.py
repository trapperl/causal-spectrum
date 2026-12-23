"""Exercise the 009 learner, the matched simulator and the aggregate audits."""
import json
import unittest
from unittest.mock import Mock

import numpy as np

import machine_experiment as m


class MachineTests(unittest.TestCase):
    def test_distinct_functions_and_bit_order(self):
        self.assertEqual(m.BANK.shape, (70, 16))
        self.assertTrue((np.diff(m.TRUTH_CODES) > 0).all())
        np.testing.assert_array_equal(m.BANK[::-1], 1-m.BANK)
        for code, row in zip(m.TRUTH_CODES, m.BANK):
            self.assertEqual(sum(int(bit) << x for x, bit in enumerate(row)), code)
            depends = [i for i in range(4) if (row != row[np.arange(16) ^ (1 << i)]).any()]
            self.assertLessEqual(len(depends), 2)
        # Button A maps each switch to its matching lamp. B, C, D never toggle.
        ids = np.zeros((1, 4, 4), np.int64)
        ids[0, 0] = np.searchsorted(m.TRUTH_CODES, [0xaaaa, 0xcccc, 0xf0f0, 0xff00])
        np.testing.assert_array_equal(m.responses(ids)[0], list(range(16))+[0]*48)

    def test_matched_change_and_prefix(self):
        before, after, tape = m.draw(1099001, 12)
        delta = m.responses(before) ^ m.responses(after)
        self.assertTrue(((delta != 0).sum(axis=1) == 16).all())
        self.assertTrue((m.POPCOUNT[delta].sum(axis=1) == 16).all())
        stable = m.simulate(before, before, tape)
        drift = m.simulate(before, after, tape)
        for k in m.PRESS:
            np.testing.assert_array_equal(stable[k][:, :48], drift[k][:, :48])
        self.assertTrue((stable['action'][:, 0] == 0).all())
        self.assertFalse(stable['conflict'].any())
        self.assertTrue((stable['known'][:, 0] == 0).all())
        self.assertTrue((drift['known'] | drift['pred'] == drift['known']).all())
        self.assertTrue((stable['solved'][:, 47] == 1).all())
        np.testing.assert_array_equal(stable['action'][0, 48:],
                                      [16*(i % 4)+i//4 for i in range(48, 64)])
        # Each changed button appears once in the first four patrol steps.
        key = (before != after).reshape(12, 16).argmax(axis=1)
        self.assertTrue((drift['conflict'].argmax(axis=1) == 48 + key//4).all())
        np.testing.assert_array_equal(drift['conflict'].sum(axis=1), 1 << (key % 4))

    def test_scalar_local_learner(self):
        before, after, tape = m.draw(1099002, 1)
        h = m.simulate(before, after, tape)
        # Independent scalar reference using packed truth tables, not matrix products.
        all_rules = set(map(int, m.TRUTH_CODES))
        live = [[all_rules.copy() for _ in range(4)] for _ in range(4)]
        for t in range(64):
            def score(action):
                b, x = divmod(action, 16)
                gain = 0
                for rules in live[b]:
                    ones = sum((r >> x) & 1 for r in rules)
                    gain += ones*(len(rules)-ones)
                return gain
            action = max(range(64), key=score)
            if not score(action):
                action = 16*(t % 4) + t//4
            self.assertEqual(h['action'][0, t], action)
            b, x = divmod(action, 16)
            world = before if t < 48 else after
            known = pred = actual = conflict = 0
            for i, rules in enumerate(live[b]):
                possible = {(r >> x) & 1 for r in rules}
                if len(possible) == 1:
                    known |= 1 << i
                    pred |= next(iter(possible)) << i
                observed = int(m.TRUTH_CODES[world[0, b, i]]) >> x & 1
                actual |= observed << i
                matching = {r for r in all_rules if r >> x & 1 == observed}
                if not rules & matching:
                    conflict |= 1 << i
                    live[b][i] = matching
                else:
                    rules.intersection_update(matching)
            for field, expected in zip(('known', 'pred', 'actual', 'conflict'),
                                       (known, pred, actual, conflict)):
                self.assertEqual(h[field][0, t], expected, (field, t))

    def test_restart_reproduces_every_arm(self):
        args = m.draw(1099003, 4)
        for method in m.METHODS:
            a = m.simulate(*args, method)
            b = m.simulate(*args, method, restart=False)
            for k in a:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f'{method}/{k}', strict=True)

    def test_reset_scope_and_frozen_failures(self):
        # Contradict only C's third lamp, after learning a constant machine.
        before = np.zeros((1, 4, 4), np.int64)
        after = before.copy()
        after[0, 2, 2] = len(m.BANK)-1
        local, wipe, frozen = (m.simulate(before, after, method=method)
                               for method in ('local', 'global', 'frozen'))
        for h in (local, wipe, frozen):
            self.assertEqual(h['solved'][0, 47], 1)
            self.assertEqual(h['conflict'][0, 50], 4)
        self.assertEqual(local['solved'][0, -1], 1)
        self.assertEqual(wipe['solved'][0, -1], 0)
        self.assertLess(wipe['audit_known'][0, 1].sum(), 64*15)
        self.assertEqual(frozen['solved'][0, -1], 0)
        self.assertEqual((frozen['conflict'] == 4).sum(), 4)
        self.assertTrue((frozen['audit_pred'] == 0).all())
        self.assertTrue((frozen['audit_known'] == 15).all())

    def test_random_blind_spot(self):
        # Repeating only A0 never provides evidence for the change to B.
        before = np.zeros((1, 4, 4), np.int64)
        after = before.copy()
        after[0, 1, 0] = len(m.BANK)-1
        h = m.simulate(before, after, np.zeros((1, 64), np.int64), method='random')
        t = m.evaluate(h, m.responses(before), m.responses(after), 1099004)
        self.assertEqual(t['detected'], 0)
        self.assertEqual(t['detection_steps'], 16)
        self.assertEqual(t['pre_probes'], 48)
        self.assertEqual(t['post_probes'], 16)
        self.assertEqual(t['post_unseen_bits'], 63*4)
        self.assertEqual(t['post_unseen_known'], 0)
        self.assertEqual(t['pre_known'], 47*4)
        self.assertEqual(t['goal_n'], 0)
        self.assertIsNone(m.rates(t)['goal_success'])

    def test_block_parity_size_replay_and_paired_se(self):
        p = m.blank()
        gains = []
        for base in (1099005, 1099006):
            result, _ = m.block(base, 7)
            self.assertEqual(result['comparisons'], 7*5120)
            self.assertEqual(len(result['scores']), 40)
            for column, score in zip(m.COLUMNS, result['scores']):
                g, arm, k = column.split('/')
                self.assertEqual(result['totals'][g][arm][k], score)
            group = result['totals']['drift']
            gains.append((group['frozen']['post_wrong']-group['local']['post_wrong'])/(7*64))
            m.accumulate(p, json.loads(json.dumps(result)))
            self.assertEqual(p['signatures'][-1], m.fingerprint(result))
        s = m.summarize(p)
        self.assertEqual(s['completed'], 2)
        self.assertEqual(s['digest'], m.fingerprint(s['block_digests']))
        pair = s['paired']['drift/local-frozen']['post_wrong']
        self.assertAlmostEqual(pair['gain'], sum(gains)/2)
        self.assertAlmostEqual(pair['se'], abs(gains[0]-gains[1])/2)
        self.assertEqual(s['totals']['stable']['local']['post_probes'], 0)
        json.dumps(s, allow_nan=False)

    def test_guard_and_input_rejection(self):
        args = m.draw(1099007, 2)
        with self.assertRaises(TimeoutError):
            m.simulate(*args, guard=Mock(side_effect=[None, None, TimeoutError()]))
        with self.assertRaises(ValueError):
            m.simulate(*args, method='unknown')
        with self.assertRaises(ValueError):
            m.simulate(args[0]+70, args[1])
        with self.assertRaises(ValueError):
            m.simulate(args[0], args[1], args[2]+64, 'random')
        with self.assertRaises(ValueError):
            m.draw(1099007, 0)

    def test_cuda_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        record, _ = m.block(1099008, 8, torch, verify=True)
        self.assertEqual(record, m.block(1099008, 8)[0])


if __name__ == '__main__':
    unittest.main()
