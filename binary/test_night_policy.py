"""Check information boundaries, cost accounting and learned evidence choices."""
from itertools import product
import unittest

import numpy as np

from night_features import KEEP, REVERSE, PATCH, LIBRARY, contexts, replay
from night_policy import (BINS, REFINEMENTS, WAIT, OPEN, DEFER, _choose, cost,
                          decide, fit, learn, metrics, policies)
from night_world import make


class NightPolicyTests(unittest.TestCase):
    def test_dense_suffix_search_and_disjoint_check_bits(self):
        d = make(908, 9, 'tiny')
        words, table, prior = d['words'], d['table'], d['prior']
        suffixes = [p for k in (1, 2, 3) for p in product(range(3), repeat=k)]
        flips = np.array([[w[-len(p):] == p for w in words] for p in suffixes])
        readings = d['observed'][:, :96].copy()
        readings[:3] = prior[:3, :96] ^ flips[[2, 8, 16], :96]
        x = contexts(words, table, prior, readings)
        for t in range(8):
            end = 12*(t+1)
            train = [i for i in range(end) if i % 12 < 8]
            check = [i for i in range(end) if i % 12 >= 8]
            for i, row in enumerate(readings):
                y = row ^ prior[i, :96]
                patch = (flips[:, train] != y[train]).sum(1).argmin()
                counts = (table[:, train] != row[train]).sum(1)
                bank = counts.argmin()
                self.assertEqual(x['patch'][i, t], patch)
                self.assertEqual(x['library'][i, t], bank)
                passive = int(16*y[:end].sum()/end + .5)
                self.assertEqual(x['passive'][i, t], passive)
                p = int(4*np.mean(y[check] != flips[patch, check]) + .5)
                b = int(4*np.mean(row[check] != table[bank, check]) + .5)
                e = min(3, 8*counts.min()//len(train))
                unique = int((counts == counts.min()).sum() == 1)
                self.assertEqual(x['active'][i, t],
                                 200*passive + 40*p + 8*b + 2*e + unique)
        np.testing.assert_array_equal(x['patch'][:3, -1], [2, 8, 16])
        with self.assertRaises(ValueError):
            contexts(words, table, prior, d['observed'])

    def test_training_and_development_ignore_clean_labels_and_audit(self):
        d = make(909, 60, 'tiny')
        bare = {k: d[k] for k in ('words', 'prior', 'table', 'observed')}
        for split in ('train', 'dev'):
            raw = replay(d, split)
            cut = replay(dict(bare, observed=bare['observed'][:, :128]), split)
            for key in raw:
                np.testing.assert_array_equal(raw[key], cut[key])
            changed = d['observed'].copy()
            changed[:, 96:128] ^= 1
            other = replay(dict(bare, observed=changed), split)
            self.assertEqual(raw['signature'], other['signature'])
            np.testing.assert_array_equal(raw['errors'] + other['errors'], 32)

    def test_held_out_scores_cannot_affect_decisions(self):
        train = replay(make(910, 420, 'tiny'), 'train')
        dev = replay(make(911, 180, 'tiny', split='dev'), 'dev')
        models = learn(train, dev)
        d = make(912, 150, 'tiny', stress=True, split='test')
        x = replay(d, 'test')
        other = replay(dict(d, clean=1-d['clean'], observed=d['observed'][:, :96]), 'test')
        self.assertEqual(x['signature'], other['signature'])
        np.testing.assert_array_equal(x['errors'] + other['errors'], 64)
        fault = np.flatnonzero(d['family'] == 4)
        twins = d['twin'][fault]
        a = policies(models, x['passive'], x['active'])
        b = policies(models, other['passive'], other['active'])
        for name, rows in a.items():
            for key, values in rows.items():
                np.testing.assert_array_equal(values, b[name][key])
                np.testing.assert_array_equal(values[fault], values[twins])
            self.assertTrue(np.isin(rows['action'], range(5)).all())
            self.assertTrue(np.isin(rows['probes'], range(0, 97, 12)).all())
        np.testing.assert_array_equal(a['memory']['searches'], 0)
        np.testing.assert_array_equal(a['fixed']['probes'], (models['fixed']['start']+1)*12)

    def test_future_observations_do_not_change_prefixes(self):
        d = make(913, 31, 'tiny')
        y = d['observed'][:, :96].copy()
        before = contexts(d['words'], d['table'], d['prior'], y)
        y[:, 36:] ^= 1
        d['table'][:, 36:] ^= 1
        after = contexts(d['words'], d['table'], d['prior'], y)
        for key in ('active', 'passive', 'patch', 'library'):
            np.testing.assert_array_equal(before[key][:, :3], after[key][:, :3])
        pre = np.full((8, BINS), WAIT, np.int8)
        pre[2] = OPEN
        post = np.tile(np.arange(BINS*REFINEMENTS, dtype=np.int32) % 5, (8, 1))
        results = [decide(dict(pre=pre, post=post), z['passive'], z['active'])
                   for z in (before, after)]
        np.testing.assert_array_equal(results[0]['probes'], 36)
        np.testing.assert_array_equal(results[0]['action'], results[1]['action'])

    def test_no_looking_at_unopened_or_already_stopped_rows(self):
        # Every forbidden access would try to index an out-of-range cell.
        pre = np.full((8, BINS), KEEP, np.int8)
        post = np.full((8, BINS*REFINEMENTS), PATCH, np.int8)
        pre[0, :3] = WAIT, OPEN, REVERSE
        post[0, 200] = WAIT
        passive = np.full((3, 8), 9999)
        active = np.full_like(passive, 9999)
        passive[:, 0] = [0, 1, 2]
        passive[0, 1] = 0
        active[1, :2] = 200
        d = decide(dict(pre=pre, post=post), passive, active)
        np.testing.assert_array_equal(d['probes'], [24, 24, 12])
        np.testing.assert_array_equal(d['searches'], [0, 2, 0])
        np.testing.assert_array_equal(d['action'], [KEEP, PATCH, REVERSE])

    def test_policy_can_learn_to_wait_or_abstain_without_hindsight(self):
        passive = np.full((32, 8), 8, np.int32)
        passive[:16, 1:] = 0
        passive[16:, 1:] = 16
        active = passive * REFINEMENTS
        errors = np.full((32, 8, 4), 16, np.int16)
        errors[:16, :, KEEP], errors[:16, :, REVERSE] = 0, 32
        errors[16:, :, KEEP], errors[16:, :, REVERSE] = 32, 0
        m = fit(passive, active, errors, 8)
        d = decide(m, passive, active)
        np.testing.assert_array_equal(d['probes'], 24)
        np.testing.assert_array_equal(d['action'], [KEEP]*16 + [REVERSE]*16)
        np.testing.assert_array_equal(d['searches'], 0)
        # Conceal the distinction in every state through the terminal stage.
        passive.fill(8)
        active.fill(8*REFINEMENTS)
        m = fit(passive, active, errors, 8)
        for t in (0, 7):
            d = decide(m, passive, active, start=t)
            np.testing.assert_array_equal(d['action'], DEFER)
            np.testing.assert_array_equal(d['probes'], 12*(t+1))
        # Search provides a useful distinction between two alternative rules.
        active[16:] += 1
        errors[:16, :, PATCH] = 0
        errors[16:, :, LIBRARY] = 0
        errors[:, :, :2] = 16
        d = decide(fit(passive, active, errors, 8), passive, active)
        np.testing.assert_array_equal(d['searches'], 1)
        np.testing.assert_array_equal(d['action'], [PATCH]*16 + [LIBRARY]*16)

    def test_effort_and_abstention_charged_separately(self):
        d = dict(action=np.arange(5), probes=np.array([0, 12, 24, 96, 36]),
                 searches=np.array([0, 0, 1, 2, 1]))
        panel = np.full((5, 8, 4), 10, np.int16)
        panel[np.arange(4), [0, 0, 1, 7], np.arange(4)] = [1, 2, 3, 4]
        misses, loss = cost(d, panel, 64)
        np.testing.assert_array_equal(misses, [1, 2, 3, 4, 0])
        np.testing.assert_array_equal(loss, [16, 44, 88, 192, 404])
        self.assertEqual(loss.dtype.kind, 'i')
        self.assertEqual(cost(d, panel, 32)[1].tolist(), [32, 76, 136, 256, 404])
        summary = metrics(d, panel, np.ones(5, bool))
        self.assertEqual((summary['answered'], summary['errors'], summary['improved'],
                          summary['defer_prior_errors'], summary['perfect']), (4, 10, 3, 10, 0))

    def test_equal_group_costs_pick_lower_action_id(self):
        c = {OPEN: np.array([2, 3]), WAIT: np.array([4, 1])}
        choices, realized = _choose(np.zeros(2, np.int32), c, 1)
        self.assertEqual(choices[0], WAIT)
        np.testing.assert_array_equal(realized, c[WAIT])


if __name__ == '__main__':
    unittest.main()
