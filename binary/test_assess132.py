"""132. Alignment, within-world contrasts and safeguards on synthetic counts."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import assess132 as a


def batch(n):
    shape = (n, len(a.ARMS))
    errors = np.full(shape, 100, np.uint16)
    m = errors[:, :49].reshape(n, 7, 7)
    # Neural: 20 own, 30 others. Integer/learner crossings are 80 and 60.
    m[:, :5, :5] = 30
    m[:, range(5), range(5)] = 20
    m[:, 5, :5], m[:, :5, 5] = 80, 60
    m[:, 6, :5], m[:, :5, 6], m[:, 6, 6] = 19, 17, 16
    overlap = np.full((n, 5, 5), 100, np.int16)
    overlap[:, range(5), range(5)] = 144
    return dict(errors=errors, first=np.zeros(shape, int), last=np.zeros(shape, int),
                link_errors=np.ones(shape, int), new_links=np.full(shape, 144),
                command=np.ones(shape, bool), global_pair=np.arange(n) % 2 == 0, overlap=overlap)


class Assessment(TestCase):
    def test_matrix_order_overlap_and_diagnostics(self):
        row = batch(4)
        row['errors'][0, 0] = 0
        row['link_errors'][0, 0] = 0
        row['first'][1, 0] = 2
        row['overlap'][0, 0, 1] = row['overlap'][0, 1, 0] = 144
        r = a.summarize([row], 4)
        self.assertEqual(r['arms'][5], 'm1_table')
        self.assertEqual(r['arms'][35], 'table_m1')
        self.assertEqual(r['arms'][49], 'm1_parity')
        self.assertEqual(r['matrix'][0][0], 15)
        self.assertEqual(r['matrix'][0][5], 60)
        self.assertEqual(r['matrix'][5][0], 80)
        self.assertEqual(r['totals']['path'][0], 1)
        self.assertEqual(r['totals']['first_miss'][0], 1)
        self.assertEqual(r['groups']['global']['totals']['exact_map'][0], 1)
        self.assertEqual(r['groups']['regional']['totals']['first'][0], 2)
        self.assertEqual(r['means']['links'][0], 1-3/(4*1152))
        self.assertEqual(r['overlap_mean'][0][1], 111)
        self.assertEqual(r['identical_boards'][0][1], 1)
        self.assertEqual(r['by_seed']['m1']['self_gain']['gain'], 15)
        self.assertAlmostEqual(r['seed_sd']['self_gain'], np.std([15, 10, 10, 10, 10], ddof=1))
        self.assertLess(len(json.dumps(r, allow_nan=False)), 120_000)

    def test_one_difference_per_world(self):
        row = batch(5)
        rng = np.random.default_rng(132)
        row['errors'][:] = rng.integers(100, size=(5, len(a.ARMS)))
        r = a.summarize([row], 5)
        m = row['errors'][:, :49].reshape(5, 7, 7).astype(np.int64)
        d = m[:, range(5), range(5)]
        other = m[:, :5, :5][:, ~np.eye(5, dtype=bool)]
        gain = other.mean(1)-d.mean(1)
        p = r['self_gain']
        self.assertEqual(p['n'], 5)
        self.assertAlmostEqual(p['gain'], gain.mean())
        self.assertAlmostEqual(p['se'], np.std(gain, ddof=1)/np.sqrt(5))
        self.assertAlmostEqual(p['relative'], gain.mean()/other.mean())
        self.assertEqual(p['scale'], 20)
        numerator = other.sum(1)-4*d.sum(1)
        self.assertEqual(p['total'], numerator.sum())
        self.assertEqual(p['squares'], numerator @ numerator)
        self.assertEqual(p['wins']+p['ties']+p['losses'], 5)
        self.assertNotIn('relative', r['crossed']['interaction'])
        interactions = m[:, 5, :5]-d-m[:, 5, 5, None]+m[:, :5, 5]
        self.assertAlmostEqual(r['crossed']['interaction']['gain'], interactions.mean())
        self.assertAlmostEqual(r['crossed']['interaction']['se'],
                               interactions.mean(1).std(ddof=1)/np.sqrt(5))
        for i, name in enumerate(a.SEEDS):
            delta = np.delete(m[:, :5, i], i, axis=1).mean(1)-d[:, i]
            self.assertAlmostEqual(r['by_seed'][name]['self_gain']['gain'], delta.mean())

    def test_relabeling_includes_identity_and_ties(self):
        for tied, count in [(1, 1), (3, 6), (4, 24), (5, 120)]:
            costs = 1-np.eye(5, dtype=int)
            costs[:tied, :tied] = 0
            r = a.relabeling(costs)
            self.assertEqual(r['assignments'], 120)
            self.assertEqual(r['as_good'], count)
            self.assertEqual(r['ties'], count)
            self.assertEqual(r['p'], count/120)
            self.assertEqual(r['supported'], count <= 6)
        # Pure chooser and decoder effects cannot create an identity effect.
        additive = np.arange(5)[:, None]*3+np.arange(5)
        self.assertEqual(a.relabeling(additive)['as_good'], 120)

    def test_primary_and_secondary_are_separate(self):
        row = batch(4)
        with patch.object(a, 'BATCHES', 1), patch.object(a, 'BATCH', 4):
            r = a.summarize([row], 4)
            self.assertEqual(r['self_gain']['gain'], 10)
            self.assertEqual(r['pooled']['design']['gain'], 1)
            self.assertEqual(r['pooled']['completion']['gain'], 3)
            self.assertEqual(r['pooled']['both']['gain'], 4)
            d = a.decision(dict.fromkeys(a.FINAL, r))
            self.assertTrue(d['passed'] and d['replication'] and d['pooling'])
            row['errors'][:, 48:50] = 40, 10
            d = a.decision(dict(familiar=r, transfer=a.summarize([row], 4)))
            self.assertTrue(d['passed'])
            self.assertFalse(d['replication'] or d['pooling'])
            m = row['errors'][:, :49].reshape(4, 7, 7)
            m[:, :4, :4] = 20  # Paired effect clear, but 24 assignments tie.
            alt = a.summarize([row], 4)
            self.assertTrue(alt['self_gain']['supported'])
            self.assertFalse(a.decision(dict(familiar=r, transfer=alt))['passed'])
            with self.assertRaises(ValueError):
                a.decision(dict(familiar=r))
        with self.assertRaises(ValueError):
            a.decision(dict.fromkeys(a.FINAL, r))

    def test_strict_two_se_and_singletons(self):
        row = batch(2)
        row['errors'][:, :49].reshape(2, 7, 7)[:, range(5), range(5)] = [[28], [24]]
        r = a.summarize([row], 2)
        self.assertEqual(r['self_gain']['gain'], 4)
        self.assertEqual(r['self_gain']['se'], 2)
        self.assertFalse(r['self_gain']['supported'])
        self.assertTrue(r['relabeling']['supported'])
        self.assertNotIn('self_gain', r['groups']['global'])
        row['global_pair'][:] = False
        row['errors'][:] = 0
        r = a.summarize([row], 2)
        self.assertNotIn('global', r['groups'])
        self.assertIsNone(r['self_gain']['relative'])
        self.assertEqual(r['relabeling']['p'], 1)

    def test_invalid_records(self):
        for k, ix, value in [('overlap', (0, 0, 0), 100), ('overlap', (0, 1, 2), 10),
                             ('first', (0, 0), 30), ('command', (0, 0), False),
                             ('errors', (0, 0), 9300), ('new_links', (0, 0), 143)]:
            row = batch(4)
            row[k][ix] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                a.summarize([row], 4)
        row = batch(4)
        row['command'][:, :7] = False
        with self.assertRaises(ValueError):
            a.summarize([row], 4)
        for bad in [dict(batch(4), link_errors=np.zeros((4, 53), int)),
                    dict(batch(4), last=np.zeros((4, 54))), batch(2), {}]:
            with self.assertRaises(ValueError):
                a.summarize([bad], 4)
