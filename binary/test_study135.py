"""135. Decoder invariants, independent scoring and preregistered decisions."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

import assess135
import except135 as rule
import reference135
import study134
import study135 as s


class Decode(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = s.bridge131.load_table()

    def test_sparse_boundary_and_sign_symmetry(self):
        k = np.zeros((6, 24, 24, 2), bool)
        x = np.zeros_like(k)
        for i, (w, m) in enumerate([(15, 1), (16, 1), (16, 2), (16, 3), (24, 0), (24, 21)]):
            k[i, 0, :w] = True
            x[i, 0, :m, 1] = True
        out, info = rule.complete(k, x, self.table)
        np.testing.assert_array_equal(info['eligible'], [False, True, True, False, False, True])
        flipped = x.copy()
        flipped[..., 1] ^= k[..., 1]
        _, other = rule.complete(k, flipped, self.table)
        for key in ['eligible', 'clustered', 'minority']:
            np.testing.assert_array_equal(info[key], other[key])
        np.testing.assert_array_equal(out & k[:, None], np.broadcast_to(x[:, None], out.shape))

    def test_local_seams_and_ties(self):
        k = np.zeros((2, 24, 24), bool)
        k[:, [0, 0, 1, 23], [1, 23, 0, 0]] = True
        sign = k.copy()
        sign[:, 1, 0] = False
        sign[0, 23, 0] = False
        np.testing.assert_array_equal(rule.local_vote(k, sign)[:, 0, 0], [False, True])
        np.testing.assert_array_equal(rule.vicinity(sign), reference135.vicinity(sign))
        lone = np.zeros_like(k)
        lone[:, 0, 0] = True
        self.assertEqual(int(rule.vicinity(lone)[0].sum()), 49)
        self.assertTrue(rule.vicinity(lone)[:, 21, 21].all())

    def test_private_future_and_unread_signs_do_not_change_prediction(self):
        e, p, _ = s.world.inputs('dust', 0, 6)
        *_, k, x = s.observe(e, p, self.table)
        copy = replace(e, labels=e.labels ^ ~k, start=np.roll(e.start, 5, axis=-1),
                       commands=1-e.commands)
        *_, k2, x2 = s.observe(copy, p, self.table)
        np.testing.assert_array_equal([k, x], [k2, x2])
        np.testing.assert_array_equal(rule.complete(k, x, self.table)[0],
                                      rule.complete(k2, x2, self.table)[0])

    def test_unchanged_original(self):
        for stream in s.world.PILOT:
            e, p, mask = s.world.inputs(stream, 1, 5)
            old = study134.evaluate(e, p, None, self.table)[0]
            new = s.evaluate(e, p, mask, self.table)[0]
            for name in old.keys() & new.keys():
                np.testing.assert_array_equal(new[name][:, 0], old[name][:, 2])

    def test_reference_and_controls(self):
        for split in s.world.PILOT:
            args = (*s.world.inputs(split, 0, 8), self.table)
            row = s.evaluate(*args)
            ref = s.evaluate(*args, reference=True)
            self.assertEqual(row[2:], ref[2:])
            e, p, *_ = args
            *_, k, x = s.observe(e, p, self.table)
            maps, info = rule.complete(k, x, self.table)
            _, minority, _ = rule.evidence(k, x)
            near = reference135.vicinity(minority)[..., None]
            np.testing.assert_array_equal(maps[:, 2], np.where(near, maps[:, 0], maps[:, 1]))
            np.testing.assert_array_equal(maps[:, 5], np.where(info['clustered'][:, None, None, None],
                                                               maps[:, 0], maps[:, 1]))

    def test_matched_grouping(self):
        a = s.evaluate(*s.world.inputs('dust', 2, 4), self.table)
        b = s.evaluate(*s.world.inputs('block', 2, 4), self.table)
        c = s.evaluate(*s.world.inputs('block', 3, 4), self.table)
        self.assertEqual(assess135.matched([a], [b])['interaction']['n'], 4)
        with self.assertRaises(ValueError):
            assess135.matched([a], [c])

    def test_decision_requires_all_seven_checks(self):
        def make():
            return {key: dict(worlds=s.world.BATCHES[key]*s.world.BATCH,
                              totals=dict(spatial=dict(errors=101), original=dict(errors=100)),
                              vs={k: dict(supported=True) for k in rule.ARMS})
                    for key in s.world.PILOT}
        self.assertTrue(assess135.decision(make(), True)['passed'])
        for stream in ('pilot', 'stress', 'block'):
            record = make()
            record[stream]['totals']['spatial']['errors'] += 1
            self.assertFalse(assess135.decision(record, True)['passed'])
        for stream, control in [('spot', 'original'), ('dust', 'original'), ('dust', 'neighborhood'),
                                ('block', 'count')]:
            record = make()
            record[stream]['vs'][control]['supported'] = False
            self.assertFalse(assess135.decision(record, True)['passed'])
        with self.assertRaises(ValueError):
            assess135.decision(make())
