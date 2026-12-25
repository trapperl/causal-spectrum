"""138. Training and practice checks only."""
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

import numpy as np

import run138 as run
import study138 as s
import train138 as train


class Matched(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, cls.old, cls.models, _ = train.load(train.OUT)
        cls.weights = cls.table, cls.old, cls.models
        cls.args = run.inputs(run.PILOT, 'mixed', 0)
        cls.row = s.evaluate(*cls.args, *cls.weights)

    def test_distinct_streams(self):
        roots = list(run.PILOT.values())+list(run.FINAL_ROOTS.values())
        self.assertEqual(len(set(roots)), 14)
        self.assertFalse(set(roots) & (set(s.a.ROOTS.values()) | set(train.W.ROOTS.values())))
        with self.assertRaises(ValueError):
            run.inputs(run.PILOT, 'mixed', -1)

    def test_matches_137_practice(self):
        for old, new in [('practice', 'mixed'), ('stress', 'novel')]:
            e, p, _ = s.a.inputs(old, 0)
            copy, proxies = run.inputs({new: s.a.ROOTS[old]}, new, 0)
            for name in vars(e):
                np.testing.assert_array_equal(getattr(e, name), getattr(copy, name))
            for x, y in zip(p, proxies, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_training_target(self):
        args = train.W.inputs(train.W.TRAIN, 0)
        row = s.evaluate(*args[:2], self.table, self.old)
        original = s.a.study136.evaluate(*args, self.table)
        np.testing.assert_array_equal(row['errors'], original['errors'][:, [3, 2]])
        np.testing.assert_array_equal(row['features'][:, :14], original['z'])
        self.assertEqual(row['features'].shape, (32, 17))
        with self.assertRaises(ValueError):
            train.fit([row], self.old)

    def test_old_allocations_and_outcomes(self):
        old = s.a.evaluate(*self.args, np.zeros(32, int), self.table, self.old)
        for key in ('learned', 'disagreement'):
            np.testing.assert_array_equal(self.row['use'][:, s.RULES.index(key)],
                                          old['use'][:, s.a.RULES.index(key)])
        np.testing.assert_array_equal(self.row['errors'], old['errors'])

    def test_no_private_future(self):
        e, proxies = self.args
        b = e.boards.copy()
        b[:, 4] = ~b[:, 4]
        other = replace(e, start=~e.start, commands=1-e.commands, boards=b)
        new = s.evaluate(other, proxies, *self.weights)
        np.testing.assert_array_equal(self.row['use'], new['use'])
        self.assertFalse(np.array_equal(self.row['errors'], new['errors']))

    def test_reference_and_nesting(self):
        other = s.evaluate(*self.args, *self.weights, reference=True)
        self.assertEqual(self.row['digest'], other['digest'])
        use = self.row['use']
        self.assertFalse((use[:-1] & ~use[1:]).any())
        self.assertTrue((use.sum(-1) == np.array([8, 16, 24])[:, None]).all())

    def test_reject_changed_weights_and_overwrite(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            doc = json.loads((train.OUT/'model.json').read_bytes())
            doc['result']['models']['augmented']['mean'] += 1
            (out/'model.json').write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                train.load(out)
            with self.assertRaises(ValueError):
                train.run(out)
            (out/'summary.json').write_text('existing')
            with self.assertRaises(ValueError):
                run.run(out)
