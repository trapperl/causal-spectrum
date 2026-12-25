"""130. Paired decisions, evidence boundaries and equivalence to 129 controls."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import menu129
import run130
import study130 as study
import world129 as world


class Study(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, cls.counts = study.train(2)

    def test_identical_generator_on_practice_roots(self):
        self.assertEqual(len(set(study.ROOTS.values())), len(study.ROOTS))
        self.assertFalse(set(study.ROOTS.values()) & set(world.SEEDS.values()))
        for split, old in [('pilot', 'smoke'), ('stress', 'stress')]:
            x = study.episode(split, 12, 7)
            with patch.dict(world.SEEDS, {old: study.ROOTS[split]}):
                y = world.episode(old, 12, 7)
            for field in vars(y):
                np.testing.assert_array_equal(getattr(x, field), getattr(y, field))

    def test_frozen_choice_and_129_controls(self):
        e = study.episode('stress', 5, 16)
        known, positive = study.calibration(e)
        changed = replace(e, labels=e.labels ^ ~known, start=~e.start, commands=1-e.commands)
        k, v = study.calibration(changed)
        with patch.object(study.m, 'step_np', side_effect=AssertionError('Early answer')):
            q = study.questions(known, positive, self.table)
            other = study.questions(k, v, self.table)
        np.testing.assert_array_equal(q.boards, other.boards)
        np.testing.assert_array_equal(q.commands, other.commands)
        self.assertTrue((q.commands[:, 5:] == 1).all())
        mask = study.m.observed_np(q.boards, q.commands)
        self.assertFalse((mask & known[:, None]).any())
        np.testing.assert_array_equal(mask.sum((2, 3, 4)), 144)
        for probability, arm, policy in [
                (study.reference129.neighbors(known, positive), 'vote', 'variance'),
                (study.model.infer(known, positive, self.table)[0].astype('f4')/4096, 'parity', 'variance'),
                (study.reference129.neighbors(known, positive), 'count', 'count')]:
            boards, cmds, choices = menu129.make_np(known, probability, 'smoke', 130)
            r = np.arange(len(known)), choices[policy]
            i = study.PLANS.index(arm)
            np.testing.assert_array_equal(q.commands[:, i], cmds[r])
            np.testing.assert_array_equal(q.boards[:, i], boards[r])

    def test_replies_and_independent_vote(self):
        e = study.episode('pilot', 5, 8)
        k, v = study.calibration(e)
        q = study.questions(k, v, self.table)
        y = study.m.step_np(q.boards, e.labels[:, None], q.commands)
        maps, readings = study.predict(k, v, self.table, q, y)
        mask = study.m.observed_np(q.boards, q.commands)
        np.testing.assert_array_equal(readings, mask & e.labels[:, None])
        j = study.PLANS.index('vote')
        vote = study.reference129.neighbors(k | mask[:, j], v | readings[:, j])
        np.testing.assert_array_equal(maps[:, j], vote >= .5)
        y[:, 0] = study.m.step_np(q.boards[:, 0], ~e.labels, q.commands[:, 0])
        other, _ = study.predict(k, v, self.table, q, y)
        np.testing.assert_array_equal(other[:, 1:], maps[:, 1:])
        self.assertTrue((other[:, 0] != maps[:, 0]).any())

    def test_exact_decision(self):
        for v in ([0, 0], [2, 6], [3, 5], [-1, 1, -20], [-4, -4], [0, 0, 2, 3, 7, 8]):
            p = study.paired(np.array(v))
            self.assertAlmostEqual(p['gain'], np.mean(v))
            self.assertAlmostEqual(p['se'], np.std(v, ddof=1)/np.sqrt(len(v)))
        self.assertFalse(study.paired(np.array([2, 6]))['supported'])
        self.assertTrue(study.paired(np.array([3, 5]))['supported'])
        self.assertTrue(study.paired(np.array([-8, -4]))['adverse'])
        row = study.summarize([study.evaluate(study.episode('stress', 0, 8), self.table)])
        with self.assertRaises(ValueError):
            study.decision({k: row for k in study.FINAL})

    def test_integer_model_round_trip(self):
        self.assertEqual(self.table.nbytes, 5724)
        with TemporaryDirectory(dir='.') as d:
            p = Path(d)/run130.WEIGHTS
            p.write_bytes(self.table.tobytes())
            np.testing.assert_array_equal(run130.load(p), self.table)
            p.write_bytes(bytes(self.table.nbytes))
            with self.assertRaises(ValueError):
                run130.load(p)
            p.write_bytes(b'')
            with self.assertRaises(ValueError):
                run130.load(p)
        with self.assertRaises(ValueError):
            study.train(0)
