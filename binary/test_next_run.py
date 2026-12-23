"""079–082. Development gates and runtime projections."""
from pathlib import Path
import unittest
from unittest.mock import patch

import next_run as runner


class Runner(unittest.TestCase):
    def test_reserved_stages(self):
        for study in runner.TASKS:
            for stage, device in [('full','cpu'),('review','cpu'),('pilot','cuda'),('smoke','cuda')]:
                with self.assertRaises(ValueError):
                    runner.execute(study, stage, device, Path('runs/unused'), 'development')
        seeds = {runner.seed_for(k, s) for k in runner.TASKS for s in ('smoke','pilot','full')}
        self.assertEqual(len(seeds), 12)

    def test_projection_and_guards(self):
        second = 10**9
        model = dict(fit_ns=dict(cpu=second), predict_ns=dict(cpu=second))
        row = dict(study='080', duration_ns=4*second, search_ns=second,
                   models=dict(baseline=model))
        self.assertEqual(runner.projection(row), 30+int(1.5*(8+60+80+10)))
        row['models'] = dict(shared=model)
        self.assertEqual(runner.projection(row), 30+int(1.5*(8+8+10+10)))
        row['duration_ns'] = 1
        with self.assertRaises(ValueError):
            runner.projection(row)
        with patch.object(runner, 'verify'):
            runner.check_smoke('079', dict(estimated_full_seconds=300), {})
            with self.assertRaises(ValueError):
                runner.check_smoke('079', dict(estimated_full_seconds=301), {})

    def test_review_checks_linkage(self):
        smoke = {'estimated_full_seconds': 100}
        full = dict(smoke_sha256='bad', result={'decision':dict(passed=False)},
                    models={'learned':{'vote_entries':25}})
        with patch.object(runner, 'verify'):
            with self.assertRaises(ValueError):
                runner.review('081', smoke, full, {})
            full['smoke_sha256'] = runner.base.digest(smoke)
            review = runner.review('081', smoke, full, {})
        self.assertFalse(review['decision']['passed'])
        self.assertEqual(review['active_votes_checked'], 25)
