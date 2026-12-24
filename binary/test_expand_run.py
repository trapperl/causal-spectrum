"""085–086. One-shot stages, projection limits, smoke evidence and result linkage."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import expand_run as runner


class Runner(unittest.TestCase):
    def test_reserved_stages(self):
        for study in runner.TASKS:
            for stage, device in [('full','cpu'), ('review','cpu'), ('pilot','cuda'),
                                  ('smoke','cuda'), ('full','cuda'), ('review','cuda')]:
                with self.assertRaises(ValueError):
                    runner.execute(study, stage, device, Path('runs/unused'), 'development')
        for study, full in [('085',18500000), ('086',18600000)]:
            self.assertEqual([runner.seed_for(study,s) for s in ('smoke','pilot','full')],
                             [full-200, 15200000+int(study), full])

    def test_projection(self):
        second = 10**9
        model = dict(fit_ns=dict(cpu=second, cuda=second), predict_ns=dict(cpu=2*second,cuda=second))
        row = dict(study='085', duration_ns=6*second, search_ns=0, models=dict(reader=model))
        self.assertEqual(runner.projection(row), math.ceil(30+1.5*(2*28+3*7+18)))
        row.update(study='086', duration_ns=7*second, search_ns=second)
        self.assertEqual(runner.projection(row), math.ceil(30+1.5*(1+2*8+3+16)))
        row['duration_ns'] = 5*second
        with self.assertRaises(ValueError):
            runner.projection(row)

    def test_limits(self):
        with patch.object(runner, 'verify'):
            runner.check_smoke('085', dict(estimated_full_seconds=600), {})
            with self.assertRaises(ValueError):
                runner.check_smoke('085', dict(estimated_full_seconds=601), {})
        self.assertEqual(runner.STAGE_TIMEOUT,690)
        with self.assertRaisesRegex(TimeoutError, '690'):
            runner.expired()

    def test_fixture_covers_endpoints(self):
        for study in runner.TASKS:
            extra = dict(evidence_sha256='a'*64)
            model = dict(votes_sha256='e'*64, fit_ns={'cpu':10}, predict_ns={'cpu':20})
            row = dict(study=study, stage='smoke', seed=runner.seed_for(study,'smoke'),
                       result=dict(train=101,test=80,**extra), models={'x':model}, selection=[])
            reference = runner.fingerprint(row)
            model['fit_ns']['cpu'] += 3
            row['result']['rollout_ns'] = 42
            self.assertEqual(reference,runner.fingerprint(row))
            for key in extra:
                with patch.dict(row['result'], {key:None}):
                    self.assertNotEqual(reference,runner.fingerprint(row))
            model['votes_sha256'] = 'f'*64
            self.assertNotEqual(reference,runner.fingerprint(row))

    def test_review_checks_linkage(self):
        smoke = {'estimated_full_seconds': 100}
        full = dict(smoke_sha256='bad', result={'decision':dict(passed=False)},
                    models={'learned':{'vote_entries':25}})
        with patch.object(runner, 'verify'):
            with self.assertRaises(ValueError):
                runner.review('086', smoke, full, {})
            full['smoke_sha256'] = runner.base.digest(smoke)
            review = runner.review('086', smoke, full, {})
        self.assertFalse(review['decision']['passed'])
        self.assertEqual(review['active_votes_checked'], 25)
