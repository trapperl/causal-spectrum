"""087–089. Reproducibility, stop rules and independent scoring records."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import adapt_run as runner


class Runner(unittest.TestCase):
    def test_seed_separation(self):
        self.assertEqual(set(runner.TASKS), {'087','088','089'})
        seeds = set()
        for study in runner.TASKS:
            full = (int(study)+100)*100_000
            triple = [runner.seed_for(study,s) for s in ('pilot','smoke','full')]
            self.assertEqual(triple, [15_200_000+int(study), full-200, full])
            seeds.update(triple)
        self.assertEqual(len(seeds), 9)

    def test_reserved_stages(self):
        for study in runner.TASKS:
            for stage, device in [('full','cpu'), ('review','cpu'), ('pilot','cuda'),
                                  ('smoke','cuda'), ('full','cuda'), ('review','cuda'),
                                  ('typo','cpu'), ('smoke','other')]:
                with self.assertRaises(ValueError):
                    runner.execute(study, stage, device, Path('runs/unused'), 'development')

    def test_cost_components(self):
        second = 10**9
        model = dict(fit_ns=dict(cpu=second,cuda=second), predict_ns=dict(cpu=2*second,cuda=second))
        row = dict(study='088', duration_ns=7*second, search_ns=second, models=dict(m=model))
        self.assertEqual(runner.projection(row), 30+1.5*(1+2*8+3+8))
        row.update(study='087',search_ns=0,duration_ns=6*second)
        self.assertEqual(runner.projection(row), math.ceil(30+1.5*(2*26+3*7+18)))
        row['duration_ns'] = 4*second
        with self.assertRaises(ValueError):
            runner.projection(row)

    def test_limits(self):
        with patch.object(runner, 'verify'):
            runner.check_smoke('089', dict(estimated_full_seconds=420), {})
            with self.assertRaises(ValueError):
                runner.check_smoke('089', dict(estimated_full_seconds=421), {})
        self.assertEqual(runner.STAGE_TIMEOUT,500)
        with self.assertRaisesRegex(TimeoutError, '500'):
            runner.expired()

    def test_smoke_binds_predictions_and_inputs(self):
        model = dict(votes_sha256='e'*64, fit_ns={'cpu':10}, predict_ns={'cpu':20})
        r = dict(study='089', stage='smoke', seed=runner.seed_for('089','smoke'),
                 result=dict(train=101,test=80,evidence_sha256='a'*64),
                 models={'x':model}, selection=[{'seed':3}])
        h = runner.fingerprint(r)
        model['fit_ns']['cpu'] += 10
        self.assertEqual(h,runner.fingerprint(r))
        for obj,key in [(r,'seed'),(r,'selection'),(r['result'],'evidence_sha256'),
                        (model,'votes_sha256'),(r['result'],'train')]:
            with patch.dict(obj, {key:None}):
                self.assertNotEqual(h,runner.fingerprint(r))

    def test_review_accepts_negative_result_only_with_linkage(self):
        smoke = {'estimated_full_seconds':100}
        full = dict(smoke_sha256='bad', result={'decision':dict(passed=False)},
                    models={'x':{'vote_entries':25},'y':{'vote_entries':11}})
        with patch.object(runner, 'verify') as verify:
            with self.assertRaisesRegex(ValueError,'linkage'):
                runner.review('087', smoke, full, {})
            full['smoke_sha256'] = runner.base.digest(smoke)
            rec = runner.review('087', smoke, full, {})
        self.assertEqual([c.args[2] for c in verify.call_args_list],['smoke','full']*2)
        self.assertFalse(rec['decision']['passed'])
        self.assertEqual(rec['active_votes_checked'],36)
        self.assertEqual(rec['summary_sha256'],runner.base.digest(full))
