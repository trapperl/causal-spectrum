"""093–095. Scoring isolation, runtime guards and independent result checks."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import extend_run as r


class Runner(unittest.TestCase):
    def test_reserved_stages_and_seeds(self):
        seeds = []
        for study,full in [('093',19300000),('094',19400000),('095',19500000)]:
            trio = [r.seed_for(study,s) for s in ('pilot','smoke','full')]
            self.assertEqual(trio,[15200000+int(study),full-200,full])
            seeds.extend(trio)
            for stage,device in [('full','cpu'),('review','cpu'),('pilot','cuda'),
                                 ('smoke','cuda'),('full','cuda'),('review','cuda')]:
                with self.assertRaises(ValueError):
                    r.execute(study,stage,device,Path('runs/invalid'),'development')
        self.assertEqual(len(set(seeds)),9)

    def test_runtime_projection(self):
        second = 10**9
        model = dict(fit_ns=dict(cpu=second,cuda=second),predict_ns=dict(cpu=second))
        for study,(sel,fit,pred,etc) in r.RATIOS.items():
            row = dict(study=study,search_ns=second,duration_ns=6*second,models={'m':model})
            self.assertEqual(r.projection(row), math.ceil(30+1.5*(sel+2*fit+pred+2*etc)))
            row['duration_ns'] = 3*second
            with self.assertRaises(ValueError):
                r.projection(row)
        with patch.object(r,'verify'):
            r.check_smoke('095',dict(estimated_full_seconds=420),{})
            with self.assertRaises(ValueError):
                r.check_smoke('095',dict(estimated_full_seconds=421),{})
        with self.assertRaisesRegex(TimeoutError,'500'):
            r.expired()

    def test_no_repeat_after_partial_run(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'smoke.json').write_text('{}')
            (folder/'started').touch()
            with patch.object(r.base,'folder_for',return_value=folder), \
                    patch.object(r,'identity',return_value={}),patch.object(r,'check_smoke'), \
                    patch.object(r,'run') as run:
                with self.assertRaises(FileExistsError):
                    r.execute('094','full','cuda',folder,'f'*40)
                run.assert_not_called()

    def test_fingerprint_binds_evidence_and_positions(self):
        row = dict(study='095',stage='smoke',seed=19499800,selection=[{'selected':[2]}],
                   models={'a':dict(fit_ns={'cpu':32},votes_sha256='b'*64)},
                   result=dict(train=100,test=44,evidence_sha256='1'*64))
        original = r.fingerprint(row)
        row['models']['a']['fit_ns']['cpu'] += 99
        self.assertEqual(original,r.fingerprint(row))
        for obj,key in [(row,'selection'),(row['result'],'evidence_sha256'),
                        (row['models']['a'],'votes_sha256')]:
            with patch.dict(obj,{key:None}):
                self.assertNotEqual(original,r.fingerprint(row))

    def test_review_accepts_misses_and_rejects_unlinked_full(self):
        smoke = dict(estimated_full_seconds=60)
        full = dict(smoke_sha256='bad',result=dict(decision=dict(passed=False)),
                    models={'x':dict(vote_entries=29),'y':dict(vote_entries=8)})
        with patch.object(r,'verify') as check:
            with self.assertRaisesRegex(ValueError,'linkage'):
                r.review('095',smoke,full,{})
            full['smoke_sha256'] = r.base.digest(smoke)
            review = r.review('095',smoke,full,{})
            self.assertFalse(review['decision']['passed'])
            self.assertEqual(review['summary_sha256'],r.base.digest(full))
            self.assertEqual(review['active_votes_checked'],37)
            self.assertEqual([c.args[2] for c in check.call_args_list],['smoke','full']*2)
