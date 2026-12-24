"""090–092. Reserve scoring and bind the suite, smoke and result to a single run."""
import unittest
from pathlib import Path
from unittest.mock import patch

import continual_run as r


class Runner(unittest.TestCase):
    def test_stages_and_seeds(self):
        for study,full in [('090',19000000),('091',19100000),('092',19200000)]:
            self.assertEqual([r.seed_for(study,s) for s in ('pilot','smoke','full')],
                             [15200000+int(study),full-200,full])
            for stage,device in [('full','cpu'),('review','cpu'),('pilot','cuda'),
                                 ('smoke','cuda'),('full','cuda'),('review','cuda')]:
                with self.assertRaises(ValueError):
                    r.execute(study,stage,device,Path('runs/invalid'),'development')

    def test_estimates_and_timeouts(self):
        second = 10**9
        model = dict(fit_ns=dict(cpu=second,cuda=second),predict_ns=dict(cpu=second))
        for study,factor in [('090',11),('091',8),('092',8)]:
            row = dict(study=study,search_ns=second,duration_ns=6*second,models={'m':model})
            self.assertEqual(r.projection(row),30+1.5*(1+16+1+factor*2))
            row['duration_ns'] = 3*second
            with self.assertRaises(ValueError):
                r.projection(row)
        with patch.object(r,'verify'):
            r.check_smoke('090',dict(estimated_full_seconds=420),{})
            with self.assertRaises(ValueError):
                r.check_smoke('090',dict(estimated_full_seconds=421),{})
        with self.assertRaisesRegex(TimeoutError,'500'):
            r.expired()

    def test_review_links_and_reports_misses(self):
        smoke = dict(estimated_full_seconds=60)
        full = dict(smoke_sha256='bad',result=dict(decision=dict(passed=False)),
                    models={'conditional':dict(vote_entries=531441)})
        with patch.object(r,'verify'):
            with self.assertRaisesRegex(ValueError,'linkage'):
                r.review('092',smoke,full,{})
            full['smoke_sha256'] = r.base.digest(smoke)
            review = r.review('092',smoke,full,{})
            self.assertFalse(review['decision']['passed'])
            self.assertEqual(review['summary_sha256'],r.base.digest(full))
