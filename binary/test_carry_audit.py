"""061–063. Synthetic paired results, including tampering and checkpoint checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import carry_audit as audit
from carry_experiment import SUITE
from glide_experiment import fingerprint
from night_store import checkpoint, write


class OutcomeAudit(unittest.TestCase):
    def setUp(self):
        study = '062'
        self.cfg = cfg = SUITE.settings(study, 'pilot')
        cfg['base'] = 15013000
        rows = []
        for i in range(2):
            cells = {g: {m: ('01', '10')[i]*8 for m in methods}
                     for g, methods in SUITE.groups(study).items()}
            rows.append(dict(study=study, base=cfg['base']+i*cfg['stride'], outcomes=cells))
        self.model = deepcopy(rows[0])
        self.plan = dict(smoke={'status': 'ready'})
        columns = SUITE.columns(study)
        self.summary = dict(identity=dict(settings=cfg), status='complete', completed=2,
                            plan=fingerprint(self.plan), model_digest=fingerprint(self.model),
                            block_digests=['a', 'b'], score_columns=columns,
                            denominators=[16]*len(columns), block_scores=[[8]*len(columns)]*2)
        self.evidence = dict(blocks=rows, digest=fingerprint(rows),
                             model_digest=fingerprint(self.model),
                             summary_digest=fingerprint(self.summary))

    def test_order_format_and_counts(self):
        verify = audit.verify_evidence
        self.assertEqual(verify(self.summary, self.model, self.evidence), self.evidence['blocks'])
        for bits in ('01'*8, '1'*16, '10'*7, '1x'*8, [1, 0]*8):
            fake = deepcopy(self.evidence)
            fake['blocks'][1]['outcomes']['all']['binary'] = bits
            # A reordering preserves the count but changes the recorded digest.
            if bits != '01'*8:
                fake['digest'] = fingerprint(fake['blocks'])
            with self.assertRaises(ValueError):
                verify(self.summary, self.model, fake)
        for index in (0, 1):
            fake = deepcopy(self.evidence)
            fake['blocks'][index]['base'] += 1
            fake['digest'] = fingerprint(fake['blocks'])
            with self.assertRaises(ValueError):
                verify(self.summary, self.model, fake)

    def test_export_checks_checkpoints_and_never_overwrites(self):
        with (TemporaryDirectory() as tmp, patch.object(audit, 'RUNS', Path(tmp).resolve()),
              patch.object(audit, 'validate', return_value=self.cfg)):
            folder = audit.RUNS/'test'
            write(folder/'model.json', self.model)
            write(folder/'summary.json', self.summary)
            write(folder/'smoke.json', self.plan['smoke'])
            checkpoint(folder/'plan.gz', self.plan)
            for i, model in enumerate(self.evidence['blocks']):
                data = dict(study='062', base=model['base'], model=model, n=16,
                            comparisons=16*SUITE.costs('062'), fixture='ab'[i],
                            scores=self.summary['block_scores'][i], sizes=self.summary['denominators'])
                item = dict(index=i, plan=self.summary['plan'], data=data)
                checkpoint(folder/f'block-{i:04d}.gz', item)
            with patch.object(SUITE.__class__, 'block', side_effect=AssertionError('Replay')):
                audit.collect(folder, None)
                self.assertEqual(audit._read(folder/'evidence.json'), self.evidence)
                with self.assertRaises(FileExistsError):
                    audit.collect(folder, None)
            item['data']['fixture'] = 'wrong'
            checkpoint(folder/'block-0001.gz', item)
            with self.assertRaises(ValueError):
                audit.collect(folder, None)


if __name__ == '__main__':
    unittest.main()
