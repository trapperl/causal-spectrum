"""064. Synthetic paired outcome audit with no simulation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import direct_audit as audit
from direct_experiment import SUITE
from glide_experiment import fingerprint
from night_store import checkpoint, write


class DirectAudit(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg = dict(study='064', base=15_100_032, stride=100, machines=16, blocks=2)
        columns = SUITE.columns('064')
        rows = []
        errors = [0, 1, 2, 4, 8, 5, 240, 255]*2
        for i in range(cfg['blocks']):
            actual = 0x3c+i
            pred = bytes(d ^ actual for d in errors).hex()
            rows.append(dict(study='064', base=cfg['base']+cfg['stride']*i,
                             observed=bytes([actual]*16).hex(),
                             predictions=dict.fromkeys(SUITE.groups('064')['joint'], pred)))
        self.model = dict(rows[0], outcomes=audit.outcomes(rows[0], 16))
        self.plan = dict(smoke={'status': 'ready'})
        counts = [self.model['outcomes'][g][m].count('1') for g, m in (k.split('/') for k in columns)]
        self.summary = dict(identity=dict(settings=cfg), status='complete', completed=2,
                            plan=fingerprint(self.plan), model_digest=fingerprint(self.model),
                            block_digests=['a', 'b'], score_columns=columns,
                            denominators=[16]*len(columns), block_scores=[counts, counts])
        self.evidence = dict(blocks=rows, digest=fingerprint(rows),
                             model_digest=fingerprint(self.model),
                             summary_digest=fingerprint(self.summary))

    def test_bit_order_and_effect(self):
        expected = dict(joint='10000010', shoulder='10101010', elbow='11010110',
                        left='10011010', right='11100010', later='11111100',
                        effect='10000111', trajectory='10000000')
        for g, bits in expected.items():
            self.assertEqual(self.model['outcomes'][g]['packed'], bits*2)
        self.assertEqual(audit.verify_evidence(self.summary, self.model, self.evidence),
                         self.evidence['blocks'])

    def test_reject_corrupt_or_misaligned_predictions(self):
        for data in ('0'*32, '  '*16, 'z'*32, ['00']*16, '11'*15):
            fake = deepcopy(self.evidence)
            fake['blocks'][1]['predictions']['packed'] = data
            fake['digest'] = fingerprint(fake['blocks'])
            with self.assertRaises(ValueError):
                audit.verify_evidence(self.summary, self.model, fake)
        fake = deepcopy(self.evidence)
        fake['blocks'].reverse()
        with self.assertRaises(ValueError):
            audit.verify_evidence(self.summary, self.model, fake)

    def test_export_cross_checks_outcomes_without_replay(self):
        with (TemporaryDirectory() as tmp, patch.object(audit, 'RUNS', Path(tmp).resolve()),
              patch.object(audit, 'validate', return_value=self.cfg),
              patch.object(SUITE.__class__, 'block', side_effect=AssertionError('Replay'))):
            folder = audit.RUNS/'test'
            write(folder/'model.json', self.model)
            write(folder/'summary.json', self.summary)
            write(folder/'smoke.json', self.plan['smoke'])
            checkpoint(folder/'plan.gz', self.plan)
            for i, row in enumerate(self.evidence['blocks']):
                model = dict(row, outcomes=audit.outcomes(row, 16))
                data = dict(study='064', base=row['base'], model=model, n=16,
                            comparisons=16*SUITE.costs('064'), fixture='ab'[i],
                            scores=self.summary['block_scores'][i], sizes=self.summary['denominators'])
                item = dict(index=i, plan=self.summary['plan'], data=data)
                checkpoint(folder/f'block-{i:04d}.gz', item)
            audit.collect(folder, None)
            self.assertEqual(audit._read(folder/'evidence.json'), self.evidence)
            with self.assertRaises(FileExistsError):
                audit.collect(folder, None)
            # Swapping bodies preserves the joint total but breaks the action pairing.
            bits = model['outcomes']['joint']['packed']
            model['outcomes']['joint']['packed'] = bits[::-1]
            checkpoint(folder/'block-0001.gz', item)
            with self.assertRaisesRegex(ValueError, 'Inconsistent outcome bits'):
                audit.collect(folder, None)


if __name__ == '__main__':
    unittest.main()
