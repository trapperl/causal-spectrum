"""065. Synthetic, hand-scored displacement and checkpoint tests."""
from base64 import b64encode
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import travel_audit as audit
from glide_experiment import fingerprint
from night_store import checkpoint, write
from travel_experiment import SUITE


def encode(*values):
    return b64encode(pack('<8h', *values)*16).decode()


ZERO = encode(*[0]*8)


class TravelAudit(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg = dict(study='065', base=15_110_032, stride=100, machines=16, blocks=2)
        columns = SUITE.columns('065')
        rows, counts = [], []
        patterns = [
            (encode(100, 0, -100, 0, 200, 0, 0, -200), {'response', 'direction'}),
            (encode(200, 0, 200, 0, 0, 0, 0, 0), {'joint', 'trajectory', 'direction'}),
        ]
        for i, (pred, failed) in enumerate(patterns):
            predictions = dict.fromkeys(SUITE.groups('065')['joint'], ZERO)
            fixed = encode(0, 0, 0, 0, 100, -100, 100, -100) if i == 0 else pred
            predictions.update(packed=pred, direction_only=pred, fixed_gap=fixed)
            rows.append(dict(study='065', base=cfg['base']+cfg['stride']*i,
                             observed=ZERO, predictions=predictions))
            methods = {'packed', 'direction_only'}
            if i == 1:
                methods.add('fixed_gap')
            counts.append([0 if g in failed and m in methods else 16
                           for g, m in (name.split('/') for name in columns)])
        self.model = deepcopy(rows[0])
        self.plan = dict(smoke={'status': 'ready'})
        self.summary = dict(identity=dict(settings=cfg), status='complete', completed=2,
                            plan=fingerprint(self.plan), model_digest=fingerprint(self.model),
                            block_digests=['a', 'b'], score_columns=columns,
                            denominators=[16]*len(columns), block_scores=counts)
        self.evidence = dict(blocks=rows, digest=fingerprint(rows),
                             model_digest=fingerprint(self.model), metrics=audit.metrics(rows, 16),
                             summary_digest=fingerprint(self.summary))

    def test_thresholds_paired_errors_and_gaps(self):
        rows = audit.verify_evidence(self.summary, self.model, self.evidence)
        self.assertEqual(rows, self.evidence['blocks'])
        expected = dict(near=(75, 25), late=(50, 50), gap=(50, 50), late_gap=(100, 100))
        for group, (mean, se) in expected.items():
            by = self.evidence['metrics'][group]
            self.assertEqual(by['packed'], dict(mae=mean, gain=0, se=0))
            self.assertEqual(by['floating']['mae'], 0)
            self.assertEqual(by['floating']['gain'], -mean)
            self.assertAlmostEqual(by['floating']['se'], se)
        # The maximum possible gap error is too large even for unsigned 16 bits.
        rows[0]['observed'] = encode(-32768, -32768, 32767, 32767, 0, 0, 0, 0)
        rows[0]['predictions']['floating'] = encode(32767, 32767, -32768, -32768, 0, 0, 0, 0)
        extremes = audit.metrics([rows[0]]*2, 16)
        self.assertEqual(extremes['near']['floating']['mae'], 65535)
        self.assertEqual(extremes['gap']['floating']['mae'], 131070)

    def test_reject_broken_data_and_controls(self):
        for data in (None, ZERO[4:], '!' + ZERO[1:], b64encode(bytes(257)).decode()):
            with self.assertRaises(ValueError):
                audit.decode(data, 16)
        varied = b64encode(pack('<8h', 1, 0, 1, 0, 0, 0, 0, 0)+bytes(15*16)).decode()
        for method, bad in [('direction_only', encode(200, 0, 200, 0, 0, 0, 0, 1)),
                            ('fixed_gap', encode(198, 0, 202, 0, 0, 0, 0, 0)),
                            ('fixed_gap', encode(202, 0, 202, 0, 0, 0, 0, 0)),
                            ('no_action', encode(0, 0, 0, 1, 0, 0, 0, 0)), ('action_only', varied),
                            ('floating', encode(0, 0, 0, 0, 201, 0, 0, 0))]:
            fake = deepcopy(self.evidence)
            fake['blocks'][1]['predictions'][method] = bad
            fake['digest'] = fingerprint(fake['blocks'])
            with self.assertRaisesRegex(ValueError, 'control predictions|Incorrect scores'):
                audit.verify_evidence(self.summary, self.model, fake)
        self.evidence['metrics']['gap']['floating']['se'] += 1
        with self.assertRaisesRegex(ValueError, 'paired error'):
            audit.verify_evidence(self.summary, self.model, self.evidence)

    def test_checkpoint_export_without_replay(self):
        with (TemporaryDirectory() as tmp, patch.object(audit, 'RUNS', Path(tmp).resolve()),
              patch.object(audit, 'validate', return_value=self.cfg),
              patch.object(SUITE.__class__, 'block', side_effect=AssertionError('Replay')),
              redirect_stdout(StringIO())):
            folder = audit.RUNS/'test'
            write(folder/'model.json', self.model)
            write(folder/'summary.json', self.summary)
            write(folder/'smoke.json', self.plan['smoke'])
            checkpoint(folder/'plan.gz', self.plan)
            for i, model in enumerate(self.evidence['blocks']):
                data = dict(study='065', base=model['base'], model=model, n=16,
                            comparisons=16*SUITE.costs('065'), fixture='ab'[i],
                            scores=self.summary['block_scores'][i], sizes=self.summary['denominators'])
                item = dict(index=i, plan=self.summary['plan'], data=data)
                checkpoint(folder/f'block-{i:04d}.gz', item)
            audit.collect(folder, None)
            self.assertEqual(audit._read(folder/'evidence.json'), self.evidence)
            with self.assertRaises(FileExistsError):
                audit.collect(folder, None)
            data['fixture'] = 'changed'
            checkpoint(folder/'block-0001.gz', item)
            with self.assertRaisesRegex(ValueError, 'Checkpoint mismatch'):
                audit.collect(folder, None)


if __name__ == '__main__':
    unittest.main()
