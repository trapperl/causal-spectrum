"""068–069. Hand-scored windows, response gaps and archived trajectories."""
from base64 import b64encode
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from glide_experiment import fingerprint
import horizon_audit as audit
from horizon_experiment import SUITE
from night_store import checkpoint, write


def encode(steps, *entries):
    """Repeat one pair of synthetic trajectories over eight bodies."""
    pair = [0]*(4*steps)
    for branch, step, shoulder, elbow in entries:
        for b in ((0, 1) if branch is None else (branch,)):
            i = 2*steps*b+2*(step-1)
            pair[i:i+2] = [shoulder, elbow]
    return b64encode(pack(f'<{4*steps}h', *pair)*8).decode()


def sample(study):
    cfg = dict(study=study, base=15_140_032, stride=100, machines=16, blocks=2)
    columns = SUITE.columns(study)
    if study == '068':
        steps, commands = 8, '05f5'
        patterns = [
            (encode(8, (None, 1, 100, -100), (None, 2, -200, 0),
                    (0, 8, -100, -100), (1, 8, 100, 100)), {'step2', 'path', 'effect'}),
            (encode(8, (None, 4, 100, 100), (None, 5, 80, 80),
                    (0, 8, 100, 0), (1, 8, 200, 0)), {'step8', 'path'}),
        ]
    else:
        steps, commands = 32, '050f0f0ff5f0f0f0'
        patterns = [
            (encode(32, (None, 8, 100, -100), (None, 16, -200, 0), (None, 24, 100, -100),
                    (0, 32, -100, -100), (1, 32, 100, 100)), {'step16', 'path', 'effect'}),
            (encode(32, (None, 4, 100, 100), (None, 5, 80, 80), (0, 8, 100, 0), (1, 8, 200, 0),
                    (None, 24, 200, 200), (None, 25, 40, 40), (0, 32, 100, 0), (1, 32, 200, 0)),
             {'step8', 'step24', 'step32', 'path'}),
        ]
    rows, counts = [], []
    for i, (pred, failed) in enumerate(patterns):
        predictions = dict.fromkeys(SUITE.groups(study)['step8'], encode(steps))
        del predictions['hold']
        predictions['compact'] = pred
        rows.append(dict(study=study, base=cfg['base']+cfg['stride']*i, actions=commands*8,
                         initial=b64encode(bytes(8*32)).decode(), state_digest='a'*64,
                         observed=encode(steps), predictions=predictions))
        counts.append([0 if g in failed and m == 'compact' else 8
                       for g, m in (name.split('/') for name in columns)])
    model = deepcopy(rows[0])
    plan = dict(smoke={'status': 'ready'})
    summary = dict(identity=dict(settings=cfg), status='complete', completed=2,
                   plan=fingerprint(plan), model_digest=fingerprint(model),
                   block_digests=['a', 'b'], score_columns=columns,
                   denominators=[8]*len(columns), block_scores=counts)
    evidence = dict(blocks=rows, digest=fingerprint(rows), model_digest=fingerprint(model),
                    contrasts=audit.contrasts(rows, 16, audit.decode),
                    metrics=audit.metrics(rows, 16), blind_bound=audit.blind_bound(rows, 16),
                    summary_digest=fingerprint(summary))
    return cfg, summary, model, plan, evidence


class HorizonAudit(unittest.TestCase):
    def test_error_windows_and_signed_response(self):
        for study in ('068', '069'):
            _, summary, model, _, evidence = sample(study)
            rows = audit.verify_evidence(summary, model, evidence)
            self.assertEqual(rows, evidence['blocks'])
            expected = dict(effect=(125, 75), shoulder=(150, 50), elbow=(100, 100))
            if study == '068':
                expected.update(step1=(50, 50), step2=(50, 50), step4=(50, 50), step8=(87.5, 12.5),
                                tail=(31.875, 6.875))
            else:
                expected.update(step1=(0, 0), step2=(0, 0), step4=(50, 50), step8=(87.5, 12.5),
                                step12=(0, 0), step16=(50, 50), step20=(0, 0), step24=(150, 50),
                                step28=(0, 0), step32=(87.5, 12.5), early=(31.875, 6.875),
                                tail=(13.4375, 0.9375))
            self.assertEqual(evidence['metrics'].keys(), expected.keys())
            for group, (mean, se) in expected.items():
                by = evidence['metrics'][group]
                self.assertEqual(by['compact'], dict(mae=mean, gain=0, se=0))
                self.assertEqual(by['rules']['mae'], 0)
                self.assertEqual(by['rules']['gain'], -mean)
                self.assertAlmostEqual(by['rules']['se'], se)

    def test_shared_prediction_bound_and_wide_errors(self):
        for study, steps in [('068', 8), ('069', 32)]:
            _, summary, model, _, evidence = sample(study)
            rows = deepcopy(evidence['blocks'])
            for row, gap in zip(rows, [200, 201], strict=True):
                row['observed'] = encode(steps, (1, steps, gap, 0))
                row['predictions']['compact'] = row['observed']
            self.assertEqual(audit.blind_bound(rows, 16),
                             dict(mae_floor=50.125, gain=50.125, se=0.125, possible=8, bodies=16))
            left, right = (0, steps, -32768, -32768), (1, steps, 32767, 32767)
            rows[0]['observed'] = encode(steps, left, right)
            rows[0]['predictions']['fine'] = encode(steps, (1, steps, -32768, -32768),
                                                   (0, steps, 32767, 32767))
            extremes = audit.metrics([rows[0]]*2, 16)
            self.assertEqual(extremes[f'step{steps}']['fine']['mae'], 65535)
            self.assertEqual(extremes['effect']['fine']['mae'], 131070)
            evidence['blind_bound']['possible'] -= 1
            with self.assertRaisesRegex(ValueError, 'shared forecast'):
                audit.verify_evidence(summary, model, evidence)

    def test_broken_commands_and_records(self):
        cases = [('068', 8, ['00f0', '0fff', '03f4', '03e3', '13f3', '03F3', 'zzzz', '']),
                 ('069', 32, ['050f0f0ff4f0f0f0', '05030f0ff5fcf0f0', '050f0f0ff5f0f00f',
                              '05000000f5ffffff', '05fffffff5000000', '05f5'])]
        for study, steps, failures in cases:
            first = sample(study)[-1]['blocks'][0]
            for data in (None, first['observed'][4:], '!'+first['observed'][1:],
                         b64encode(bytes(64*steps+1)).decode()):
                with self.assertRaises(ValueError):
                    audit.decode(data, 16, steps)
            for command in failures:
                with self.assertRaises(ValueError):
                    audit.metrics([dict(first, actions=command*8)]*2, 16)
            for key, value in [('initial', first['observed']), ('state_digest', 'a'*63),
                               ('state_digest', 'E'*64), ('observed', encode(steps, (1, 4, 1, 0)))]:
                with self.assertRaises(ValueError):
                    audit.metrics([dict(first, **{key: value})]*2, 16)

    def test_changed_controls_and_unreported_intermediate_miss(self):
        for study, steps in [('068', 8), ('069', 32)]:
            _, summary, model, _, evidence = sample(study)
            cases = [('current', (1, 1, 1, 0)), ('fine', (1, 1, 0, -1)),
                     ('no_action', (1, 5, 1, 0)), ('hold', (None, 8, 1, 0)),
                     ('fixed_gap', (1, 2, 1, 0)), ('rules', (1, 6, 0, 101)),
                     ('rules', (1, steps-1, 1, 0))]
            if study == '069':
                cases.append(('refreshed', (None, 1, 1, 0)))
            for method, bad in cases:
                fake = deepcopy(evidence)
                fake['blocks'][1]['predictions'][method] = encode(steps, bad)
                fake['digest'] = fingerprint(fake['blocks'])
                with self.assertRaises(ValueError):
                    audit.verify_evidence(summary, model, fake)
            evidence['metrics']['shoulder']['rules']['se'] += 1
            with self.assertRaisesRegex(ValueError, 'paired error'):
                audit.verify_evidence(summary, model, evidence)

    def test_reconstruct_hold_and_reject_mixed_studies(self):
        short = sample('068')[-1]['blocks'][0]
        long = sample('069')[-1]['blocks'][0]
        with self.assertRaises(ValueError):
            audit.metrics([short, long], 16)
        for row in (short, long):
            self.assertNotIn('hold', row['predictions'])
            row['initial'] = b64encode(pack('<16h', *([1000]*12+[20, -40, 900, 800]))*8).decode()
            for group, by in audit.metrics([row]*2, 16).items():
                expected = 0 if group in ('effect', 'shoulder', 'elbow') else 30
                self.assertEqual(by['hold']['mae'], expected)

    def test_checkpoint_export_without_replay(self):
        for study in ('068', '069'):
            cfg, summary, model, plan, evidence = sample(study)
            with (TemporaryDirectory() as tmp, patch.object(audit, 'RUNS', Path(tmp).resolve()),
                  patch.object(audit, 'validate', return_value=cfg),
                  patch.object(SUITE.__class__, 'block', side_effect=AssertionError('Replay')),
                  redirect_stdout(StringIO())):
                folder = audit.RUNS/'test'
                write(folder/'model.json', model)
                write(folder/'summary.json', summary)
                write(folder/'smoke.json', plan['smoke'])
                checkpoint(folder/'plan.gz', plan)
                for i, record in enumerate(evidence['blocks']):
                    data = dict(study=study, base=record['base'], model=record, n=16,
                                comparisons=16*SUITE.costs(study), fixture='ab'[i],
                                scores=summary['block_scores'][i], sizes=summary['denominators'])
                    item = dict(index=i, plan=summary['plan'], data=data)
                    checkpoint(folder/f'block-{i:04d}.gz', item)
                audit.collect(folder, None)
                self.assertEqual(audit._read(folder/'evidence.json'), evidence)
                with self.assertRaises(FileExistsError):
                    audit.collect(folder, None)
                data['fixture'] = 'changed'
                checkpoint(folder/'block-0001.gz', item)
                with self.assertRaisesRegex(ValueError, 'Checkpoint mismatch'):
                    audit.collect(folder, None)


if __name__ == '__main__':
    unittest.main()
