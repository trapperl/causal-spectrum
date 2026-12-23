"""067. Synthetic, hand-scored rollout and checkpoint tests."""
from base64 import b64encode
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rule_audit as audit
from glide_experiment import fingerprint
from night_store import checkpoint, write
from rule_experiment import SUITE


def encode(*entries):
    """Repeat one pair of eight-step paths over eight test bodies."""
    pair = [0]*32
    for branch, step, shoulder, elbow in entries:
        for b in ((0, 1) if branch is None else (branch,)):
            i = 16*b+2*(step-1)
            pair[i:i+2] = [shoulder, elbow]
    return b64encode(pack('<32h', *pair)*8).decode()


ZERO = encode()


class RuleAudit(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg = dict(study='067', base=15_130_032, stride=100, machines=16, blocks=2)
        columns = SUITE.columns('067')
        rows, counts = [], []
        patterns = [
            (encode((None, 1, 100, -100), (None, 2, -200, 0),
                    (0, 8, -100, -100), (1, 8, 100, 100)), {'step2', 'path', 'effect'}),
            (encode((None, 4, 100, 100), (None, 5, 80, 80),
                    (0, 8, 100, 0), (1, 8, 200, 0)), {'step8', 'path'}),
        ]
        for i, (pred, failed) in enumerate(patterns):
            predictions = dict.fromkeys(SUITE.groups('067')['step1'], ZERO)
            del predictions['hold']
            predictions['rules'] = pred
            rows.append(dict(study='067', base=cfg['base']+cfg['stride']*i, actions='05f5'*8,
                             initial=b64encode(bytes(8*32)).decode(), state_digest='a'*64,
                             observed=ZERO, predictions=predictions))
            counts.append([0 if g in failed and m == 'rules' else 8
                           for g, m in (name.split('/') for name in columns)])
        self.model = deepcopy(rows[0])
        self.plan = dict(smoke={'status': 'ready'})
        self.summary = dict(identity=dict(settings=cfg), status='complete', completed=2,
                            plan=fingerprint(self.plan), model_digest=fingerprint(self.model),
                            block_digests=['a', 'b'], score_columns=columns,
                            denominators=[8]*len(columns), block_scores=counts)
        self.evidence = dict(blocks=rows, digest=fingerprint(rows),
                             model_digest=fingerprint(self.model), metrics=audit.metrics(rows, 16),
                             blind_bound=audit.blind_bound(rows, 16),
                             summary_digest=fingerprint(self.summary))

    def test_shared_answer_error_floor_and_success_ceiling(self):
        rows = deepcopy(self.evidence['blocks'])
        for row, gap in zip(rows, [200, 201], strict=True):
            row['observed'] = encode((1, 8, gap, 0))
            row['predictions']['rules'] = row['observed']
        self.assertEqual(audit.blind_bound(rows, 16),
                         dict(mae_floor=50.125, gain=50.125, se=0.125, possible=8, bodies=16))
        for row in rows:
            row['predictions']['rules'] = ZERO
        bound = audit.blind_bound(rows, 16)
        self.assertEqual((bound['gain'], bound['se']), (0, 0))
        self.evidence['blind_bound']['possible'] -= 1
        with self.assertRaisesRegex(ValueError, 'shared forecast'):
            audit.verify_evidence(self.summary, self.model, self.evidence)

    def test_thresholds_paired_errors_and_gaps(self):
        rows = audit.verify_evidence(self.summary, self.model, self.evidence)
        self.assertEqual(rows, self.evidence['blocks'])
        expected = dict(step1=(50, 50), step2=(50, 50), step3=(0, 0), step4=(50, 50),
                        step5=(40, 40), step6=(0, 0), step7=(0, 0), step8=(87.5, 12.5),
                        tail=(31.875, 6.875), effect=(125, 75))
        self.assertEqual(self.evidence['metrics'].keys(), expected.keys())
        for group, (mean, se) in expected.items():
            by = self.evidence['metrics'][group]
            self.assertEqual(by['rules'], dict(mae=mean, gain=0, se=0))
            self.assertEqual(by['packed']['mae'], 0)
            self.assertEqual(by['packed']['gain'], -mean)
            self.assertAlmostEqual(by['packed']['se'], se)
        left, right = (0, 8, -32768, -32768), (1, 8, 32767, 32767)
        rows[0]['observed'] = encode(left, right)
        rows[0]['predictions']['packed'] = encode((0, 8, 32767, 32767), (1, 8, -32768, -32768))
        extremes = audit.metrics([rows[0]]*2, 16)
        self.assertEqual(extremes['step8']['packed']['mae'], 65535)
        self.assertEqual(extremes['effect']['packed']['mae'], 131070)

    def test_reject_broken_data_and_forks(self):
        for data in (None, ZERO[4:], '!' + ZERO[1:], b64encode(bytes(513)).decode()):
            with self.assertRaises(ValueError):
                audit.decode(data, 16)
        for actions in ('00f0', '0fff', '03f4', '03e3', '13f3', '03F3', 'zzzz', ''):
            row = dict(self.evidence['blocks'][0], actions=actions*8)
            with self.assertRaises(ValueError):
                audit.metrics([row]*2, 16)
        with self.assertRaisesRegex(ValueError, 'before the fork'):
            row = dict(self.evidence['blocks'][0], observed=encode((1, 4, 1, 0)))
            audit.metrics([row]*2, 16)
        for key, value in [('initial', ZERO), ('state_digest', 'a'*63), ('state_digest', 'E'*64)]:
            row = dict(self.evidence['blocks'][0], **{key: value})
            with self.assertRaises(ValueError):
                audit.metrics([row]*2, 16)

    def test_reject_changed_controls_and_counts(self):
        for method, bad in [('current', (1, 1, 1, 0)), ('fine', (1, 1, 0, -1)),
                            ('no_action', (1, 5, 1, 0)), ('shuffled', (1, 4, 1, 0)),
                            ('hold', (None, 8, 1, 0)), ('fixed_gap', (1, 2, 1, 0)),
                            ('packed', (1, 6, 0, 101)), ('packed', (1, 7, 1, 0))]:
            fake = deepcopy(self.evidence)
            fake['blocks'][1]['predictions'][method] = encode(bad)
            fake['digest'] = fingerprint(fake['blocks'])
            with self.assertRaises(ValueError):
                audit.verify_evidence(self.summary, self.model, fake)
        self.evidence['metrics']['tail']['packed']['se'] += 1
        with self.assertRaisesRegex(ValueError, 'paired error'):
            audit.verify_evidence(self.summary, self.model, self.evidence)

    def test_rebuild_hold_from_initial_angles(self):
        # Seven paths are saved per action plan. The stationary control is implicit.
        row = deepcopy(self.evidence['blocks'][1])
        self.assertEqual(len(row['predictions']), 7)
        self.assertIn('fixed_gap', row['predictions'])
        self.assertNotIn('hold', row['predictions'])
        history = [1000]*12+[20, -40, 900, 800]
        row['initial'] = b64encode(pack('<16h', *history)*8).decode()
        errors = audit.metrics([row]*2, 16)
        for group, by in errors.items():
            self.assertEqual(by['hold']['mae'], 0 if group == 'effect' else 30)
        del row['predictions']['fixed_gap']
        with self.assertRaisesRegex(ValueError, 'forecast methods'):
            audit.metrics([row]*2, 16)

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
                data = dict(study='067', base=model['base'], model=model, n=16,
                            comparisons=16*SUITE.costs('067'), fixture='ab'[i],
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
