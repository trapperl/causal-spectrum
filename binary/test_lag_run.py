"""Guardrails for 073–075. The official test sets are never loaded."""
from base64 import b64encode
from pathlib import Path
import unittest

import numpy as np

import lag_run as runner


class Harness(unittest.TestCase):
    def test_gate(self):
        for study in runner.TASKS:
            with self.assertRaises(ValueError):
                runner.execute(study, 'full', Path('runs/dev'), 'development', 'cpu')
            with self.assertRaises(ValueError):
                runner.execute(study, 'smoke', Path('runs/dev'), 'development', 'cuda')
        seeds = [runner.seed_for(s, stage) for s in runner.TASKS
                 for stage in ('smoke','pilot','full')]
        self.assertEqual(len(set(seeds)),9)

    def test_reviewed_indices_and_unchanged_official_count(self):
        flags = np.zeros(10000, dtype=np.uint8)
        flags[[0,947,9679,8527,9999]] = 1
        row = dict(correct=9995, error_bits_le_base64=b64encode(
                   np.packbits(flags, bitorder='little').tobytes()).decode())
        result = dict(methods=dict(learned=row))
        check = runner.label_check(result)
        self.assertEqual(check['official_disagreements']['learned'],
                         dict(alternative=[947], neither=[9679], split=[8527]))
        self.assertEqual(row['correct'],9995)
        row['correct'] += 1
        with self.assertRaises(ValueError):
            runner.label_check(result)

    def test_integrity(self):
        study = '075'
        identity = runner.identity('development','cpu')
        r = runner.run(study,'smoke','cpu')
        r['identity'] = identity
        runner.verify(r, study,'smoke',identity)
        r['models']['blind']['score_rows'] += 1
        with self.assertRaises(ValueError):
            runner.verify(r, study,'smoke',identity)
        r['fixture'] = runner.fingerprint(r)
        with self.assertRaises(ValueError):
            runner.verify(r, study,'smoke',identity)

    def test_offsets_locked(self):
        entry = dict(seed=19, rows=123, candidates=256, selected=[7,8,9,1,2,3])
        r = dict(train=123,lags=dict(learned=[8,9,10,2,3,4]))
        runner.verify_selection('074','pilot',19,r,[entry])
        entry['selected'].reverse()
        with self.assertRaises(ValueError):
            runner.verify_selection('074','pilot',19,r,[entry])
