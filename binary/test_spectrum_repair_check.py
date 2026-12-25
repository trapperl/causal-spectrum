"""Audit per-world scoring and execution independently of the measurement policy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

import spectrum
import spectrum_choice_worlds as env
import spectrum_demo as demo
import spectrum_repair_check as check
import spectrum_repair_demo as example


RESULTS = Path(__file__).resolve().parents[1]/'results/spectrum/repair'


class RepairScores(TestCase):
    def test_checkpoint_uses_only_direct_evidence_after_withdrawal(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'world.csb'
            record = example.example(path)
            self.assertEqual(record, json.loads((RESULTS/'example.json').read_text()))
            self.assertEqual(path.stat().st_size, record['final_bytes'])
            world = spectrum.Memory.loads(path.read_bytes()).world('target')
            packet, = world.status()['conflicts']
            self.assertEqual(world.status()['conflicts'][packet], 6)
            world.withdraw(packet)
            prior, _, start, goal, _ = env.setup(record['seed'], 'broken')
            self.assertEqual(prior.world('target').status()['rule_id'], packet)
            path = world.resolve().forecast(start, map(int, record['commands']))
            np.testing.assert_array_equal(path[-1], goal)
            self.assertEqual(list(map(example.bits, path)), record['actual'])

    def test_saved_outcomes_and_budgets(self):
        for split, root in check.ROOTS.items():
            expected = json.loads((RESULTS/(split+'.json')).read_bytes())
            arms = {a: json.loads((RESULTS/f'{split}-{a}.json').read_bytes())
                    for a in check.ARMS}
            self.assertEqual({len(group) for group in arms.values()}, {60})
            rows = []
            for i in range(60):
                seed, kind = root+i, env.KINDS[i % len(env.KINDS)]
                _, actual, start, goal, count = env.setup(seed, kind)
                combined = dict(seed=seed, kind=kind)
                for arm in check.ARMS:
                    case = arms[arm][i]
                    self.assertEqual((case['seed'], case['kind']), (seed, kind))
                    row = case[arm]
                    combined[arm] = row
                    self.assertEqual(count+row['observed'], row['boards'])
                    self.assertLessEqual(row['observed'], 1 if arm == 'adaptive' else 3)
                    if row['replaced']:
                        self.assertTrue(row['prior_bad'] and row['rejected'])
                        self.assertEqual(row['boards'], 8)
                        self.assertEqual(row['conflicts'], 6 if kind == 'broken' else 1)
                    if row['commands'] is None:
                        self.assertFalse(row['exact'])
                        continue
                    replay = demo._replay(actual, start, map(int, row['commands']))
                    self.assertEqual(len(replay), 32)
                    self.assertEqual(row['endpoint_errors'], int((goal != replay[-1]).sum()))
                    self.assertEqual(row['exact'], np.array_equal(goal, replay[-1]))
                    if row['certified']:
                        self.assertEqual(row['forecast_errors'], 0)
                    if arm != 'adaptive':
                        self.assertEqual(row['bytes'], case['initial_bytes'])
                allowance = 17920 if combined['adaptive']['observed'] else 32864
                for arm in check.ARMS:
                    work = combined[arm]['work']
                    self.assertLessEqual(work['projected']+work['packed'], allowance)
                rows.append(combined)
            self.assertEqual(check.summarize(rows), expected['overall'])
            for kind in env.KINDS:
                group = [r for r in rows if r['kind'] == kind]
                self.assertEqual(check.summarize(group), expected[kind])
            baseline = expected['overall']['adaptive']
            pooled = expected['overall']['pooled']
            self.assertEqual(pooled['resets'], baseline['resets'])
            if split == 'original':
                self.assertEqual((baseline['hits'], baseline['resets']), (38, 42))
