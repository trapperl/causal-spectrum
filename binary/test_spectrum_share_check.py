"""Re-execute the saved batches without repeating the planning search."""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import read130
import spectrum
from spectrum_columns import Library
from spectrum_coverage import questions
import spectrum_demo as demo
from spectrum_sensitivity import dependencies
import spectrum_share_check as check
import spectrum_share_worlds as env
import spectrum_share_ties as ties
import spectrum_xor
import spectrum_xor_worlds as xor_env


RESULTS = Path(__file__).resolve().parents[1]/'results/spectrum/share'
SOURCES = dict(pair='ab', a='a', b='b', silent='ab', direct='', central='ab')


def relation(layout):
    return layout[..., 0] ^ layout[..., 1]


def column_bank(sources, earlier):
    library = Library()
    for mask in sources + earlier:
        library.add_columns(mask, np.ones(24, bool))
    return library


class ExchangeLedger(TestCase):
    def test_saved_batches(self):
        self.audit(RESULTS, check.FRESH)

    def test_xor_batches(self):
        self.audit(RESULTS/'xor', check.JOINT, xor=True)

    def test_extra_solos(self):
        root = RESULTS/'xor'
        extra = json.loads((root/'ties.json').read_bytes())
        self.assertEqual(extra['stats'], ties.compare(root, extra['trials']))
        self.assertEqual(sorted((r['seed'], r['arm']) for r, _ in extra['trials']),
                         [(s, a) for s in check.JOINT for a in 'ab'])
        for record, clock in extra['trials']:
            seed = record['seed']
            self.assertEqual((clock['seed'], clock['arm']), (seed, record['arm']))
            self.assertTrue(0 < clock['cpu_ns'] <= check.CPU_NS)
            sources = {role: relation(xor_env.source(seed, role)) for role in 'ab'}
            self.check_arm(record, sources, list(xor_env.targets(seed)),
                           partial(spectrum_xor.Bank, keep_ties=True))

    def audit(self, root, seeds, *, xor=False):
        def load(name):
            return json.loads((root/(name+'.json')).read_bytes())

        worlds = xor_env if xor else env
        bank = spectrum_xor.Bank if xor else column_bank
        self.assertEqual(set(check.ARMS), set(SOURCES))
        timings = load('timing')
        order = [(seed, a) for i, seed in enumerate(seeds)
                 for a in check.ARMS[i:]+check.ARMS[:i]]
        self.assertEqual([(t['seed'], t['arm']) for t in timings], order)
        for timing in timings:
            self.assertTrue(0 < timing['cpu_ns'] <= 90_000_000_000)
            self.assertGreater(timing['peak_kib'], 0)

        scores = {arm: [] for arm in SOURCES}
        for seed in seeds:
            tasks = list(worlds.targets(seed))
            self.assertEqual(Counter(t.kind for t in tasks),
                             dict(mixed=10, changed=1, unrelated=1))
            sources = {role: relation(worlds.source(seed, role)) for role in 'ab'}
            records = load(f'batch-{seed}')
            self.assertEqual(set(records), set(SOURCES))
            for arm, record in records.items():
                with self.subTest(seed=seed, arm=arm):
                    self.assertEqual((record['seed'], record['arm']), (seed, arm))
                    self.check_arm(record, sources, tasks, bank)
                    scores[arm].append(check.summary(record))
        self.assertEqual(load('scores'), scores)

    def check_arm(self, record, sources, tasks, bank):
        arm = record['arm']
        tuition = 8*len(SOURCES[arm])
        wire = 113 if arm == 'pair' else 0
        self.assertEqual((record['tuition'], record['wire']), (tuition, wire))
        self.assertGreater(record['after_bytes'], record['before_bytes'])
        # Reconstruct a separate bank for each owner from its sources and
        # fully measured earlier layouts. Silent workers never share a bank.
        owners = 2 if arm == 'silent' else 1
        factors = [[] for _ in range(owners)]
        earlier = [[] for _ in range(owners)]
        for j, role in enumerate(SOURCES[arm]):
            factors[j % owners].append(sources[role])

        wire_cost = (wire+71)//72
        extra = 84-tuition-wire_cost-5*len(tasks)
        reserves = [extra//owners]*owners
        resets = tuition
        for i, (row, task) in enumerate(zip(record['rows'], tasks, strict=True)):
            owner = i % owners
            used = 0 if row['reason'] == 'unique' else min(3, reserves[owner])
            self.assertEqual(row['resets'], 5+used)
            reserves[owner] -= used
            resets += row['resets']
            history = earlier[owner]
            library = bank(factors[owner], history)
            withdrawn = bank([sources['a']], history) if arm == 'pair' else None
            self.check_row(task, row, library, withdrawn, record['seed'])
            if used == 3:
                history.append(relation(task.links))
        self.assertEqual(record['resets'], resets)
        self.assertEqual(record['cost'], resets+wire_cost)
        self.assertEqual(record['cost']+sum(reserves), 84)

    def check_row(self, task, row, library, withdrawn, seed):
        self.assertEqual(task.kind, row['kind'])
        self.assertRegex(row['commands'], r'^[01]{32}$')
        commands = tuple(map(int, row['commands']))
        actual = demo._replay(task.links, task.start, commands)
        self.assertEqual(row['distance'], int((actual[-1] != task.goal).sum()))
        self.assertLessEqual(row['work']['packed']+row['work']['projected'], 17920)

        # Recover exactly the measurements the learner could have used, without
        # reading hidden signs into its inputs. Each extra probe is disjoint.
        known = np.ones(spectrum.SHAPE, bool)
        probe = spectrum._unpack(bytes.fromhex(row['probe']), (24, 24))
        self.assertTrue(read130.legal(probe.T).all())
        known[..., 1] = probe
        _, initial = library.infer(known, task.links & known)
        if (initial == 0).any():
            self.assertEqual(row['reason'], 'conflict')
        elif (initial > 1).any():
            self.assertEqual(row['reason'], 'ambiguous')
        else:
            self.assertIn(row['reason'], ('unique', 'impossible'))
        if row['resets'] > 5:
            for cmd, board in questions(known)[:row['resets']-5]:
                known[..., cmd] |= board
        self.assertEqual(int(known.sum()), row['resets']*144)
        values = task.links & known
        links, counts = library.infer(known, values)
        wrong = int((links != task.links).sum())
        accepted = bool(known.all() or (row['reason'] == 'unique' and (counts == 1).all()))
        self.assertEqual(row['accepted'], accepted)
        self.assertEqual(row['wrong_signs'], wrong)
        self.assertEqual(row['false_transfer'], accepted and wrong > 0)
        path = spectrum.Snapshot(links, known, None).forecast(task.start, commands)
        self.assertEqual(sha256(path.tobytes()).hexdigest(), row['forecast'])
        self.assertEqual(row['predicted'], int((path[-1] != task.goal).sum()))
        self.assertEqual(row['wrong_cells'], int((path != actual).sum()))
        used = dependencies(task.start, commands, path)
        self.assertEqual(row['unsupported'], int((used & ~known).sum()))
        if withdrawn is not None:
            after, remaining = withdrawn.infer(known, values)
            missing = ~known[..., 1] & (remaining != 1)
            self.assertEqual(row['unresolved_after_withdrawal'], int(missing.sum()))
            if seed in check.FRESH + check.JOINT or 'lost_support' in row:
                self.assertEqual(row['lost_support'], int((missing & (counts == 1)).sum()))
            replay = spectrum.Snapshot(after, known, None).forecast(task.start, commands)
            self.assertEqual(row['withdrawal_changes_forecast'], not np.array_equal(path, replay))
