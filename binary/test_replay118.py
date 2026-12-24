"""Independent checks of the two-panel reconstruction."""
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import replay118 as audit


def _simulate(x, targets, choice):
    picks = np.asarray(targets)[np.arange(len(x)), choice]
    counts = np.bincount(picks[x == 1], minlength=len(x))
    moves = (x == 1) & (counts[picks] == 1) & (x[picks] == 0)
    y = x.copy()
    y[moves] = 0
    y[picks[moves]] = 1
    return y


class FlipAudit(TestCase):
    def test_complete_families_match_enumeration(self):
        rng = np.random.default_rng(11812)
        n = 7
        initial = ((0, 1), (2,), (4, 5), (6,))
        def choices(groups):
            for flips in product((0, 1), repeat=len(groups)):
                row = np.zeros(n, int)
                for g, bit in zip(groups, flips, strict=True):
                    row[list(g)] = bit
                yield tuple(row)
        for _ in range(32):
            cases = []
            for _ in range(2):
                perm = rng.permutation(n)
                a, b = rng.choice(n, 2, replace=False)
                targets = np.stack((np.roll(perm, a), np.roll(perm, b)), axis=1)
                x = rng.integers(2, size=n)
                y = _simulate(x, targets, (0,)*n)
                cases.append((x, y, targets))
            for arrivals_only in (True, False):
                groups, possible = initial, list(choices(initial))
                for x, y, opts in cases:
                    visible = x == 0 if arrivals_only else np.ones(n, bool)
                    possible = [z for z in possible if
                                np.array_equal(y[visible], _simulate(x, opts, z)[visible])]
                    groups = audit._trace(groups, opts, x, None if arrivals_only else y)
                    self.assertEqual(set(choices(groups)), set(possible))

    def test_fixed_senders_count_toward_fan_in(self):
        opts = [(3, 4), (3, 4), (3, 3), (0, 1), (0, 1)]
        x = np.array([1, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            audit._trace(((0,), (1,)), opts, x)
        x[2] = 0
        self.assertEqual(audit._trace(((0,), (1,)), opts, x), ((0, 1),))

    def test_matched_commands_and_representatives(self):
        def panel(site):
            return dict(bit=0, grains=1, x=np.packbits(audit.SITES == site).tobytes().hex())
        parts = ((0, 1), (2,))
        arms = dict(joint=dict(panels=[panel(0), panel(2)]),
                    random=dict(panels=[panel(2), panel(0)]))
        audit._matched(arms, parts)
        arms['random']['panels'][0]['bit'] = 1
        with self.assertRaises(ValueError):
            audit._matched(arms, parts)
        for method in arms:
            arms[method]['panels'] = [panel(0), panel(1)]
        with self.assertRaises(ValueError):
            audit._matched(arms, parts)

    def test_existing_four_site_loop(self):
        # Reuse the unexpected 117 control before its first extra probe.
        field = audit.replay.patches._field(21700032+50000).ravel()
        triples = (((-5, -6), (-1, -4), (-5, 6)), ((3, 3), (-3, -6), (-5, 2)))
        actions, data = [], []
        for t, pin in zip(triples, (159, 11), strict=True):
            x = audit.replay.questions.four_boards(tuple(sorted(t[:2]))).reshape(4, -1)
            dest = audit.replay.check._addresses(t)
            y, counts = audit.replay.check._step(x, dest[field, audit.SITES])
            data.append((x, y, dest, counts))
            actions.append(dict(known=sorted(t[:2]), truth=list(map(list, t)),
                                site=pin, answer=list(t[2])))
        loop = (1344, 1356, 1368, 1380)
        blocked = np.logical_and.reduce([audit.replay._blocked(x, d) for x, _, d, _ in data])
        blocked[:, [159, 11]] = False
        slots = np.flatnonzero(blocked[field, audit.SITES] & (blocked.sum(0) > 1))
        groups = tuple(sorted([(i,) for i in slots.tolist()]+[loop]))
        self.assertEqual(len(groups), 776)
        labels = np.array([0, 2, 1])[field]
        codes = (4*labels).astype('u1')
        codes[slots] = 1
        codes[list(loop)] = 1
        w = dict(actions=actions, order=[2, 0, 1], options=codes.tobytes().hex(),
                 initial=audit._summary(groups))
        self.assertEqual(audit._initial(field, w, data)[0], groups)

    def test_117_pilot_and_corruption(self):
        path = Path(__file__).resolve().parents[1]/'results/117-groups/pilot.json'
        old = json.loads(path.read_bytes())['result']
        w = old['worlds'][0]
        seed = old['seed']
        field = audit.replay.patches._field(seed+50000).ravel()
        data = [audit.replay._calibration(field, a) for a in w['actions']]
        blocked = np.logical_and.reduce([audit.replay._blocked(x, d) for x, _, d, _ in data])
        blocked[:, [a['site'] for a in w['actions']]] = False
        alternative = blocked & blocked[field, audit.SITES]
        alternative[field, audit.SITES] = False
        slots = np.flatnonzero(alternative.any(0))
        initial = tuple((i,) for i in slots.tolist())
        left, right = [sorted(range(3), key=lambda j: a['truth'][j]) for a in w['actions']]
        alternative[field, audit.SITES] = True
        labels = alternative[left]
        w.update(initial=audit._summary(initial), order=[right.index(j) for j in left],
                 options=(3*labels.argmax(0)+2-labels[::-1].argmax(0)).astype('u1').tobytes().hex())
        w['arms'] = {}
        for k, m in [('joint', 'planned'), ('first', 'prior')]:
            arm = dict(panels=[p for p in (w['first'], w['probes'][m]) if p is not None],
                       bits=w['bits'][m], sites=int(audit.replay._mask(w['open'][m]).sum()),
                       digest=w['components'][m], open=w['open'][m])
            w['arms'][k] = arm
        before, targets, _ = audit._initial(field, w, data)
        joint = w['arms']['joint']
        joint['predicted'] = []
        for panel in joint['panels']:
            x = audit.replay._mask(panel['x'])
            before = audit._trace(before, targets[panel['bit']], x)
            joint['predicted'].append([len(before), len(audit._sites(before))])
        row = audit._world(seed, w, w['arms'])
        self.assertEqual(row['arms']['joint']['bits'], 6)
        for obj, key in [(joint, 'predicted'), (joint, 'digest'), (joint, 'open'),
                         (w['initial'], 'bits'), (w, 'order'), (w, 'options'),
                         (w['first'], 'xy'), (w, 'truth')]:
            old = obj[key]
            obj[key] = '00'*288 if key == 'open' else ''
            with self.assertRaises(ValueError):
                audit._world(seed, w, w['arms'])
            obj[key] = old
