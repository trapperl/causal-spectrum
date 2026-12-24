from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import replay117 as audit


def simulate(x, options, bits):
    links = [options[i][bits[i]] for i in range(len(x))]
    count = np.bincount([links[i] for i in np.flatnonzero(x)], minlength=len(x))
    y = x.copy()
    for i, j in enumerate(links):
        if x[i] and not x[j] and count[j] == 1:
            y[i], y[j] = 0, 1
    return y


class FlipGroups(TestCase):
    def test_two_step_exhaustion(self):
        # Generate shifts bijective within each option, so at most two
        # proposals can target any site. Exhaust every hidden assignment.
        n = 7
        rng = np.random.default_rng(117)
        for _ in range(55):
            groups = tuple((i,) for i in range(n))
            candidates = list(product((0, 1), repeat=n))
            for _ in range(2):
                a, b = rng.choice(np.arange(1, n), size=2, replace=False)
                options = {i: ((i+a) % n, (i+b) % n) for i in range(n)}
                x = np.zeros(n, int)
                for i in audit._sites(groups):
                    x[i] = rng.integers(2)
                y = simulate(x, options, (0,)*n)
                # The partial prediction only knows which empty cells fill.
                for predicted in (True, False):
                    visible = x == 0 if predicted else np.ones(n, bool)
                    matches = [v for v in candidates
                               if np.array_equal(y[visible], simulate(x, options, v)[visible])]
                    found = audit.trace(groups, options, x, None if predicted else y)
                    assignments = set()
                    for flips in product((0, 1), repeat=len(found)):
                        bits = np.zeros(n, int)
                        for group, f in zip(found, flips):
                            bits[list(group)] = f
                        assignments.add(tuple(bits))
                    self.assertEqual(assignments, set(matches))
                groups, candidates = found, matches

    def test_repeated_component_cancels(self):
        x = np.array([1, 1, 0, 0])
        options = {0: (2, 3), 1: (2, 3)}
        free = audit.trace(((0,), (1,)), options, x, x)
        self.assertEqual(free, ((0, 1),))
        self.assertEqual(audit.trace(free, options, x), free)
        self.assertEqual(audit.trace(free, options, np.array([1, 0, 0, 0])), ())

    def test_unsupported_fan_in(self):
        with self.assertRaises(ValueError):
            audit.trace(((0,), (1,), (2,)), {i: (3, 4+i) for i in range(3)},
                        np.array([1, 1, 1, 0, 0, 0, 0]))


class Replay(TestCase):
    def _fixture(self, index):
        f = Path(__file__).resolve().parents[1]/'results/116-observe/pilot.json'
        r = json.loads(f.read_bytes())['result']
        seed = r['seed']+index
        w = r['worlds'][index]
        w.update(status='ready', binary=w['inference']['binary'], first=w['probes']['planned'])
        field = audit.replay.patches._field(seed+50000).ravel()
        data = [audit.replay._calibration(field, a) for a in w['actions']]
        groups, options = audit._initial(field, w['actions'], data)
        first = audit._step(field, data, w['first'])
        free = audit._advance(groups, w['first'], first, field, options)
        w.update(probes={'prior': None}, components={'prior': audit.replay.check._digest(free)},
                 bits={'prior': len(free)}, open={'prior': w['open']['planned']})
        if free:
            group = max(free, key=len)
            x = np.zeros(48*48, 'u1')
            x[group[0]] = 1
            dest = data[0][2]
            y = audit.replay.check._step(x[None], dest[field, audit.replay.SITES])[0][0]
            w['probes']['new'] = dict(bit=0, x=np.packbits(x).tobytes().hex(), grains=1,
                                      gain=1, guarantee=len(group),
                                      xy=sha256(x.tobytes()+y.tobytes()).hexdigest())
            after = tuple(g for g in free if g != group)
            w['components']['new'] = audit.replay.check._digest(after)
            w['bits']['new'] = len(after)
            left = audit.replay._mask(w['open']['prior'])
            left[list(group)] = 0
            w['open']['new'] = np.packbits(left).tobytes().hex()
        return seed, w

    def test_single_grain_solves_a_group(self):
        seed, w = self._fixture(1)
        row = audit._world(seed, w, ['prior', 'new'])
        self.assertGreater(row['methods']['new']['indirect'], 0)
        self.assertEqual(row['groups']-row['methods']['new']['bits'], 1)

    def test_no_probe_and_no_ambiguity(self):
        seed, w = self._fixture(4)
        self.assertIsNone(w['first'])
        self.assertEqual(audit._world(seed, w, ['prior'])['groups'], 0)

    def test_reject_changed_proof_answer_or_mask(self):
        seed, w = self._fixture(1)
        for obj, key in [(w['first'], 'gain'), (w['probes']['new'], 'xy'),
                         (w['components'], 'prior'), (w['bits'], 'new'),
                         (w['open'], 'new'), (w, 'truth')]:
            old = obj[key]
            obj[key] = '00'*288 if key == 'new' else -1
            with self.assertRaises(ValueError):
                audit._world(seed, w, ['prior', 'new'])
            obj[key] = old
