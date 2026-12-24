from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import replay116 as replay
import stencil_world as world


class IndependentReplay(TestCase):
    def test_disjoint_triples_bound_every_board(self):
        # Two groups of three. Each site could move to either peer.
        field = np.zeros(6, int)
        options = np.array([[False]*6, [True]*6])
        dest = np.array([[1, 2, 0, 4, 5, 3], [2, 0, 1, 5, 3, 4]])
        k = replay._packing(options, field, dest)
        self.assertEqual(k, 2)
        for bits in product((0, 1), repeat=6):
            x = np.array([bits])
            survivors = replay._blocked(x, dest).all(0)
            self.assertGreaterEqual(survivors.sum(), k)
            for i in np.flatnonzero(survivors):
                self.assertTrue(not x[0, i] or x[0, dest[:, i]].all())

    def setUp(self):
        # A real failed calibration with a known independent ambiguity.
        path = Path(__file__).resolve().parents[1]/'results/115-repair/pilot.json'
        w = json.loads(path.read_bytes())['result']['worlds'][10]
        seed = 15400125
        field = replay.patches._field(seed+50000)
        x = np.zeros((48, 48), 'u1')
        x[:, ::6] = 1
        y = world.step(x, field, w['actions'][0]['truth'])
        probe = dict(bit=0, x=np.packbits(x).tobytes().hex(), grains=int(x.sum()),
                     xy=sha256(x.tobytes()+y.tobytes()).hexdigest())
        w['probes'] = dict(old=None, planned=probe)
        w['open'] = dict(old='ff'*288, planned='00'*288)
        self.w, self.seed = w, seed

    def _run(self):
        return replay._world(self.seed, self.w, ['old', 'planned'])

    def test_previous_pilot_and_overclaim(self):
        row = self._run()
        self.assertEqual(row['independent'], 188)
        self.assertEqual(row['packing'][0], 0)
        self.assertGreater(row['packing'][1], 0)
        self.assertEqual(row['after'], dict(old=188, planned=0))
        self.assertFalse(any(row['marked_certain'].values()))
        self.w['open']['old'] = '00'*288
        self.assertEqual(self._run()['marked_certain']['old'], 188)

    def test_reject_changed_answer_or_transition(self):
        for obj, key in [(self.w['actions'][0], 'answer'), (self.w['actions'][1], 'calibration'),
                         (self.w['probes']['planned'], 'xy'), (self.w, 'truth')]:
            previous = obj[key]
            obj[key] = None
            with self.assertRaises(ValueError):
                self._run()
            obj[key] = previous
