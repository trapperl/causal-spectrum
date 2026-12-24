import copy
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import replay116
import scope_measure as measure
import scope_observe as study


class Measure(TestCase):
    def test_direct_proof_is_sufficient(self):
        rng = np.random.default_rng(321)
        proofs = 0
        for _ in range(30):
            k = rng.choice([3, 4, 6, 8])
            sites = np.flatnonzero(study.SITES % k == 0)
            dy = rng.integers(-6, 7, size=2)
            dx = rng.choice(np.arange(1, k), size=2, replace=False)
            options = study.solver.addresses(list(zip(dy, dx))).T
            proof = measure._residue(sites, options)
            self.assertIsNotNone(proof)
            self.assertEqual(np.unique(options[sites]).size, 2*len(sites))
            self.assertFalse(np.isin(options[sites], sites).any())
            proofs += 1
        self.assertEqual(proofs, 30)

    def test_collision_equations_and_departures(self):
        # For every outcome in this small joint problem each claimed fact
        # must be shared by every assignment producing that outcome.
        options = np.array([[3, 4], [4, 5], [5, 3], [3, 3], [4, 4], [5, 5]])
        x = np.array([1, 1, 1, 0, 0, 0])
        buckets = {}
        for bits in product((0, 1), repeat=3):
            dest = options[np.arange(3), bits]
            moves = (np.bincount(dest, minlength=6) == 1)
            y = x.copy()
            y[:3] = ~moves[dest]
            y[moves] = 1
            buckets.setdefault(tuple(y), []).append(bits)
        for y, solutions in buckets.items():
            _, facts = study.parity.eliminate(measure._rows(options, x, np.array(y)))
            for i, value in facts.items():
                self.assertTrue(all(bits[i] == value for bits in solutions))

    def test_insufficient_model_abstains(self):
        self.assertEqual(measure.deduce([], [(), ()], [], []), (None, 'incomplete'))


class Observation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = study.design.frozen()
        cls.pilot = study.run(15400116, True)

    def test_reproduce_115_and_188_choices(self):
        w = self.pilot['worlds'][9]
        old = study.repair._trial(15400125, 1, 'double', self.graph)
        j = study.METHODS.index('old')
        for key in ('mistakes', 'errors', 'counts'):
            self.assertEqual(w[key][j], old[key][0])
        self.assertEqual(w['truth'], old['truth'])
        self.assertEqual(w['inference']['independent'], 188)
        p = w['probes']['planned']
        self.assertEqual((p['grains'], p['gain'], p['guarantee']), (188, 188, 188))
        self.assertEqual(p['residue'], [6, 0, 1, 0])
        self.assertEqual(w['errors'][0], [0, 0])
        self.assertEqual(w['probes']['sparse']['grains'], 25)
        self.assertEqual(w['mistakes'][study.METHODS.index('smooth')], 14)
        self.assertEqual(w['unresolved'][study.METHODS.index('smooth')], 376)

    def test_precommitted_boards_and_forecasts(self):
        events = []
        original, forecast, score = measure.plan, study.stencil.forecast, study.world.score
        def plan(*args):
            events.append('plan')
            return original(*args)
        def predict(*args):
            events.append('forecast')
            with patch.object(study.world, 'step', side_effect=AssertionError):
                p = forecast(*args)
            self.assertFalse(p.flags.writeable)
            return p
        def evaluate(*args):
            events.append('score')
            return score(*args)
        with patch.object(measure, 'plan', side_effect=plan), \
                patch.object(study.stencil, 'forecast', side_effect=predict), \
                patch.object(study.world, 'score', side_effect=evaluate):
            study._trial(15400116, 'separated', self.graph)
        self.assertEqual(events, ['plan']+['forecast']*len(study.METHODS)+['score'])

    def test_matched_costs_and_counterexamples(self):
        methods = self.pilot['methods']
        for i, w in enumerate(self.pilot['worlds']):
            audit = replay116._world(15400116+i, w, methods)
            self.assertFalse(any(audit['marked_certain'].values()))
            self.assertEqual(audit['independent'], w['inference']['independent'])
            for a, b in [('planned', 'random'), ('planned', 'fixed'), ('sparse', 'subset')]:
                self.assertEqual(study._cost(w, a), study._cost(w, b))
            if w['group'] == 'coupled':
                self.assertGreater(min(audit['packing']), 0)
                self.assertGreaterEqual(w['unresolved'][0], 2*min(audit['packing']))
                self.assertFalse(w['inference']['economize'])
            if w['group'] == 'ordinary':
                self.assertFalse(any(w['probes'].values()))

    def test_masks_and_decisions_are_audited(self):
        record = copy.deepcopy(self.pilot)
        record['worlds'][0]['probes']['planned']['bit'] ^= 1
        record['digest'] = study.shared_run.digest(record['worlds'])
        with patch.object(study, 'run', return_value=self.pilot):
            with self.assertRaises(ValueError):
                study.verify(record)

