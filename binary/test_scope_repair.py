from collections import Counter
import copy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import replay_repair115 as replay
import scope_repair as study


class Repair(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = study.design.frozen()
        cls.pilot = study.run(15400115, True)

    def test_fresh_114_baseline(self):
        for i in (0, 3, 4):
            w = self.pilot['worlds'][i]
            old = study.prior._trial(15400115+i, w['side'], self.graph)
            j = study.METHODS.index('base')
            self.assertEqual(old['mistakes'][0], w['mistakes'][j])
            self.assertEqual(old['counts'][0], w['counts'][j])
            self.assertEqual(old['errors'][0], w['errors'][j])
            self.assertEqual(old['inputs'], w['inputs'])
            for a, b in zip(old['actions'], w['actions'], strict=True):
                self.assertEqual(a['site'], b['source_site'])
                self.assertEqual(a['input'], b['source'])

    def test_independent_queries_and_no_double_spending(self):
        calls = Counter()
        for i, w in enumerate(self.pilot['worlds']):
            seed = 15400115+i
            field = study.patches._field(seed+50000).ravel()
            for bit, a in enumerate(w['actions']):
                replay._command(a, field, calls, seed, bit)
                self.assertFalse(a['site'] is not None and a['source_site'] is not None)
                self.assertEqual(a['errors'][0], a['errors'][study.METHODS.index('base')]
                                 - a['fixed_links'] + a['added_errors'])
        self.assertGreater(calls['target_queries'], 0)
        self.assertGreater(calls['source_queries'], 0)

    def test_source_spend_disables_target_even_if_replay_fails(self):
        w = next(w for w in self.pilot['worlds'] if w['group'] == 'blocked')
        bit = w['masked'][0]
        a = w['actions'][bit]
        k = tuple(map(tuple, a['known']))
        x = study.questions.four_boards(k)
        field = np.full((48, 48), 2, 'u1')
        y = study.world.step(x, field, a['truth'])
        view = study.solver.inspect(self.graph, bit, k, x, y)
        self.assertTrue(view.error.any())
        sites, reason = study.plan(view, 0, 1, bit)
        self.assertEqual(reason, 'spent')
        self.assertTrue(all(site is None for site in sites.values()))

    def test_concealed_motion_and_selective_policy(self):
        for i, w in enumerate(self.pilot['worlds']):
            skipped = all(a['replay'][4] == a['unresolved'][4] == 0 for a in w['actions'])
            j = study.METHODS.index('selective')
            donor = study.METHODS.index('inferred' if skipped else 'active')
            self.assertEqual(w['errors'][j], w['errors'][donor])
            for a in w['actions']:
                self.assertEqual(a['selective_query'], not skipped and a['site'] is not None)
            if w['group'] == 'blocked':
                a = w['actions'][w['masked'][0]]
                x = study.questions.four_boards(tuple(map(tuple, a['known'])))
                field = study.patches._field(15400115+i+50000)
                y = study.world.step(x, field, a['truth'])
                self.assertFalse(((x == 1) & (y == 0) & (field == 2)).any())
                self.assertEqual(a['reason'], 'stationary')
                self.assertTrue(a['selective_query'])
                self.assertEqual(a['answer'], a['truth'][2])

    def test_only_four_panels_and_predictions_locked(self):
        marks = []
        original, score = study.stencil.forecast, study.world.score
        def lock(*args):
            with patch.object(study.world, 'step', side_effect=AssertionError):
                p = original(*args)
            self.assertFalse(p.flags.writeable)
            marks.append('locked')
            return p
        def reveal(*args):
            marks.append('score')
            return score(*args)
        with patch.object(study.stencil, 'forecast', side_effect=lock), \
                patch.object(study.world, 'score', side_effect=reveal), \
                patch.object(study.patches, '_fit', side_effect=AssertionError), \
                patch.object(study.questions, 'four_boards', wraps=study.questions.four_boards) as panels:
            study._trial(15400123, 4, 'blocked', self.graph)
        # One original design and one supplied-set diagnostic for each command.
        self.assertEqual(panels.call_count, 4)
        self.assertEqual(marks, ['locked']*len(study.METHODS)+['score'])

    def test_replay_rejects_changed_alignment_or_score(self):
        r = copy.deepcopy(self.pilot)
        r['worlds'][0]['alignments']['active'] += 1
        r['digest'] = study.shared_run.digest(r['worlds'])
        with self.assertRaises(ValueError):
            study.verify(r)
