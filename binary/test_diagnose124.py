"""Synthetic matched retries, including an alternate goal-reaching word."""
from copy import deepcopy
from unittest import TestCase
from xml.etree import ElementTree

import diagnose124 as diag
import plot124


def example(prefix=32, later=False, alternate=False):
    # The step-four interleave promotes 8 to 11. At step five log keeps
    # 0..7, while the guard keeps 0..3 and the even children of 8..11.
    d = 24
    requested = prefix << (d-6)
    scores = {}
    for name in ('log', 'same', 'two'):
        beam, log, orders, drop = [0], [], [], 0
        target = 32 << (d-6) if alternate and name == 'two' else requested
        for t in range(1, d+1):
            words = [2*p+b for p in sorted(beam) for b in (0, 1)]
            order = list(range(len(words)))
            if name != 'log' and t >= 6:
                order.sort(key=lambda j: (words[j] != target >> (d-t)) != (later and t == 7))
            log.append(''.join(format(i, 'x') for i in order))
            if t == 4 and name != 'log':
                order = [j for i in range(8) for j in (i, i+8)]
            if t == 5 and name == 'two':
                order = [0, 1, 2, 3, 8, 10, 12, 14, 4, 5, 6, 7, 9, 11, 13, 15]
            orders.append(''.join(format(i, 'x') for i in order))
            beam = [words[j] for j in order[:8]]
            if not drop and requested >> (d-t) not in beam:
                drop = t
        hit = beam[0] == target
        scores[name] = dict(confidence=dict(step=4), log_orders=log, orders=orders,
                            chosen=beam[0], drop=drop, reached=hit, expected_error=0 if hit else 8,
                            error=0 if hit else 8)
    for name in ('learned', 'outcome', 'fixed', 'one'):
        scores[name] = scores['log']
    selected = {k: k if scores[k]['reached'] else 'log' for k in diag.ARMS[1:]}
    return dict(scores=scores, requested=requested, depth=d, selected=selected)


def fixture():
    task = example()
    stats = {}
    for d in ('8', '16', '24', '32'):
        stats[d] = {k: dict(goals=int(d == '24' and k == 'two'), error=8*int(d == '24' and k != 'two'),
                            gains=int(d == '24' and k == 'two'), losses=0) for k in diag.ARMS}
    r = dict(worlds=[dict(seed=1, tasks=[task])], stats=stats)
    return dict(study=124, result=r, sha256=diag.shared_run.digest(r))


class Diagnosis(TestCase):
    def test_saved_at_next_step_and_completed(self):
        result = diag.run(fixture())['long']
        self.assertEqual((result['changed_sets'], result['changed_slots']), (1, 4))
        self.assertEqual((result['prefix_gains'], result['gains_then_solved']), (1, 1))
        self.assertEqual((result['unique'], result['new_vs_122_123']), (1, 1))
        self.assertEqual(result['timing'], {'at': 1})
        self.assertEqual(result['by_step']['4']['new_hits'], 1)
        self.assertEqual(result['raw']['same']['immediate_loss'], 1)
        self.assertEqual(result['protected']['two']['error'], 0)

    def test_delayed_drop_and_displacement(self):
        later = diag._case(1, example(later=True))
        lost = diag._case(2, example(12))
        counts = diag._counts([later, lost])
        self.assertEqual((counts['prefix_gains'], counts['gains_then_lost']), (1, 1))
        self.assertEqual((counts['prefix_losses'], counts['lost_hits']), (1, 1))

    def test_wrong_sibling_can_still_solve_goal(self):
        task = example(34, alternate=True)
        r = diag._summary([task], [diag._case(1, task)])
        self.assertEqual((r['incoming'], r['sibling_only'], r['prefix_gains']), (1, 1, 0))
        self.assertEqual((r['raw']['two']['alternative_words'], r['new_hits']), (1, 1))

    def test_correct_first_forecast_needs_no_retry_orders(self):
        record = fixture()
        r = record['result']
        task = r['worlds'][0]['tasks'][0]
        task['scores'] = {'log': dict(expected_error=0, error=0, reached=True)}
        task['selected'] = {k: 'log' for k in diag.ARMS[1:]}
        for k in diag.ARMS:
            r['stats']['24'][k] = dict(goals=1, error=0, gains=0, losses=0)
        record['sha256'] = diag.shared_run.digest(r)
        result = diag.run(record)['long']
        self.assertEqual((result['retries'], result['changed_slots']), (0, 0))
        self.assertEqual(result['protected']['two']['goals'], 1)
        ElementTree.fromstring(plot124.render(record))

    def test_reject_changed_timing_path_or_totals(self):
        record = fixture()
        t = record['result']['worlds'][0]['tasks'][0]
        bad = deepcopy(t)
        bad['scores']['same']['confidence']['step'] = 5
        with self.assertRaisesRegex(ValueError, 'steps'):
            diag._case(1, bad)
        bad = deepcopy(t)
        bad['scores']['same']['drop'] += 1
        with self.assertRaisesRegex(ValueError, 'path'):
            diag._case(1, bad)
        record['result']['stats']['24']['two']['goals'] = 0
        with self.assertRaisesRegex(ValueError, 'intact'):
            diag.run(record)
        record['sha256'] = diag.shared_run.digest(record['result'])
        with self.assertRaisesRegex(ValueError, 'totals'):
            diag.run(record)

    def test_svg_reports_matched_retries(self):
        record = fixture()
        r = record['result']
        r['worlds'][0]['tasks'].append(example(later=True))
        for counts in r['stats']['24'].values():
            counts['error'] += 8
        record['sha256'] = diag.shared_run.digest(r)
        root = ElementTree.fromstring(plot124.render(record))
        self.assertIn('in 2 of 2 cases', ''.join(root.itertext()))
        self.assertIn('Exact final board in 0 ordinary and 1 guarded', root.find('{*}desc').text)
        self.assertIn('Generating word', root.find('{*}desc').text)
