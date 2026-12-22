"""Deterministic checks for guarded, budgeted revisits of unresolved cases."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .active_policy import PRICE, STATIC, CHANGE, THRESHOLD
from .memory_bench import Arena, score
from .memory_play import request
from .memory_policy import CAP, choose, priority, vector, waiting
from .memory_store import Memory
from .memory_train import BUDGET


def obs(first=.01, second=.01, strength=.1):
    record = dict.fromkeys(STATIC+CHANGE, 0.)
    record.update(views=1, proposed=8, strength=strength, gap=second,
                  harmonic=first, frequency=7)
    return record


def case(key, *args):
    return dict(id=key, a=[obs(*args)], b=[obs()])


class Forecast:
    """Use two observed fields as controlled pass probabilities."""
    centers = (.10, .30, .50)

    def probabilities(self, history):
        return (history[-1]['harmonic'], history[-1]['gap'], .01)


def arena(items):
    offers = [dict(sensor=s, reading=q) for s in ('a','b') for q in Forecast.centers]
    return Arena(items, offers, {'full': Forecast()}, best=0)


class MemoryPolicyTests(unittest.TestCase):
    def test_price_and_value_of_waiting(self):
        p = (.8, .3, .01)
        self.assertEqual(waiting(p, 0), PRICE)
        self.assertAlmostEqual(waiting(p, 1), (.8+.3+PRICE)/3)
        self.assertAlmostEqual(waiting(p, 2), (.8+2*waiting(p, 1))/3)
        self.assertIsNone(priority(p, 1, 1, 'wait'))
        self.assertEqual(priority(p, 1, 0, 'wait'), .3)
        self.assertIsNone(priority((PRICE,)*3, 0, 0, 'wait'))
        self.assertEqual(priority(p, 1, 1, 'immediate'), .3)
        self.assertAlmostEqual(priority(p, 1, 1, 'blind'), sum(p)/3)

    def test_features_exclude_labels_and_distinguish_history(self):
        current = obs(.4, .2)
        extras = dict(current, family='direct', truth=8, future=.99, sigma=.1)
        for mode in ('full','snapshot','no_harmonic'):
            self.assertEqual(vector([current],mode),vector([extras],mode))
        changed = dict(current, harmonic=.9, frequency=3)
        self.assertNotEqual(vector([current]),vector([changed]))
        self.assertEqual(vector([current],'no_harmonic'),vector([changed],'no_harmonic'))
        self.assertNotEqual(vector([changed,current]),vector([current]))
        self.assertEqual(vector([changed,current],'snapshot'),vector([current],'snapshot'))

    def test_rank_cap_and_budget(self):
        items = [case('z',.9),case('b',.8),case('a',.8)]
        items.extend(case(f'x{i}',.7) for i in range(CAP))
        def pick(balance):
            return choose(items,'a',.11,2,balance,Forecast())
        self.assertEqual(pick(0), [])
        self.assertEqual(pick(2), [('z',.9),('a',.8)])
        self.assertEqual(len(pick(CAP+1)), CAP)
        self.assertEqual(choose(items,'b',.11,2,CAP,Forecast()), [])
        with self.assertRaises(ValueError):
            pick(-1)

    def test_hidden_truth_and_unrequested_future_cannot_change_selection(self):
        # The only callback allowed is for the first chosen id on sensor A.
        sim = arena([case('a',.9),case('b',.8)])
        traces, counts = [], []
        for family, future in [('direct',.01),('continuous',.99)]:
            key = {'a':dict(family=family, truth=8 if family=='direct' else None)}
            bank = {('a',0):obs(strength=THRESHOLD), ('b',0):obs(strength=future)}
            calls = []
            def reveal(k, offer):
                calls.append((k,offer))
                self.assertEqual(calls,[('a',0)])
                return bank[k,offer]
            trace, amounts = sim.play(range(6),'learned',1,reveal)
            self.assertEqual(amounts, [1,0,0,0,0,0])
            self.assertEqual(calls,[('a',0)])
            traces.append(trace)
            counts.append(score(trace,key)['correct'])
        self.assertEqual(traces[0],traces[1])
        self.assertEqual(counts,[1,0])

    def test_rejected_reading_changes_priority_across_restarts_and_replay(self):
        # Before seeing a rejection, x leads at both qualities.
        items = [case('x',.9,.85),case('y',.01,.6)]
        self.assertEqual(choose(items,'a',.30,1,1,Forecast()), [('x',.85)])
        bank = {('x',0):obs(), ('y',1):obs(strength=.8)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'questions.sqlite'
            with Memory(path) as db:
                db.seed(items)
                self.assertEqual(request(db,'a',.10,2,Forecast(),lambda k: bank[k,0]),1)
            with Memory(path) as db:
                self.assertEqual(request(db,'a',.30,1,Forecast(),lambda k: bank[k,1]),1)
                self.assertEqual([r['id'] for r in db.pending()],['x'])
                log = [(r['id'],r['decision']) for r in db.log()]
        trace, amounts = arena(items).play([0,1],'learned',2,lambda k,t: bank[k,t])
        self.assertEqual(amounts,[1,1])
        self.assertEqual(log,[('x',None),('y',8)])
        self.assertEqual([(t[1],t[-1]) for t in trace],log)

    def test_request_exhausts_balance_then_reveals_nothing(self):
        with Memory(':memory:') as db:
            db.seed([case(str(i),.8,.8) for i in range(BUDGET+1)])
            self.assertEqual(request(db,'a',.1,2,Forecast(),lambda k: obs(.8,.8)),CAP)
            self.assertEqual(request(db,'a',.3,1,Forecast(),lambda k: obs(.8,.8)),BUDGET-CAP)
            self.assertEqual(request(db,'a',.1,0,Forecast(),lambda k: self.fail(k)),0)
            self.assertEqual(len(db.log()),BUDGET)
            self.assertEqual(db.last_round(),3)

    def test_matched_controls_use_the_same_round_quotas(self):
        sim = arena([case('a',.9),case('b',.8),case('c',.01,.7),case('d',.01,.8)])
        order = (0,3,1,4,2,5)
        def reveal(k,t):
            return obs()
        _, quotas = sim.play(order,'learned',3,reveal)
        self.assertEqual(quotas,[2,0,1,0,0,0])
        for method in ('matched_strength','matched_gap','matched_harmonic','matched_random'):
            trace, amounts = sim.play(order,method,3,reveal,quotas,np.random.default_rng(42))
            self.assertEqual(amounts,quotas)
            self.assertEqual([t[0] for t in trace],[1,1,3])
            self.assertEqual(len({(t[0],t[1]) for t in trace}),3)
