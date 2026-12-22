"""Counterfactual replay of every permutation of six measurement opportunities."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np

from .active_policy import THRESHOLD
from .memory_policy import CAP, Predictor, priority, quality_index
from .memory_store import Memory
from .memory_train import BUDGET, VARIANTS
from .memory_world import load, save

METHODS = ('learned','no_harmonic','snapshot','immediate','blind',
           'clear_learned','clear_strength','clear_gap','clear_harmonic','clear_random',
           'matched_random','matched_strength','matched_gap','matched_harmonic')
BUDGETS = (22,45,90)


class State:
    """Immutable per-sensor history. Cache predictions, never other cases' matches."""
    def __init__(self, measurements, models):
        self.measurements = measurements
        self.models = models
        self.predictions = {}
        self.branches = {}

    def append(self, offer_id, obs):
        key = (offer_id, tuple(sorted(obs.items())))
        if key not in self.branches:
            self.branches[key] = State(self.measurements+[obs],self.models)
        return self.branches[key]

    @lru_cache(maxsize=150000)
    def score(self, method, q, remaining):
        if method=='clear_learned':
            return self.score('immediate',q,remaining)
        if method.startswith(('matched_','clear_')):
            metric = method.split('_')[1]
            return self.measurements[-1][metric]
        model = method if method in VARIANTS else 'full'
        if model not in self.predictions:
            self.predictions[model] = self.models[model].probabilities(self.measurements)
        strategy = method if method in ('blind','immediate') else 'wait'
        return priority(self.predictions[model],q,remaining,strategy)


class Arena:
    def __init__(self, items, offers, models, best):
        self.ids = [item['id'] for item in items]
        assert len(self.ids)==len(set(self.ids)) and self.ids==sorted(self.ids)
        self.initial = {s:[State(x[s],models) for x in items] for s in ('a','b')}
        self.offers = [(o['sensor'],quality_index(o['reading'],models['full'].centers))
                       for o in offers]
        self.best = best

    def play(self, order, method, budget, reveal, quotas=None, rng=None):
        """Reveal a whole batch only after all of its choices are fixed."""
        current = {s:list(x) for s,x in self.initial.items()}
        available = set(range(len(self.ids)))
        trace, amounts = [], []
        left = {'a':3,'b':3}
        for t, offer in enumerate(order):
            sensor,q = self.offers[offer]
            left[sensor] -= 1
            slots = min(budget-len(trace),CAP,len(available))
            if method.startswith('matched_'):
                slots = quotas[t]
            if method.startswith('clear_') and q!=self.best:
                slots = 0
            if slots==0:
                amounts.append(0)
                continue
            if method.endswith('_random'):
                batch = [(0.,int(i)) for i in rng.choice(sorted(available),slots,replace=False)]
            else:
                states = current[sensor]
                scored = [(states[i].score(method,q,left[sensor]),i) for i in available]
                batch = sorted(((p,i) for p,i in scored if p is not None),
                               key=lambda x:(-x[0],x[1]))[:slots]
            amounts.append(len(batch))
            for score, i in batch:
                identity = self.ids[i]
                obs = reveal(identity,offer)
                answer = obs['proposed'] if obs['strength']>=THRESHOLD else None
                if answer is not None:
                    available.remove(i)
                else:
                    current[sensor][i] = current[sensor][i].append(offer,obs)
                trace.append((t+1,identity,sensor,offer,score,answer))
        assert sum(amounts)==len(trace)<=budget and max(amounts)<=CAP
        if method.startswith('matched_'):
            assert amounts==quotas
        return trace,amounts


def score(trace, key):
    counts = Counter()
    for _,identity,s,_,_,prediction in trace:
        if prediction is None:
            continue
        truth = key[identity]
        family = truth['family']
        good = family==('direct' if s=='a' else 'hidden') and prediction==truth['truth']
        counts[family if good else 'wrong'] += 1
    return dict(correct=counts['direct']+counts['hidden'],direct=counts['direct'],
                hidden=counts['hidden'],wrong=counts['wrong'],spent=len(trace))


def summary(rows):
    result = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result['total_wrong'] = sum(r['wrong'] for r in rows)
    result['correct_range'] = [min(r['correct'] for r in rows),max(r['correct'] for r in rows)]
    result['spent_range'] = [min(r['spent'] for r in rows),max(r['spent'] for r in rows)]
    result['histogram'] = dict(sorted(Counter(str(r['correct']) for r in rows).items()))
    return result


def checked_example(out, bank, order, trace):
    with Memory(out/'memory.sqlite') as db:
        assert db.last_round()==6
        events = db.log()
        assert len(events)==len(trace)
        for event,(t,k,s,offer,p,y) in zip(events,trace):
            assert (event['round'],event['id'],event['sensor'],event['decision'])==(t,k,s,y)
            assert event['observation']==bank[k][s][offer%3]
            assert event['score']==p and order[t-1]==offer
        return len(db.pending())


def inputs(out):
    models = {k:Predictor.load(out/f'memory-{k}.json') for k in VARIANTS}
    schedule = load(out/'offers.json')
    train = load(out/'training.json')
    best = int(np.argmax(train['passes']))
    arena = Arena(load(out/'queue.json'),schedule['offers'],models,best)
    return arena, schedule, load(out/'observations.json'), load(out/'answer-key.json')


def run(out):
    arena,schedule,bank,key = inputs(out)
    def reveal(k,offer):
        return bank[k][schedule['offers'][offer]['sensor']][offer%3]
    example = tuple(schedule['example'])
    pairs = list(permutations(range(6)))
    report = dict(n=len(key), families=dict(Counter(r['family'] for r in key.values())),
                  orders=len(pairs), budget=BUDGET, cap=CAP, methods={}, sensitivity={})
    details = {}
    primary = {}
    for j,method in enumerate(METHODS):
        values=[]
        for i,order in enumerate(pairs):
            quotas = primary.get(order) if method.startswith('matched_') else None
            rng = np.random.default_rng([90668,j,i]) if method.endswith('_random') else None
            trace, amounts = arena.play(order,method,BUDGET,reveal,quotas,rng)
            metrics = score(trace,key)
            values.append(metrics)
            if method=='learned':
                primary[order] = amounts
                if order==example:
                    pending = checked_example(out,bank,order,trace)
                    events = []
                    for t,offer in enumerate(order,1):
                        log = [r for r in trace if r[0]==t]
                        events.append(dict(round=t, offer=offer, **schedule['offers'][offer],
                                           **score(log,key)))
                    report['example'] = dict(**metrics,pending=pending,rounds=events)
        report['methods'][method] = summary(values)
        details[method] = [[r['correct'],r['wrong'],r['spent']] for r in values]
        print(method, 'mean solved / spent', round(report['methods'][method]['correct'],3),
              round(report['methods'][method]['spent'],3),flush=True)
    for amount in BUDGETS:
        if amount==BUDGET:
            report['sensitivity'][str(amount)] = report['methods']['learned']
        else:
            report['sensitivity'][str(amount)] = summary([
                score(arena.play(order,'learned',amount,reveal)[0],key) for order in pairs])
    for method, arr in details.items():
        diff = [a[0]-b[0] for a,b in zip(details['learned'],arr)]
        report['methods'][method]['primary_wins_ties_losses'] = [
            sum(d>0 for d in diff),sum(d==0 for d in diff),sum(d<0 for d in diff)]
    save(out/'orders.json',dict(orders=pairs,columns=['correct','wrong','spent'],scores=details))
    save(out/'memory.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/memory'))
    run(parser.parse_args().out)
