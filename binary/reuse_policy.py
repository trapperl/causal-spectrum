"""Choose and combine frozen binary discoveries from noisy probes."""
from itertools import combinations,product

import numpy as np

from discovery_policy import output


def combine(left,right,gate):
    """gate bit 2*x+y specifies the result for two observed memory outputs."""
    states = [(0,0)]
    numbers = {states[0]:0}
    edges,labels = [],[]
    for i,j in states:
        labels.append((gate>>(2*left['out'][i]+right['out'][j]))&1)
        row = []
        for u,v in zip(left['next'][i],right['next'][j]):
            if (u,v) not in numbers:
                numbers[u,v] = len(states)
                states.append((u,v))
            row.append(numbers[u,v])
        edges.append(row)
    return dict(next=edges,out=labels)


def experiments():
    """A fixed pool, shared by planned and randomized probes."""
    pool = dict.fromkeys(w for length in range(5) for w in product(range(3),repeat=length))
    rng = np.random.default_rng(88604)
    while len(pool)<512:
        pool[tuple(rng.integers(3,size=int(rng.integers(5,13))).tolist())] = None
    return list(pool)


class Library:
    def __init__(self,bank):
        self.rules = [e['rule'] for e in bank['entries'] if len(e['worlds'])>=2]
        self.pool = experiments()
        # Constants, direct recall, complements, then every truth table
        # depending on both arguments. Ignore redundant unary functions.
        n = len(self.rules)
        specs = [(0,0,0),(0,0,15)]
        specs.extend((i,i,g) for g in (12,3) for i in range(n))
        self.single = len(specs)
        for i,j in combinations(range(n),2):
            for g in range(16):
                if g not in (0,15,12,3,10,5):
                    specs.append((i,j,g))
        self.specs = specs
        features = np.array([[output(rule,w) for w in self.pool] for rule in self.rules],np.uint8)
        i,j,g = np.array(specs).T
        keys = 2*features[i]+features[j]
        self.table = ((g.astype(np.uint8)[:,None] >> keys)&1).astype(np.int8)

    def materialize(self,k):
        i,j,g = self.specs[k]
        return combine(self.rules[i],self.rules[j],g)

    def choose(self,ask,order,budget=24,active=True,single=False):
        """Split the best fitting alternatives. Commit to no answer during search."""
        signals = self.table[:self.single] if single else self.table
        misses = np.zeros(len(signals),np.int16)
        available = np.ones(len(self.pool),bool)
        log = []
        for t in range(budget):
            k = None
            if active:
                live = np.flatnonzero(misses==misses.min())
                if len(live)>1:
                    votes = signals[live].sum(0,dtype=np.int32)
                    balance = np.minimum(votes,len(live)-votes)
                    balance[~available] = 0
                    best = balance.max()
                    if best>0:
                        k = int(order[np.argmax(balance[order]==best)])
            if k is None:
                k = int(order[available[order].argmax()])
            available[k] = False
            w = self.pool[k]
            y = ask(w)
            log.append((w,y))
            misses += signals[:,k]!=y
        winner = int(misses.argmin())
        return dict(rule=self.materialize(winner),spec=self.specs[winner],
                    training_errors=int(misses[winner]),queries=log,
                    ties=int((misses==misses[winner]).sum()))


def check(rule,validation):
    """Reject on two contradictory majorities among 24 fresh experiments."""
    return sum(output(rule,w)!=value for w,value in validation)
