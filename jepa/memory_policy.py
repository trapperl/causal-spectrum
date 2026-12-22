"""Learning to request a second look from prior spectral evidence only."""
from functools import lru_cache
import json

import numpy as np

from .active_policy import STATIC, CHANGE, PRICE, export_tree

FIELDS = ('harmonic','frequency')
CAP = 30


def vector(history, mode='full'):
    """Encode one sensor's observations in chronological order."""
    if mode not in ('full','no_harmonic','snapshot'):
        raise ValueError('Unknown predictor')
    fields = STATIC + (() if mode=='no_harmonic' else FIELDS)
    h = history[-1]
    values = [h[k] for k in fields]
    if mode!='snapshot':
        values += [h[k] for k in CHANGE]
        for k in ('strength','gap','separation') + (() if mode=='no_harmonic' else ('harmonic',)):
            series = [obs[k] for obs in history]
            values += [max(series),sum(series)/len(series),series[-1]-series[0]]
    return tuple(values)


class Predictor:
    def __init__(self, mode, trees, centers):
        self.mode = mode
        self.trees = trees
        self.centers = centers

    @lru_cache(maxsize=16384)
    def predict(self, values):
        x = np.asarray(values,dtype=np.float32)
        y = [0.,0.,0.]
        for tree in self.trees:
            i = 0
            while tree[i][0] >= 0:
                j, boundary, left, right = tree[i]
                i = left if x[j] <= boundary else right
            for t, v in enumerate(tree[i][1:]):
                y[t] += v
        return tuple(v/len(self.trees) for v in y)

    def probabilities(self, history):
        return self.predict(vector(history,self.mode))

    def save(self, path):
        path.write_text(json.dumps(vars(self),allow_nan=False,separators=(',',':'))+'\n')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text()))


def fit(histories, targets, mode, centers):
    from sklearn.ensemble import ExtraTreesRegressor
    x = np.asarray([vector(h,mode) for h in histories],dtype=np.float32)
    y = np.array(targets)
    if y.shape != (len(x),3) or set(np.unique(y))!={0,1}:
        raise ValueError('Expected three binary pass indicators per prefix and both classes')
    trees = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=4, max_features=1.,
                               random_state=90665,n_jobs=1).fit(x,y)
    predictor = Predictor(mode,[export_tree(t.tree_) for t in trees.estimators_],centers)
    np.testing.assert_allclose([predictor.predict(tuple(row)) for row in x],
                               trees.predict(x),atol=1.e-12)
    return predictor


def quality_index(reading, centers):
    return min(range(len(centers)),key=lambda j:abs(centers[j]-reading))


def waiting(probabilities, remaining, price=PRICE):
    """Reservation probability from future independent draws at equal frequencies."""
    if remaining not in (0,1,2):
        raise ValueError('A sensor is offered three times in this experiment')
    threshold = price
    for _ in range(remaining):
        threshold = sum(max(p,threshold) for p in probabilities)/len(probabilities)
    return threshold


def priority(p, q, remaining, strategy):
    if strategy=='blind':
        return sum(p)/len(p)
    if strategy=='immediate':
        return p[q]
    if strategy!='wait':
        raise ValueError('Unknown strategy')
    if p[q]<=PRICE or p[q]+1.e-12 < waiting(p,remaining):
        return None
    return p[q]


def choose(items, sensor, reading, remaining, balance, predictor, strategy='wait'):
    """The live selector receives just pending histories and the current gauge."""
    if balance < 0:
        raise ValueError('Negative balance')
    q = quality_index(reading,predictor.centers)
    candidates = []
    for item in items:
        score = priority(predictor.probabilities(item[sensor]),q,remaining,strategy)
        if score is not None:
            candidates.append((item['id'],score))
    return sorted(candidates,key=lambda pair: (-pair[1],pair[0]))[:min(CAP,balance)]
