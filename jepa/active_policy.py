"""Learn repeat, switch and pause values without sensor identities beyond A/B or labels."""
import json
from pathlib import Path

import numpy as np

THRESHOLD = json.loads((Path(__file__).parent/'results'/'stop-calibration.json')
                       .read_text())['fit']['threshold']
PRICE = .04
STATIC = ('proposed', 'rank', 'ratio', 'gap', 'separation', 'strength', 'tail', 'explained')
CHANGE = ('ari', 'drift', 'delta')
ACTIONS = ('pause', 'repeat', 'switch')


def vector(record, dynamic):
    return [record[key] for key in STATIC + (CHANGE if dynamic else ())]


def b_limit(a):
    return {1: 4, 2: 4, 4: 2}[a]


def play(a, b, policy):
    """Obtain one prefix at a time. The policy never receives the remaining data."""
    av, bv = 1, 0
    trace = []
    while True:
        sensor, t, cap = ('b', bv, b_limit(av)) if bv else ('a', av, 8)
        record = (b if bv else a)[t]
        if record['views'] != t:
            raise ValueError('Unmatched checkpoint')
        if record['strength'] >= THRESHOLD:
            action = 'commit'
        elif t == cap:
            action = 'pause'
        else:
            action = policy(sensor, t, cap, record)
            if action not in ACTIONS or (bv and action == 'switch'):
                raise ValueError('Unavailable action')
        trace.append([sensor, t, action])
        if action in ('commit', 'pause'):
            return dict(a=av, b=bv, cost=av+bv+int(bv>0), trace=trace,
                        decision=record['proposed'] if action == 'commit' else None,
                        early=bool(action == 'pause' and t < cap))
        if action == 'switch':
            bv = 1
        elif bv:
            bv *= 2
        else:
            av *= 2


def fixed(a, b):
    """Try up to a A views, then up to b B views if a decision is still needed."""
    if a not in (1, 2, 4, 8) or b not in (0, 1, 2, 4) or a+b+int(b>0)>8:
        raise ValueError('Invalid fixed schedule')

    def choose(sensor, t, cap, record):
        if t < (a if sensor == 'a' else b):
            return 'repeat'
        if sensor == 'a' and b:
            return 'switch'
        return 'pause'

    return choose


class Controller:
    """Fitted finite-horizon action values. Storage uses plain arrays of tree nodes."""
    def __init__(self, dynamic, price, nodes):
        self.dynamic = dynamic
        self.price = price
        self.nodes = nodes

    def __call__(self, sensor, views, cap, record):
        x = np.asarray(vector(record, self.dynamic), dtype=np.float32)
        trees = self.nodes[f'{sensor}{views}/{cap}']
        if not trees:
            return 'pause'
        scores = [0., 0., 0.] if sensor == 'a' else [0., 0.]
        for tree in trees:
            i = 0
            while tree[i][0] >= 0:
                feature, cut, left, right = tree[i]
                i = left if x[feature] <= cut else right
            for j, value in enumerate(tree[i][1:], start=1):
                scores[j] += value
        return ACTIONS[int(np.argmax(scores))]

    def save(self, path):
        path.write_text(json.dumps(vars(self), allow_nan=False, separators=(',', ':'))+'\n')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text()))


def export_tree(tree):
    result = []
    for i, column in enumerate(tree.feature):
        if column < 0:
            result.append([-1, *tree.value[i, :, 0].tolist()])
        else:
            result.append([int(column), float(tree.threshold[i]),
                           int(tree.children_left[i]), int(tree.children_right[i])])
    return result


def fit(pairs, price=PRICE, dynamic=True):
    """Bellman backups on unlabeled calibration prefixes, in reverse time.

    V at an already observed state is 1 for a pass. At a rejection, regress
    the successor values less incremental costs against *current* features.
    The best predicted payoff including pause (0) is the new state value.
    B decisions use only B evidence. This deliberately discards A history.
    """
    from sklearn.ensemble import ExtraTreesRegressor

    if price < 0:
        raise ValueError('Price must be nonnegative')
    nodes = {}

    def stage(sensor, t, cap, targets):
        records = [pair[int(sensor=='b')][t] for pair in pairs]
        passed = np.array([r['strength'] >= THRESHOLD for r in records])
        values = passed.astype(float)
        if not targets:
            return values
        key = f'{sensor}{t}/{cap}'
        nodes[key] = []
        if passed.all():
            return values
        x = np.asarray([vector(r, dynamic) for r in records], dtype=np.float32)[~passed]
        y = np.column_stack(targets)[~passed]
        model = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=8, max_features=1.,
                                    random_state=75205, n_jobs=1)
        model.fit(x, y if y.shape[1]>1 else y[:,0])
        expected = model.predict(x).reshape(len(x), -1)
        values[~passed] = np.maximum(0., expected.max(axis=1))
        nodes[key] = [export_tree(t.tree_) for t in model.estimators_]
        return values

    first_b = {}
    for cap in (2, 4):
        nxt = stage('b', cap, cap, [])
        t = cap//2
        while t:
            nxt = stage('b', t, cap, [nxt - t*price])
            t //= 2
        first_b[cap] = nxt

    nxt = stage('a', 8, 8, [])
    for t in (4, 2, 1):
        nxt = stage('a', t, 8, [nxt - t*price, first_b[b_limit(t)] - 2*price])
    return Controller(dynamic, price, nodes)
