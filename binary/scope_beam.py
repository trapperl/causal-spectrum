"""120. Score the same candidate forecasts at several resolutions."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

import certify118
import fast120
import scope_flow as step
import weights120


DEPTHS = (8, 16, 24, 32)
# Criterion and whether to spend some of the later budget earlier.
ARMS = {'cells': ('cells', False), 'region4': ('region4', False),
        'region12': ('region12', False), 'equal': ('equal', False),
        'learned': ('learned', False), 'early': ('cells', True),
        'both': ('learned', True), 'log': ('log', False), 'log_early': ('log', True)}


def widths(depth, early):
    """Parents at depths 0 through depth-1. Keep the exact size of the last beam."""
    if depth not in DEPTHS:
        raise ValueError('Unsupported depth')
    sizes = [min(8, 1 << t) for t in range(depth)]
    if early:
        end = 2+depth//4
        extra = 0
        for t in range(4, end+1):
            sizes[t] += 4
            extra += 4*(depth-t)
        # Remove the same integer number of slots from every later beam,
        # then pay the remainder with one more slot at selected depths.
        uniform, remainder = divmod(extra, sum(range(1, depth-end)))
        for t in range(end+1, depth):
            sizes[t] -= uniform
            if depth-t <= remainder:
                sizes[t] -= 1
                remainder -= depth-t
        if remainder or min(sizes) < 1 or any(b > 2*a for a, b in zip(sizes, sizes[1:])):
            raise ValueError('Infeasible allocation')
    return sizes


def cost(sizes):
    n = len(sizes)
    return dict(transitions=2*sum(sizes), estimates=2*sum(w*(n-i-1) for i, w in enumerate(sizes)),
                leaves=2*sizes[-1])


def _criteria(expectation, wanted, h, model):
    """Input is occupancy after one candidate action and h-1 unknown ones."""
    delta = expectation-wanted
    cell = (delta**2).sum((1, 2))
    pooled = [weights120.previous._pool(delta, s) for s in (4, 12)]
    region4, region12 = [(p**2).mean((1, 2)) for p in pooled]
    equal, learned = weights120.coefficients(model, h)
    losses = np.stack((cell/wanted.size, region4, region12))
    # Marginal log loss penalizes a goal event assigned very little mass.
    probability = np.where(wanted, expectation, 1.-expectation)
    log = -np.log(np.clip(probability, 1e-6, 1.)).sum((1, 2))
    def blend(weights):
        return (losses*weights[:, None]).sum(0)
    return dict(cells=cell, region4=region4, region12=region12, equal=blend(equal),
                learned=blend(learned), log=log)


@dataclass
class Plan:
    word: int
    prediction: np.ndarray
    kept: list
    work: dict

    def score(self, actual, goal, requested):
        depth = len(self.kept)
        drop = next((i for i, row in enumerate(self.kept, 1)
                     if requested >> (depth-i) not in row), 0)
        error = int((actual != goal).sum())
        return dict(chosen=self.word, reached=error == 0, original=self.word == requested,
                    error=error, model_error=int((self.prediction != actual).sum()),
                    expected_error=int((self.prediction != goal).sum()),
                    prediction=sha256(self.prediction.tobytes()).hexdigest(),
                    drop=drop, kept=self.kept, **self.work)


class Planner:
    """Run multiple policies in lockstep, sharing only identical calculations."""
    def __init__(self, graph, routes, start, model):
        certify118.audit(graph)
        self.flow = fast120.Flow(routes, start)
        self.routes = routes
        self.start = start
        self.tables = [step._compile(graph, b) for b in (0, 1)]
        self.model = model

    def plan(self, goal, depth, policies=ARMS):
        sizes = {k: widths(depth, ARMS[k][1]) for k in policies}
        active = {k: np.array([0], dtype=int) for k in policies}
        trace = {k: [] for k in policies}
        parents, boards = np.array([0], dtype=np.int64), self.start[None]
        for t in range(depth):
            children = np.concatenate([step._advance(self.tables[b], boards, self.routes[b], b)
                                       for b in (0, 1)])
            words = np.concatenate((2*parents, 2*parents+1))
            remaining = depth-t-1
            if remaining:
                guess = self.flow.project(children, remaining)
                scores = _criteria(guess, goal == 1, remaining+1, self.model)
            else:
                exact = (children != goal).sum((1, 2))
            for k, idx in active.items():
                # A method can only rank children of its own survivors.
                candidates = np.concatenate((idx, idx+len(parents)))
                loss = scores[ARMS[k][0]] if remaining else exact
                order = np.lexsort((words[candidates], loss[candidates]))
                count = sizes[k][t+1] if remaining else min(8, len(order))
                active[k] = candidates[order[:count]]
                trace[k].append(words[active[k]].tolist())
            if remaining:
                union = np.unique(np.concatenate(list(active.values())))
                boards, parents = children[union], words[union]
                active = {k: np.searchsorted(union, idx) for k, idx in active.items()}
        children.setflags(write=False)
        return {k: Plan(trace[k][-1][0], children[idx[0]], trace[k], cost(sizes[k]))
                for k, idx in active.items()}
