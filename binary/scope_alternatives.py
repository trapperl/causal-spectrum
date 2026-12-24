"""119. Keep every target explanation consistent with a perfect replay."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

import extend_inputs as grid
import scope_consistency as solver
import scope_design as design
import scope_questions as questions


WINDOW = questions.WINDOW
POLICIES = ('safe', 'target', 'pair', 'trust')


def _supports(v, offsets, pins, bit):
    support, count = solver.solve([v], [offsets[bit]], [pins[bit]])
    if count == 1 and (support[0].sum(0) == 1).all() and support[0].any(1).all():
        return support[0].argmax(0).reshape(design.N, design.N)


def _pairing(source, full_moves):
    """A full command has at most three distinct moves on either layout."""
    a, b = [questions.candidates(x, y) for x, y in source]
    a = a[[WINDOW.index(d) for d in full_moves]]
    same = (a.sum(0) == 1) & (b.sum(0) == 1)
    return Counter((int(i), WINDOW[j]) for i, j in
                   zip(a[:, same].argmax(0), b[:, same].argmax(0), strict=True))


def _options(graph, view, bit, labels, known):
    """Enumerate the remaining assignments including repeated movements.

    The two known offsets must occur. A third class can use any offset,
    including either known one. Departures are a cheap necessary filter.
    """
    possible = questions.candidates(view.x, view.y)
    allowed = [set(d for d, ok in zip(WINDOW, possible[:, labels.ravel() == j].all(1),
                                      strict=True) if ok) for j in range(3)]
    triples = sorted({t for d in WINDOW for t in permutations((*known, d))})
    for t in triples:
        if all(d in a for d, a in zip(t, allowed, strict=True)):
            route = design.indices(t, labels)
            if np.array_equal(design.predict(graph, view.x, route, bit), view.y):
                yield t


@dataclass
class Family:
    command: int
    labels: np.ndarray
    full_route: np.ndarray
    options: list
    witnesses: Counter

    def routes(self, i):
        result = [self.full_route, self.full_route]
        result[self.command] = design.indices(self.options[i], self.labels)
        return np.stack(result)

    def compatible(self, i):
        return all(self.options[i][j] == d for j, d in self.witnesses)

    def split(self, pool, policy):
        """Minimize indistinguishable ordered pairs, then use transfer to break ties."""
        favored = [i for i in pool if self.compatible(i)] if policy == 'safe' else []
        def cost(indices, j):
            bins = Counter(self.options[i][j] for i in indices)
            return sum(n*n for n in bins.values())
        ranks = [(cost(pool, j), cost(favored, j), int(np.flatnonzero(self.labels == j)[0]))
                 for j in range(3)]
        return min(ranks)[2]

    def simultaneous(self, pool):
        """Find two representatives with private, unoccupied destinations."""
        for j, k in combinations(range(3), 2):
            codes = {(self.options[i][j], self.options[i][k]) for i in pool}
            if len(codes) != len(pool):
                continue
            first = int(np.flatnonzero(self.labels == j)[0])
            second = np.flatnonzero(self.labels == k)
            a = solver.addresses(sorted({x for x, _ in codes}))[:, first]
            b = solver.addresses(sorted({y for _, y in codes}))[:, second]
            good = ~np.isin(second, a) & ~np.isin(b, np.append(a, first)).any(0)
            if good.any():
                return [first, int(second[good][0])]
        return None

    def ask(self, graph, policy, observe):
        """No layout, correct offsets, challenge seed or future inputs here."""
        prior = [i for i in range(len(self.options)) if policy != 'trust' or self.compatible(i)]
        pool = prior or list(range(len(self.options)))
        prior = pool
        queries = []
        for _ in range(2):
            if len(pool) <= 1:
                break
            sites = self.simultaneous(pool) if policy == 'pair' else None
            if sites is None:
                sites = [self.split(pool, policy)]
            x = np.zeros_like(self.labels, dtype='u1')
            x.flat[sites] = 1
            # Commit the entire counterfactual partition before the actual response.
            bins = {}
            for i in pool:
                y = design.predict(graph, x, self.routes(i)[self.command], self.command)
                bins.setdefault(grid._hash(x, y), []).append(i)
            rec = dict(sites=sites, patterns=len(bins), before=len(pool),
                       worst=max(map(len, bins.values())), outcomes=bins)
            response = observe(self.command, x)
            xy = grid._hash(x, response)
            pool = bins.get(xy, [])
            queries.append(dict(**rec, xy=xy, after=len(pool)))
        return dict(prior=prior, queries=queries, choice=pool[0] if pool else 0,
                    survivors=pool, certified=len(pool) == 1)


def infer(graph, views, offsets, pins, source):
    if sorted(map(len, offsets)) != [2, 3]:
        return None
    b = next(i for i, d in enumerate(offsets) if len(d) == 2)
    if pins[b] is not None or views[b].error.any():
        return None
    full = 1-b
    labels = _supports(views[full], offsets, pins, full)
    if labels is None:
        return None
    route = design.indices(offsets[full], labels)
    v = views[full]
    if not np.array_equal(design.predict(graph, v.x, route, full), v.y):
        return None
    options = list(_options(graph, views[b], b, labels, offsets[b]))
    if not options:
        return None
    evidence = _pairing([source[full], source[b]], offsets[full])
    return Family(b, labels, route, options, evidence)


def learn(graph, views, offsets, pins, source, observe):
    family = infer(graph, views, offsets, pins, source)
    if family is None:
        return None, None
    arms = {k: family.ask(graph, k, observe) for k in POLICIES}
    record = dict(command=family.command, options=[[list(d) for d in t] for t in family.options],
                  witnesses=[[j, list(d), n] for (j, d), n in sorted(family.witnesses.items())],
                  arms=arms)
    return {k: family.routes(v['choice']) for k, v in arms.items()}, record
