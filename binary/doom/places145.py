"""A directed landmark graph built from successful sensor histories alone."""

from collections import Counter, deque

import numpy as np

from .landmarks144 import HISTORY, SIZE, context


MAX_NODES = 192
EXIT = -1
RADIUS = 9
WEIGHT = (4 + 2 + 1) * SIZE


def _history(trail):
    """Newest first. Only the current signature and last two approaches matter."""
    if not trail:
        raise ValueError("No sensory history")
    raw = context(trail)
    if len(raw) != HISTORY*SIZE or any(len(x) != SIZE for x in trail[-HISTORY:]):
        raise ValueError("Expected 40 bytes per observation")
    return bytes(raw)


def _cost(table, query):
    # int16 handles byte differences. Weighted sum <= 7 * 40 * 255 = 71,400.
    d = np.abs(table-query).sum(axis=2, dtype=np.int32)
    return 4*d[:, 0] + 2*d[:, 1] + d[:, 2]


def _table(rows):
    return np.frombuffer(b"".join(rows), np.uint8).reshape(-1, HISTORY, SIZE).astype(np.int16)


class Places:
    """Nodes group similar three-sample histories without clock or coordinate data."""

    def __init__(self, centers, links, observations):
        n = len(centers)
        if (not 1 <= n <= MAX_NODES or any(len(row) != HISTORY*SIZE for row in centers)
                or type(observations) is not int or observations < n):
            raise ValueError("Invalid sensory map")
        self._centers = tuple(centers)
        self._table = _table(centers)
        self._links = tuple(sorted(tuple(link) for link in links))
        self._observations = observations
        # Reverse breadth-first search. Distance counts changes of place and
        # a final observed transition to an exit, never elapsed decisions.
        incoming = [[] for _ in range(n+1)]
        for src, dst, count in self._links:
            if not (0 <= src < n and EXIT <= dst < n and dst != src and count > 0):
                raise ValueError("Invalid directed crossing")
            incoming[dst].append(src)  # EXIT is -1, the dedicated last slot.
        distance = [None]*n + [0]
        queue = deque([EXIT])
        while queue:
            dst = queue.popleft()
            for src in incoming[dst]:
                if distance[src] is None:
                    distance[src] = 1+distance[dst]
                    queue.append(src)
        self._hops = distance[:-1]
        if None in self._hops:
            raise ValueError("Winning history has an unreachable landmark")

    @classmethod
    def fit(cls, trails):
        paths = []
        for trail in trails:
            if not trail:
                raise ValueError("Empty winning trail")
            paths.append([_history(trail[max(0, i-HISTORY+1):i+1]) for i in range(len(trail))])
        if not paths:
            raise ValueError("No winning trails")
        counts = Counter(x for path in paths for x in path)
        # Farthest-first covering from the most common example. Sorting breaks
        # ties consistently under permutations of the same winning episodes.
        keys = sorted(counts)
        table = _table(keys)
        nearest = np.full(len(keys), WEIGHT*255+1, dtype=np.int32)
        labels = np.zeros(len(keys), dtype=np.int32)
        next_id = max(range(len(keys)), key=lambda i: counts[keys[i]])
        centers = []
        while len(centers) < MAX_NODES:
            costs = _cost(table, table[next_id])
            labels[costs < nearest] = len(centers)
            np.minimum(nearest, costs, out=nearest)
            centers.append(keys[next_id])
            next_id = int(nearest.argmax())
            if nearest[next_id] <= RADIUS*WEIGHT:
                break

        nodes = dict(zip(keys, labels.tolist(), strict=True))
        links = Counter()
        for path in paths:
            src = nodes[path[0]]
            for x in path[1:]:
                dst = nodes[x]
                if dst != src:
                    links[src, dst] += 1
                src = dst
            links[src, EXIT] += 1
        return cls(centers, [(a, b, count) for (a, b), count in links.items()], sum(counts.values()))

    def locate(self, trail):
        """Error and runner-up gap are 4:2:1 recency-weighted mean byte differences."""
        query = np.frombuffer(_history(trail), np.uint8).reshape(HISTORY, SIZE)
        costs = _cost(self._table, query)
        node = int(costs.argmin())
        first = int(costs[node])
        second = int(np.partition(costs, 1)[1]) if len(costs) > 1 else first
        return dict(node=node, distance=self._hops[node], error=(first+WEIGHT//2)//WEIGHT,
                    margin=(second-first)//WEIGHT)

    def stats(self):
        return dict(nodes=len(self._centers), edges=len(self._links),
                    exits=sum(dst == EXIT for _, dst, _ in self._links),
                    trails=sum(count for _, dst, count in self._links if dst == EXIT),
                    observations=self._observations, max_distance=max(self._hops))

    def to_dict(self):
        return dict(centers=[row.hex() for row in self._centers],
                    links=[list(link) for link in self._links], observations=self._observations)

    @classmethod
    def from_dict(cls, data):
        return cls([bytes.fromhex(x) for x in data["centers"]], data["links"], data["observations"])
