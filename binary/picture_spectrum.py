"""Bidirectional picture memory. All arithmetic on measured pixels is integer.

The observable relation at a block is (block, spelling, task and name,
previous spelling, next spelling). This is a finite empirical interface.
The learner does not assume that absent pictures are impossible.
"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

import numpy as np

from effect_rows import EffectTable


def _split(group, rows):
    """Factor the empirical joint distribution at every exact product cut."""
    if len(group) > 1:
        total = len(rows)
        for k in range(len(group) - 1):
            for subset in combinations(group[1:], k):
                left = (group[0],) + subset
                right = tuple(i for i in group if i not in left)
                a, b = rows[:, left], rows[:, right]
                pairs = Counter((x.tobytes(), y.tobytes()) for x, y in zip(a, b))
                p, q = Counter(), Counter()
                for (x, y), count in pairs.items():
                    p[x] += count
                    q[y] += count
                if len(p) * len(q) == len(pairs) and all(
                        count * total == p[x] * q[y] for (x, y), count in pairs.items()):
                    yield from _split(left, rows)
                    yield from _split(right, rows)
                    return
    yield group


def discover(rows, width):
    """Order coordinates by measured dependence, then factor bounded groups.

    The first question maximizes disagreements. Each following question
    maximizes the absolute determinant of the co-occurrence table with
    the preceding one. No location or adjacency graph is supplied.
    """
    n = len(rows)
    masks = [int.from_bytes(r.tobytes(), 'little') for r in np.packbits(rows.T, axis=1)]
    ones = [m.bit_count() for m in masks]
    variation = [v * (n - v) for v in ones]
    free = {j for j, count in enumerate(variation) if count}
    path, evidence = [], []
    while free:
        if path:
            i = path[-1]
            def weight(j):
                both = (masks[i] & masks[j]).bit_count()
                return abs(n * both - ones[i] * ones[j]), variation[j], -j
            j = max(free, key=weight)
            both = (masks[i] & masks[j]).bit_count()
            evidence.append((i, j, n - ones[i] - ones[j] + both,
                             ones[j] - both, ones[i] - both, both))
        else:
            j = max(free, key=lambda v: (variation[v], -v))
        path.append(j)
        free.remove(j)
    groups = []
    for start in range(0, len(path), width):
        groups.extend(_split(tuple(path[start:start + width]), rows))
    return groups, evidence


def _grid(pixels):
    x = np.asarray(pixels)
    if x.dtype.kind not in 'uib' or x.size == 0 or x.min() < 0 or x.max() > 1:
        raise ValueError('expected binary image')
    return np.ascontiguousarray(x, dtype=np.uint8)


def _pick(pool, rng):
    """Uniform integer index by rejection. No floating draws."""
    while True:
        i = rng.getrandbits((len(pool) - 1).bit_length())
        if i < len(pool):
            return pool[i]


def _mode(weights):
    if not weights:
        return None
    top = Counter(weights).most_common(2)
    return None if len(top) == 2 and top[0][1] == top[1][1] else top[0][0]


class Pictures:
    def __init__(self, images, tags, width=6, control='learned'):
        data = _grid(images)
        tags = list(tags)
        if data.ndim != 3 or len(tags) != len(data) or not all(
                isinstance(t, tuple) and len(t) == 2 and all(type(v) is str for v in t)
                for t in tags):
            raise ValueError('expected (n,h,w) images and (domain, name) tags')
        if type(width) is not int or not 1 <= width <= 8:
            raise ValueError('width must be 1..8')
        self.shape = data.shape[1:]
        x = data.reshape(len(data), -1)
        self.template = x[0].copy()
        self.groups, self.evidence = discover(x, width)
        if control == 'single':
            self.groups = [(k,) for g in self.groups for k in g]
        elif control == 'shuffled':
            path = [k for g in self.groups for k in g]
            Random(146).shuffle(path)
            self.groups = [tuple(path.pop() for _ in g) for g in self.groups]
        elif control != 'learned':
            raise ValueError('unknown control')
        self.examples = defaultdict(list)
        for j, tag in enumerate(tags):
            self.examples[tag].append(j)
        # A row carries the entire outside assignment at this interface.
        table = EffectTable(('name', 'surround'))
        codes = self.encode(data)
        for j, row in enumerate(codes):
            for b, code in enumerate(row):
                history = (b, code)
                table.add(history, 'name', tags[j])
                table.add(history, 'surround', (b, tags[j], row[b-1] if b else -1,
                                               row[b+1] if b+1 < len(row) else -1))
        self.table = table.freeze()
        self.codes = codes
        self.names = {}
        self.transitions = defaultdict(list)
        self.repairs = defaultdict(Counter)
        self.sources = defaultdict(list)
        self.cross = set()
        witnesses = []
        for b, group in enumerate(self.groups):
            known = sorted({row[b] for row in codes})
            base = (b, known[0])
            for code in known:
                key = (b, code)
                role = table.label(key)
                answer = table.row(key, 'name')
                self.names[role] = answer
                if len({tag[0] for tag, _ in answer}) > 1:
                    self.cross.add(role)
                if code != base[1]:
                    question = table.probe(base, key)
                    if question is not None:
                        witnesses.append((b, base[1], code, question))
        self.witnesses = witnesses
        # Any equal full-page laws also have equal local projections. Check
        # only the surviving candidate pairs, comparing every outside bit.
        self.page_table = self._page_refinement(tags)
        for j, row in enumerate(codes):
            roles = self._roles(row)
            for b, role in enumerate(roles):
                prev = roles[b-1] if b else -1
                nxt = roles[b+1] if b+1 < len(row) else -1
                self.transitions[tags[j], b, prev].append(role)
                self.sources[role].append(j)
                self.repairs[tags[j], b, prev, nxt][row[b]] += 1

    def _page_refinement(self, tags):
        members = defaultdict(set)
        for row in self.codes:
            for b, code in enumerate(row):
                members[self.table.label((b, code))].add((b, code))
        candidates = {key for group in members.values() if len(group) > 1 for key in group}
        page = EffectTable(('page',))
        for tag, row in zip(tags, self.codes):
            raw = bytes(row)
            for b, code in enumerate(row):
                if (b, code) in candidates:
                    page.add((b, code), 'page', (b, tag, raw[:b] + raw[b+1:]))
        return page.freeze()

    def encode(self, images):
        a = _grid(images)
        if a.ndim != 3 or a.shape[1:] != self.shape:
            raise ValueError('image shape mismatch')
        rows = a.reshape(len(a), -1)
        if not self.groups:
            return [()] * len(a)
        codes = [np.packbits(rows[:, g], axis=1, bitorder='little')[:, 0].tolist()
                 for g in self.groups]
        return list(zip(*codes))

    def _roles(self, codes):
        return tuple(self.table.label((b, code)) for b, code in enumerate(codes))

    def read(self, image, domain):
        """Sum integer-scaled name probabilities across supported parts."""
        roles = self._roles(self.encode([image])[0])
        scores = Counter()
        for role in roles:
            if role is not None:
                row = self.names[role]
                n = sum(count for (d, _), count in row if d == domain)
                for (d, name), count in row:
                    if d == domain:
                        scores[name] += (count << 24) // n
        return _mode(scores)

    def draw(self, tag, seed, independent=False):
        """Return a binary composition and the source row of each emitted part."""
        if tag not in self.examples or type(seed) is not int:
            raise ValueError('expected a fitted tag and an integer seed')
        rng = Random(seed)
        previous = -1
        image, trace = self.template.copy(), []
        for b, group in enumerate(self.groups):
            if independent:
                example = _pick(self.examples[tag], rng)
                previous = self.table.label((b, self.codes[example][b]))
            else:
                previous = _pick(self.transitions[tag, b, previous], rng)
            j = _pick(self.sources[previous], rng)
            code = self.codes[j][b]
            for k, slot in enumerate(group):
                image[slot] = (code >> k) & 1
            trace.append(j)
        return image.reshape(self.shape), trace

    def restore(self, image, tag, missing):
        """Recover one erased learned block from both neighboring roles and tag."""
        if not 0 <= missing < len(self.groups):
            raise ValueError('invalid missing block')
        x = _grid(image).copy()
        x.flat[list(self.groups[missing])] = 0
        roles = self._roles(self.encode([x])[0])
        prev = roles[missing-1] if missing else -1
        nxt = roles[missing+1] if missing+1 < len(roles) else -1
        key = tag, missing, prev, nxt
        code = _mode(self.repairs.get(key, {}))
        if code is None:
            return None
        for k, slot in enumerate(self.groups[missing]):
            x.flat[slot] = (code >> k) & 1
        return x

    def audit(self):
        return dict(table=self.table.audit(), shared_roles=len(self.cross),
                    full_page_candidate_check=self.page_table.audit(),
                    groups=self.groups, path_tables=self.evidence,
                    separating_questions=self.witnesses)
