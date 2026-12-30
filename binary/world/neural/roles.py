"""Finite predictive readouts. No labels, hidden continuation or source IDs at query time."""
from dataclasses import dataclass, asdict
from itertools import combinations
import numpy as np

CAPACITY = 32
MAX_INPUTS = 8
HISTORY = 96                         # proposal evidence, in recording ordinals
BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.int64)


def numbering(values):
    ids = {}
    return [ids.setdefault(v, len(ids)) for v in values]


def residuals(terminal):
    """R136 on a finite ordered readout. Least significant input arrives first.

    Intern complete response vectors at the terminal boundary, then pull
    the readout back through BOTH possible next observations. Equivalence
    at step t means identical output for every continuation of length m-t.
    """
    n = len(terminal)
    if n < 2 or n > (1 << MAX_INPUTS) or n & (n - 1):
        raise ValueError('invalid block size')
    levels = []
    ids = list(terminal)
    while len(ids) > 1:
        half = len(ids) // 2
        pairs = list(zip(ids[:half], ids[half:]))
        unique = list(dict.fromkeys(pairs))
        levels.append(np.asarray(unique, dtype=np.int64))
        ids = numbering(pairs)
    return levels[::-1]


def run(levels, fields):
    state = np.zeros(len(fields), dtype=np.int64)
    for i, table in enumerate(levels):
        state = table[state, fields[:, i].astype(np.intp, copy=False)]
    return state


def spell(x, fields):
    return x[:, fields].astype(np.int64) @ (1 << np.arange(len(fields)))


def witness(x, outcomes, row, order):
    """Shrink an observed contrast until each one-coordinate deletion has support.

    All operands are bound at one site. Absence is only a hypothesis. A
    disjoint future block has to confirm the prediction before publication.
    """
    opp = x[outcomes != outcomes[row]]
    if not len(opp):
        return ()
    differs = opp[:, order] != x[row, order]
    needed = differs.sum(1)
    if not needed.all():
        return ()
    keep = []
    for j, f in enumerate(order):
        if (needed > differs[:, j]).all():
            needed -= differs[:, j]
        else:
            keep.append(int(f))
    if not 2 <= len(keep) <= MAX_INPUTS:
        return ()
    # Each opposite deletion witness agrees on every other retained term.
    for f in keep:
        rest = [v for v in keep if v != f]
        if not (opp[:, rest] == x[row, rest]).all(1).any():
            raise AssertionError('invalid deletion certificate')
    return tuple(sorted(keep))


def counts(x, y, sources, fields, bit):
    z = spell(x, fields)
    n = 1 << len(fields)
    hits = np.bincount(z, minlength=n)
    positive = np.bincount(z[BITS[y, bit] != 0], minlength=n)
    distinct = np.bincount(np.unique(sources * n + z) % n, minlength=n)
    return np.stack((hits, positive, distinct), 1)


def classes(rows):
    # An exact empirical claim is local to sensor, horizon and question.
    # Unseen rows never earn a substitution by matching another empty row.
    import math
    signatures = []
    for j, (n, p, support) in enumerate(rows):
        g = math.gcd(int(n), int(p)) or 1
        signatures.append((int(p)//g, int(n)//g) if support >= 4 else ('unknown', j))
    return numbering(signatures)


@dataclass
class Role:
    key: int
    fields: list
    bit: int
    rows: list
    depth: int
    product: int                 # -1 for an ordinary factor, else witness value
    generation: int

    def __post_init__(self):
        c = np.asarray(self.rows, dtype=np.int64)
        if (c.shape != (1 << len(self.fields), 3) or (c < 0).any()
                or (c[:, 1:] > c[:, :1]).any() or not (c[:, 2] >= 4).any()):
            raise ValueError('invalid or unsupported role')
        self.ids = classes(self.rows)
        self.levels = residuals(self.ids)
        self.reps = np.asarray([self.ids.index(i) for i in range(max(self.ids)+1)])
        self.merged = len(self.reps) < len(c)
        supported = c[:, 2] >= 4
        rates = c[:, 1] / np.maximum(1, c[:, 0])
        prior = c[:, 1].sum()/max(1, c[:, 0].sum())
        # Publish an actual class membership as an ordinary reusable bit.
        # Prefer a nontrivial quotient, retain a direct map when no swap exists.
        size = np.bincount(self.ids)[self.ids]
        choices = supported & (size > 1) if self.merged else supported
        weight = np.abs(rates-prior) * np.sqrt(c[:, 0])
        self.selected = int(self.ids[np.where(choices, weight, -1).argmax()])
        self.rate = rates[self.reps]
        self.known = supported[self.reps]
        self.prior = float(prior)

    def apply(self, x):
        return run(self.levels, x[:, self.fields])

    def gain(self, x, y):
        ids = self.apply(x)
        truth = BITS[y, self.bit]
        p = np.where(self.known[ids], self.rate[ids], self.prior)
        return (self.prior-truth)**2 - (p-truth)**2

    def broken(self, x, y, source):
        if not self.merged:
            return False
        # New measurements can invalidate an exact empirical equality. The
        # classifier stays frozen. Never split old pooled counts by guessing.
        extra = counts(x, y, source, self.fields, self.bit)
        prior = np.asarray(self.rows)
        n, p, _ = (prior + extra).T
        rep = self.reps[self.ids]
        return bool(np.any(p * n[rep] != p[rep] * n))


def verified_rows(verified, fields):
    """Rows on which all input roles are supported, including their ancestors."""
    masks = [verified[i] for i in fields if i in verified]
    if not masks:
        return slice(None)
    keep = np.logical_and.reduce(masks)
    return slice(None) if keep.all() else keep


def traced_expand(x, roles):
    """The zero stored for a missing role must never certify a negative."""
    verified = {}
    if not roles:
        return x, verified
    width = max([x.shape[1]] + [r.key+1 for r in roles])
    out = np.zeros((len(x), width), dtype=np.uint8)
    out[:, :x.shape[1]] = x
    for r in roles:
        ids = r.apply(out)
        known = r.known[ids]
        for f in r.fields:
            if f in verified:
                known &= verified[f]
        verified[r.key] = known
        out[:, r.key] = known & (ids == r.selected)
    return out, verified


def expand(x, roles):
    return traced_expand(x, roles)[0]


def propose(x, y, src, roles, generation, seed):
    """Rotate a bounded search across raw features and all live classes."""
    if len(x) < 64:
        return []
    raw = x.shape[1]
    z, verified = traced_expand(x, roles)
    rng = np.random.default_rng(seed)
    live = [r.key for r in roles]
    menu = list(map(int, rng.permutation(raw)[:14])) + live
    menu = [i for i in menu if z[:, i].min() != z[:, i].max()]
    if not menu:
        return []
    old = {(tuple(sorted(r.fields)), r.bit) for r in roles}
    depths = {r.key: r.depth for r in roles}
    candidates = {}
    # Full pair competition with no singleton screen. Score reduction in
    # empirical squared error for ALL observed response coordinates.
    tests = [(i,) for i in menu] + list(combinations(menu, 2))
    work = BITS[y]
    base = work.mean(0)
    for fields in tests:
        fields = tuple(sorted(fields))
        # A class bit alone could be promoted as a copy of itself forever.
        if len(fields) == 1 and fields[0] in depths:
            continue
        rows = verified_rows(verified, fields)
        code = spell(z[rows], fields)
        if not len(code):
            continue
        targets = work[rows]
        n = 1 << len(fields)
        freq = np.bincount(code, minlength=n)
        positives = np.stack([np.bincount(code, weights=targets[:, j], minlength=n)
                              for j in range(8)], 1)
        residual = positives - freq[:, None]*(base if len(code) == len(z) else targets.mean(0))
        gain = ((residual**2)/np.maximum(freq[:, None], 1)).sum(0)
        for bit in np.argsort(-gain)[:2]:
            if gain[bit] > 1:
                candidates[fields, int(bit)] = -1

    # In each mixed class pick a contradictory outcome, then shrink a new
    # conjunction of unused coordinates on that same set of sites.
    for _ in range(12):
        parent = roles[int(rng.integers(len(roles)))] if roles else None
        bit = parent.bit if parent else int(rng.integers(8))
        j = int(rng.integers(len(x)))
        rows = slice(None)
        if parent:
            if not verified[parent.key][j]:
                continue
            rows = verified[parent.key] & (z[:, parent.key] == z[j, parent.key])
        part, ypart = z[rows], work[rows, bit]
        if len(part) < 16:
            continue
        k = int(rng.integers(len(part)))
        order = [i for i in rng.permutation(menu) if (not parent or i != parent.key)
                 and (i not in verified or verified[i][rows].all())]
        subset = witness(part, ypart, k, order)
        if subset:
            fields = tuple(sorted(subset + ((parent.key,) if parent else ())))
            if len(fields) <= MAX_INPUTS:
                candidates[fields, bit] = int(spell(part[k:k+1], fields)[0])
    ranked = []
    for (fields, bit), product in candidates.items():
        if (fields, bit) in old:
            continue
        rows = verified_rows(verified, fields)
        sites = z[rows]
        table = counts(sites, y[rows], src[rows], fields, bit)
        if np.count_nonzero(table[:, 2] >= 4) < 2:
            continue
        if product >= 0 and table[product, 2] < 4:
            continue
        depth = 1 + max(depths.get(i, 0) for i in fields)
        r = Role(-1, list(fields), bit, table.tolist(), depth, product, generation)
        if depth > 1:
            # A compound must use every operand. Require a supported swap
            # changing just that operand to change the published bit.
            ids = np.asarray(r.ids)
            known = r.known[ids]
            selected = ids == r.selected
            indexes = np.arange(len(ids))
            if any(not (known & known[flip] & (selected != selected[flip])).any()
                   for flip in (indexes ^ (1 << i) for i in range(len(fields)))):
                continue
            # Avoid chains that alternate an already represented partition
            # and its inverse (for example, repeatedly XORing the same cue).
            site = spell(sites, fields)
            usable = known[site]
            label = selected[site[usable]]
            if any(verified[f][rows][usable].all() and
                   np.unique(label ^ sites[usable, f]).size == 1 for f in live):
                continue
        delta = float(r.gain(sites, y[rows]).sum() / len(z))
        if delta > 0:
            ranked.append((delta/(len(table)+len(fields)+8), r))
    ranked.sort(key=lambda p: -p[0])
    # Reserve space for a product and a child even when an easier raw
    # association dominates. All proposals still need forward evidence.
    selected = []
    for condition in (lambda r: r.product >= 0, lambda r: r.depth > 1,
                      lambda r: r.merged, lambda r: True):
        for _, role in ranked:
            if condition(role) and role not in selected:
                selected.append(role)
                if len(selected) >= 8:
                    return selected
                break
    for _, role in ranked:
        if len(selected) >= 8:
            break
        if role not in selected:
            selected.append(role)
    return selected


class Discovery:
    def __init__(self, width, seed):
        self.width = width
        self.seed = seed
        self.live, self.pending = [], []
        self.ring = []
        self.stats = dict(proposed=0, published=0, compounds=0, quotients=0, products=0,
                          refused=0, invalidated=0, max_depth=0, child_swaps=0)

    def revoke(self, keys):
        pending = set(keys)
        for r in self.live:
            if pending.intersection(r.fields):
                pending.add(r.key)
        self.live = [r for r in self.live if r.key not in pending]
        self.pending = [r for r in self.pending if not pending.intersection(r.fields)]
        self.stats['invalidated'] += len(pending)

    def update(self, x, y, src, end):
        if len(x):
            if (x.shape != (len(x), self.width) or len(x) > 192 or
                    y.shape != (len(x),) or src.shape != (len(x),) or
                    src.min() < 0 or src.max() >= end or (x < 0).any() or
                    (x > 1).any() or y.min() < 0 or y.max() > 255):
                raise ValueError('invalid discovery batch')
            # Keep the serialized ring's three dtypes independent of caller.
            x = x.astype(np.uint8, copy=False)
            y = y.astype(np.uint8, copy=False)
            src = src.astype(np.int64, copy=False)
            z, verified = traced_expand(x, self.live)
            self.revoke([r.key for r in self.live
                         if r.broken(z[verified[r.key]], y[verified[r.key]], src[verified[r.key]])])
            self.ring.append((x.copy(), y.copy(), src.copy()))
        self.ring = [b for b in self.ring if b[2].min() >= end-HISTORY]
        if end % 32 or not self.ring:
            return
        a, b, s = [np.concatenate(seq) for seq in zip(*self.ring)]
        z, verified = traced_expand(a, self.live)
        for r in self.pending:
            later = s >= r.generation
            for f in r.fields:
                if f in verified:
                    later &= verified[f]
            if later.sum() < 16 or r.broken(z[later], b[later], s[later]):
                continue
            gains = r.gain(z[later], b[later])
            records, idx = np.unique(s[later], return_inverse=True)
            if len(records) < 4:
                continue
            per = np.bincount(idx, weights=gains) / np.bincount(idx)
            left, right = np.array_split(per, 2)
            if min(left.mean(), right.mean()) <= 0:
                continue
            ids = r.apply(z[later])
            if len(np.unique(s[later][ids == r.selected])) < 2:
                continue
            if r.product >= 0 and not (spell(z[later], r.fields) == r.product).any():
                continue
            used = {v.key for v in self.live}
            free = next((k for k in range(self.width, self.width+CAPACITY) if k not in used), None)
            if free is None:
                self.stats['refused'] += 1
                continue
            r.key = free
            self.stats['published'] += 1
            self.stats['max_depth'] = max(r.depth, self.stats['max_depth'])
            self.stats['compounds'] += int(r.depth > 1)
            self.stats['quotients'] += int(r.merged)
            self.stats['products'] += int(r.product >= 0)
            self.stats['child_swaps'] += int(any(p.merged and p.key in r.fields for p in self.live))
            self.live.append(r)
        self.pending = propose(a, b, s, self.live, end, self.seed+end)
        self.stats['proposed'] += len(self.pending)

    def state_dict(self):
        return dict(live=[asdict(r) for r in self.live], pending=[asdict(r) for r in self.pending],
                    stats=self.stats.copy(), ring=[[a.tobytes() for a in b] for b in self.ring])

    def load_state_dict(self, state):
        self.live = [Role(**d) for d in state['live']]
        self.pending = [Role(**d) for d in state['pending']]
        self.stats = state['stats'].copy()
        self.ring = [(np.frombuffer(x, np.uint8).reshape(-1, self.width),
                      np.frombuffer(y, np.uint8), np.frombuffer(s, np.int64))
                     for x, y, s in state['ring']]
        if len(self.live) > CAPACITY or len(self.pending) > 8 or len(self.ring) > HISTORY // 8:
            raise ValueError('role budget exceeded')
        known = set(range(self.width))
        for r in self.live + self.pending:
            if not set(r.fields) <= known or len(r.rows) != 1 << len(r.fields):
                raise ValueError('dangling or cyclic role')
            if r.key >= 0:
                if r.key in known or r.key >= self.width + CAPACITY:
                    raise ValueError('duplicate role')
                known.add(r.key)
