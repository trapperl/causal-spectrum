"""174. A fresh evidence census per pass, with persistent, byte-bounded roles.

The training fold is fixed by recording. Re-reading a window never increments
a published table. Both confirmation panels are reused tests of consistency,
not fresh independent trials at each epoch. Only the search menu rotates.
"""
from dataclasses import asdict
from itertools import combinations

import numpy as np

if __package__:
    from .roles import BITS, MAX_INPUTS, Discovery, Role, spell, traced_expand, witness
else:
    from roles import BITS, MAX_INPUTS, Discovery, Role, spell, traced_expand, witness

BASE = 4096
GEN = 1 << 32                 # disjoint from 173's recording ordinals


def fold(src, epoch, seed):
    """One discovery half (0), two confirmation quarters (1,2).

    Rotate within blocks of four absolute IDs, independently of missing
    captions, window order, and epoch. Never train on a former test ID.
    """
    if epoch < 0:
        raise ValueError('negative epoch')
    s = np.asarray(src)
    if s.dtype.kind not in 'iu' or s.ndim != 1 or (s < 0).any() or (s >= GEN).any():
        raise ValueError('invalid source')
    s = s.astype(np.int64, copy=False)
    shift = (((s // 4) * 1103515245 + int(seed)) >> 16) & 3
    return np.array([0, 0, 1, 2], np.uint8)[(s + shift) & 3]


def _cost(r):
    # Conservative CPython resident charge. Each power-of-two table slot
    # pays for its row, three int objects, label, representative, rate,
    # support, residual edges and a serialized copy. Each level pays for
    # its own ndarray and the operand. Fixed charge covers role metadata.
    return 4096 + 512 * (len(r.rows) + len(r.fields))


def charge(graph):
    return BASE + sum(_cost(r) for r in graph.live)


class Growth(Discovery):
    """The 173 query contract, with a byte limit instead of a slot limit."""
    def __init__(self, width, seed, budget):
        super().__init__(width, seed)
        if not isinstance(budget, int) or budget < BASE:
            raise ValueError('insufficient graph budget')
        self.budget = budget
        self.epoch = -1

    def update(self, *args):
        raise ValueError('174 requires one census per epoch')

    def state_dict(self):
        state = super().state_dict()
        state.update(epoch=self.epoch, width=self.width, seed=self.seed)
        return state

    def load_state_dict(self, state):
        epoch = state['epoch']
        if (state['width'] != self.width or state['seed'] != self.seed
                or type(epoch) is not int or not 0 <= epoch < GEN
                or state['ring'] or state['pending'] or set(state['stats']) != set(self.stats)
                or any(type(v) is not int or v < 0 for v in state['stats'].values())):
            raise ValueError('invalid growth state')
        depth = dict.fromkeys(range(self.width), 0)
        live, size = [], BASE
        for d in state['live']:
            key, fields = d['key'], d['fields']
            if (not 1 <= len(fields) <= MAX_INPUTS or len(set(fields)) != len(fields)
                    or not all(f in depth for f in fields) or key in depth or key < self.width
                    or key >= self.width + max(32, self.budget // 4096)
                    or not 0 <= d['bit'] < 8 or not -1 <= d['product'] < len(d['rows'])
                    or not 0 <= d['generation'] <= GEN + epoch
                    or d['depth'] != 1 + max(depth[f] for f in fields)
                    or len(d['rows']) != 1 << len(fields)):
                raise ValueError('invalid growth dependency')
            r = Role(**d)
            size += _cost(r)
            if size > self.budget:
                raise ValueError('role budget exceeded')
            depth[key] = r.depth
            live.append(r)
        self.live, self.epoch, self.stats = live, epoch, state['stats'].copy()


def install(memory, budget):
    """Install the 174 readers on newly constructed scopes before restore."""
    if any(s.graph.live or s.graph.pending or s.graph.ring for s in memory.scopes):
        raise ValueError('cannot replace a populated graph')
    for s in memory.scopes:
        s.graph = Growth(s.width, s.graph.seed, budget)


def _mask(verified, fields, n):
    keep = np.ones(n, bool)
    for f in fields:
        if f in verified:
            keep &= verified[f]
    return keep


def _table(code, truth, src, size):
    n = np.bincount(code, minlength=size)
    p = np.bincount(code[truth != 0], minlength=size)
    votes = np.bincount(np.unique(src * size + code) % size, minlength=size)
    return np.stack((n, p, votes), 1)


def _contradiction(r, table, confirm=False):
    # Compare the census to itself, never add it to the overlapping old
    # training counts. Only non-singleton classes assert an equality.
    if not r.merged:
        return False
    n, p, support = table.T
    ids = np.asarray(r.ids)
    for group in np.flatnonzero(np.bincount(ids) > 1):
        rows = ids == group
        if confirm and (support[rows] < 2).any():
            return True
        seen = np.flatnonzero(rows & (n > 0))
        if len(seen):
            j = seen[0]
            if (p[seen]*n[j] != p[j]*n[seen]).any():
                return True
    return False


def _gain(change, src, audit=None):
    # Give a recording one vote irrespective of the number of valid sites.
    unique, idx = np.unique(src, return_inverse=True)
    if len(unique) < 4:
        return 0.
    per_source = np.bincount(idx, weights=change) / np.bincount(idx)
    mean = float(per_source.mean())
    # A margin on source-level gains. It is a stability filter, not family-
    # wise inference across a repeatedly searched set of hypotheses.
    margin = 1.96 * float(per_source.std(ddof=1)) / len(unique)**.5
    if abs(mean) <= margin:
        if audit is not None and mean > 0:
            audit['margin_rejected'] += 1
        return 0.
    return mean


def _panel(r, code, truth, src, confirming, audit=None):
    ids = np.asarray(r.ids)[code]
    usable = r.known[ids]
    selected = ids == r.selected
    if len(np.unique(src[selected])) < 2 or len(np.unique(src[usable & ~selected])) < 2:
        return 0.
    if confirming:
        table = _table(code, truth, src, len(r.rows))
        if _contradiction(r, table, True):
            return 0.
        if r.product >= 0 and table[r.product, 2] < 2:
            return 0.
    error = (truth - r.rate[ids])**2
    change = (truth - r.prior)**2 - error
    change[~usable] = 0.
    delta = _gain(change, src, audit)
    if confirming and delta > 0 and len(r.fields) > 1:
        # Each operand must help beyond its deletion on this panel. Compare
        # against the smaller table fitted on discovery, never on this panel.
        n, p, _ = np.asarray(r.rows).T
        for j in range(len(r.fields)):
            other = code ^ (1 << j)
            rate = (p[code]+p[other])/np.maximum(1, n[code]+n[other])
            change = (truth - rate)**2 - error
            change[~usable] = 0.
            if _gain(change, src, audit) <= 0:
                return 0.
    return delta


def _rotate(order, epoch, count):
    if len(order) <= count:
        return list(map(int, order))
    start = epoch * (count//2 + 1)
    return [int(order[(start+j) % len(order)]) for j in range(count)]


def _screen(z, verified, y, src, train, graph, epoch):
    """Bound proposal work, not stored memory. No marginal screen for XOR."""
    rng = np.random.default_rng(graph.seed)
    menu = _rotate(rng.permutation(graph.width), epoch, 16)
    live = [r.key for r in graph.live]
    menu += _rotate(live, epoch, 12)
    # Guarantee opportunities for last pass's inventions even if a long
    # inherited roster would postpone their turn in the cyclic screen.
    menu += [r.key for r in sorted(graph.live, key=lambda r: (-r.depth, -r.generation))[:4]]
    menu += [r.key for r in sorted(graph.live, key=lambda r: (-r.generation, -r.depth))[:4]]
    menu = sorted(set(menu))
    rng = np.random.default_rng([graph.seed, epoch])
    # A source-balanced screen. Full discovery and confirmation below see
    # all valid sites. At most four windows per recording influence rank.
    indices = np.flatnonzero(train)
    rng.shuffle(indices)
    indices = indices[np.argsort(src[indices], kind='stable')]
    _, first, size = np.unique(src[indices], return_index=True, return_counts=True)
    indices = indices[np.arange(len(indices)) - np.repeat(first, size) < 4]
    bits = BITS[y[indices]]
    values = {j: z[indices, j].astype(np.int64) for j in menu}
    valid = {j: verified[j][indices] if j in verified else np.ones(len(indices), bool)
             for j in menu}
    menu = [j for j in menu if len(np.unique(values[j][valid[j]])) > 1]
    old = {(tuple(sorted(r.fields)), r.bit) for r in graph.live}
    # Separate proposal queues for singles, raw pairs, raw + learned
    # and learned + learned. An easy raw association cannot crowd out
    # every attempt at extending a role.
    banks = [[], [], [], []]
    for fs in [(f,) for f in menu if f < graph.width] + list(combinations(menu, 2)):
        keep = valid[fs[0]] & valid[fs[-1]]
        code = values[fs[0]] if len(fs) == 1 else values[fs[0]] + 2*values[fs[1]]
        code, truth = code[keep], bits[keep]
        if not len(code):
            continue
        n = np.bincount(code, minlength=1 << len(fs))[:, None]
        p = np.stack([np.bincount(code, weights=b, minlength=len(n)) for b in truth.T], 1)
        quality = (p*p/np.maximum(1, n)).sum(0)
        if len(fs) == 2:
            smaller = []
            for axis in (0, 1):
                nn, pp = [v.reshape(2, 2, -1).sum(axis) for v in (n, p)]
                smaller.append((pp*pp / np.maximum(1, nn)).sum(0))
            quality -= np.maximum(*smaller)
        else:
            quality -= p.sum(0)**2 / len(code)
        bank = banks[0 if len(fs) == 1 else 1 + sum(f >= graph.width for f in fs)]
        for bit in np.flatnonzero(quality > .5):
            if (fs, int(bit)) not in old:
                bank.append((-float(quality[bit]), fs, int(bit)))
    proposals = {}
    for bank in banks:
        for _, fs, bit in sorted(bank)[:16]:
            proposals[fs, bit] = -1

    # A mixed parent or the raw population supplies a counterexample.
    # Shrink the separating product against ALL opposite discovery sites.
    parents = [r for r in graph.live if r.key in menu]
    for j in range(16):
        rows = train.copy()
        parent = parents[int(rng.integers(len(parents)))] if j >= 8 and parents else None
        bit = parent.bit if parent else j % 8
        if parent:
            rows &= verified[parent.key] & (z[:, parent.key] == int(rng.integers(2)))
        ii = np.flatnonzero(rows)
        if len(ii) < 8:
            continue
        operands = [f for f in menu if f not in verified or
                    ((not parent or f != parent.key) and verified[f][ii].all())]
        if len(operands) < 2:
            continue
        row = int(rng.integers(len(ii)))
        part = z[np.ix_(ii, operands)]
        terms = witness(part, BITS[y[ii], bit], row, rng.permutation(len(operands)))
        if not terms:
            continue
        fs = tuple(sorted([operands[k] for k in terms] + ([parent.key] if parent else [])))
        if len(fs) <= MAX_INPUTS and (fs, bit) not in old:
            proposals[fs, bit] = int(spell(z[ii[row]:ii[row]+1], fs)[0])
    return proposals


def _partition(selected, known):
    # A membership and its complement encode exactly the same distinction.
    label = selected ^ bool(selected[np.flatnonzero(known)[0]]) if known.any() else selected
    return np.packbits(known).tobytes(), np.packbits(label & known).tobytes()


def _fit(fields, bit, product, depth, epoch, z, verified, y, src, split, audit):
    valid = _mask(verified, fields, len(z))
    code = spell(z, fields)
    train = valid & (split == 0)
    truth = BITS[y, bit]
    rows = _table(code[train], truth[train], src[train], 1 << len(fields))
    if (rows[:, 2] >= 4).sum() < 2:
        return None
    if product >= 0:
        # The full product isolates this response and deleting any operand
        # exposes an observed opposite. The parent is an operand, too.
        n, p, support = rows.T
        if support[product] < 4 or p[product] not in (0, n[product]):
            return None
        opposite = p if not p[product] else n-p
        if any(not opposite[product ^ (1 << i)] for i in range(len(fields))):
            return None
    r = Role(-1, list(fields), bit, rows.tolist(), depth, product, GEN + epoch)
    ids = np.asarray(r.ids)
    known, selected = r.known[ids], ids == r.selected
    for i in range(len(fields)):
        flip = np.arange(len(ids)) ^ (1 << i)
        if not (known & known[flip] & (selected != selected[flip])).any():
            return None
    for f in (1, 2):
        test = valid & (split == f)
        if _panel(r, code[test], truth[test], src[test], True, audit) <= 0:
            return None
    gain = float(r.gain(z[train], y[train]).sum()) / _cost(r)
    if gain <= 0:
        return None
    return gain, r, _partition(selected[code], valid & known[code])


def regrow(graph, x, y, src, epoch, budget):
    """One bounded search layer. Inputs are the replacement training census."""
    if (type(epoch) is not int or not getattr(graph, 'epoch', -1) < epoch < GEN
            or x.dtype != np.uint8 or x.shape != (len(src), graph.width)
            or (x > 1).any() or y.dtype != np.uint8 or y.shape != (len(src),)):
        raise ValueError('invalid growth input')
    split = fold(src, epoch, graph.seed)
    src = src.astype(np.int64, copy=False)
    out = Growth(graph.width, graph.seed, budget)
    out.epoch, out.stats = epoch, graph.stats.copy()
    discovery, a, b = [len(np.unique(src[split == f])) for f in range(3)]
    stats = dict(admitted=0, revoked=0, compounds=0, products=0, quotients=0, refused=0,
                 support=discovery+a+b, sites=len(src), discovery=discovery, confirm_a=a,
                 confirm_b=b, proposed=0, margin_rejected=0)
    # Frozen old tables remain untouched, including their membership keys.
    # Do not carry 173's unconfirmed pending rows or its rolling replay ring.
    z, verified = traced_expand(x, graph.live)
    dead, occupied, seen, depth = set(), set(), set(), {}
    for r in graph.live:
        drop = not dead.isdisjoint(r.fields)
        if not drop:
            valid = verified[r.key]
            code = spell(z, r.fields)
            truth = BITS[y, r.bit]
            if r.merged:
                drop = _contradiction(r, _table(code[valid], truth[valid], src[valid], len(r.rows)))
            # With no swap claim, withdraw only on replicated harm.
            if not drop:
                for f in (1, 2):
                    test = valid & (split == f)
                    if _panel(r, code[test], truth[test], src[test], False) >= 0:
                        break
                else:
                    drop = True
        if drop:
            dead.add(r.key)
            continue
        out.live.append(Role(**asdict(r)))
        occupied.add(r.key)
        depth[r.key] = r.depth
        seen.add((r.bit, _partition(z[:, r.key], verified[r.key])))
    stats['revoked'] = len(dead)
    out.stats['invalidated'] += len(dead)
    size = charge(out)
    if size > budget:
        raise ValueError('cannot keep admitted roles under budget')

    ranked = []
    if min(discovery, a, b) >= 4:
        proposals = _screen(z, verified, y, src, split == 0, out, epoch)
        stats['proposed'] = len(proposals)
        for (fields, bit), product in proposals.items():
            d = 1 + max(depth.get(j, 0) for j in fields)
            fit = _fit(fields, bit, product, d, epoch, z, verified, y, src, split, stats)
            if fit is not None:
                ranked.append(fit)
    # Rank on discovery, never by tuning on the confirmation scores.
    merged = {r.key for r in out.live if r.merged}
    key = graph.width
    for _, r, partition in sorted(ranked, key=lambda item: -item[0]):
        if (r.bit, partition) in seen:
            continue
        if size + _cost(r) > budget:
            stats['refused'] += 1
            continue
        while key in occupied:
            key += 1
        r.key = key
        occupied.add(key)
        seen.add((r.bit, partition))
        size += _cost(r)
        out.live.append(r)
        stats['admitted'] += 1
        stats['compounds'] += int(r.depth > 1)
        stats['products'] += int(r.product >= 0)
        stats['quotients'] += int(r.merged)
        out.stats['child_swaps'] += int(not merged.isdisjoint(r.fields))
    stats.update(bytes=size, depth=max((r.depth for r in out.live), default=0), live=len(out.live),
                 rejected=stats['proposed'] - stats['admitted'] - stats['refused'])
    out.stats['published'] += stats['admitted']
    out.stats['max_depth'] = max(stats['depth'], out.stats['max_depth'])
    for name in ('proposed', 'products', 'quotients', 'compounds', 'refused'):
        out.stats[name] += stats[name]
    return out, stats
