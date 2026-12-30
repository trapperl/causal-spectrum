"""Evidence from strictly earlier groups. Torch-free, serializable, finite scopes."""
import numpy as np

if __package__:
    from .roles import BITS, Discovery, traced_expand, spell
    from .noise import Noise
else:
    from roles import BITS, Discovery, traced_expand, spell
    from noise import Noise

DELAYS = (1, 4, 8, 16)
POW = 1 << np.arange(8)


def encode(bits):
    return (bits @ POW).astype(np.uint8)


class Probes:
    """Fixed observations of a training-only copy of the EMA. No moving code IDs."""
    def __init__(self, points, *, allow_no_text=False):
        # One [I,S,T] triplet per training recording. Never use the withheld
        # caption at inference to choose probes, history features or thresholds.
        self.indices, self.cuts = [], []
        for k in range(3):
            rows = points[:, k]
            if k == 2:
                rows = rows[(rows != 0).any(1)]
                if allow_no_text and not len(rows):
                    # No caption targets or input bits can vote on this corpus.
                    self.indices.append(list(range(8)))
                    self.cuts.append([0.] * 8)
                    continue
            if not len(rows):
                raise ValueError('no calibration samples')
            order = np.argsort(-rows.var(axis=0), kind='stable')[:8]
            self.indices.append(order.tolist())
            self.cuts.append(np.median(rows[:, order], axis=0).tolist())

    def bits(self, k, values):
        return (values[..., self.indices[k]] > self.cuts[k]).astype(np.uint8)

    def history(self, images, sounds, words, available):
        i, s = self.bits(0, images), self.bits(1, sounds)
        av = np.concatenate((i, s), -1).reshape(len(i), 64)
        cap = self.bits(2, words)*available[:, None]
        return np.column_stack((av, cap, available)).astype(np.uint8), av

    def outcomes(self, future):
        joint = np.column_stack((self.bits(0, future[:, 0])[:, :4],
                                 self.bits(1, future[:, 1])[:, :4]))
        return encode(joint), encode(self.bits(2, future[:, 2]))

    def state_dict(self):
        return dict(indices=self.indices, cuts=self.cuts)

    @classmethod
    def restore(cls, state):
        obj = cls.__new__(cls)
        obj.indices, obj.cuts = state['indices'], state['cuts']
        if (np.shape(obj.indices) != (3, 8) or np.shape(obj.cuts) != (3, 8)
                or not np.isfinite(obj.cuts).all()):
            raise ValueError('bad probe state')
        return obj


def normalized(a):
    mass = a.sum(-1, keepdims=True)
    return a / np.where(mass > 0, mass, 1)


def walk(m, forecasts):
    # D_r^-1 M (D_c^-1 M^T F). No fabricated support for a zero row.
    return normalized(m) @ (normalized(m.transpose(0, 2, 1)) @ forecasts)


def empty(n):
    return {'law': np.zeros((n, 256), np.float32),
            'same': np.zeros((n, n, 8), np.float32),
            'different': np.zeros((n, n, 8), np.float32),
            'compose': np.zeros((n, 8), np.float32),
            'mask': np.zeros((n, 8), np.float32),
            'depth': np.zeros(n, np.int64), 'priority': np.zeros(n, np.float32)}


class Scope:
    def __init__(self, index):
        self.index = index
        seed = 17300+index
        self.width = 64 if index%2 else 73
        self.graph = Discovery(self.width, seed)
        # Four input bits and four distinct observable context bits per
        # roster. The learned blocks use the entire menu including roles.
        rng = np.random.default_rng(seed)
        self.lanes = [rng.choice(self.width, 8, replace=False).tolist() for _ in range(6)]
        self.counts = np.zeros((6, 16, 256), np.int64)
        self.context = np.zeros((6, 16, 16), np.int64)
        self.support = np.zeros((6, 16), np.int64)
        self._cache = None

    def hist(self, x, y):
        # Each occurrence has exactly one jointly observed continuation.
        hist = np.zeros_like(self.counts)
        for j, lane in enumerate(self.lanes):
            a, b = spell(x, lane[:4]), spell(x, lane[4:])
            np.add.at(hist[j], (a, y), 1)
            np.add.at(self.context[j], (a, b), 1)
        self.counts += hist
        self.support += hist.sum(2) > 0
        self._cache = None
        return hist

    def laws(self, noise):
        if self._cache is None:
            totals = self.counts.copy()
            context = self.context.copy()
            aliases = []
            for j in range(6):
                groups = noise.groups(self.index*6+j)
                aliases.append(groups)
                if groups is None:
                    continue
                # Apply the same quotient to both incidences. Count each
                # class once in W, regardless of how many spellings it has.
                assign = (np.arange(16)[:, None] == groups).astype(np.int64)
                totals[j] = assign @ self.counts[j]
                context[j] = assign @ self.context[j]
            direct = normalized(totals)
            # A walk is soft transfer. It cannot certify a substitution.
            pooled = .5*(direct+walk(context, direct))
            for j, groups in enumerate(aliases):
                if groups is not None:
                    pooled[j] = pooled[j, np.asarray(groups)]
            self._cache = (pooled, aliases)
        return self._cache

    def read(self, x, noise, children=True, training=True):
        n = len(x)
        out = empty(n)
        table, aliases = self.laws(noise)
        committee = []
        for j, lane in enumerate(self.lanes):
            key = spell(x, lane[:4])
            committee.append(table[j, key])
            if training and aliases[j] is not None:
                alias = np.asarray(aliases[j])[key]
                joint = (alias[:, None] == alias) & (key[:, None] != key)
                out['same'][joint] = 1
        # Unseen rows abstain. Offsets must see a unit law when supported.
        committee = np.stack(committee)
        prob = normalized(np.mean(committee, 0))
        # Give extra training weight to ambiguous ordered histories without
        # looking at their answer or changing the number of examples.
        active = committee.sum(2) > 0
        spread = ((committee-prob)**2).sum(2)
        out['priority'][:] = (spread*active).sum(0) / np.maximum(1, active.sum(0))
        roles = [r for r in self.graph.live if children or r.depth == 1]
        z, verified = traced_expand(x, roles)
        weight = np.zeros_like(out['compose'])
        confidence = np.zeros((n, n, 8), dtype=np.float32)
        for r in roles:
            bit = r.bit
            ids = r.apply(z)
            known = verified[r.key]
            p = r.rate[ids]
            out['depth'][known] = np.maximum(r.depth, out['depth'][known])
            weight[known, bit] += 1
            out['compose'][known, bit] += p[known]
            if not training:
                continue
            match = known[:, None] & known
            if r.merged:
                code = spell(x=z, fields=r.fields)
                eq = match & (ids[:, None] == ids) & (code[:, None] != code)
                out['same'][:, :, bit][eq] = 1
            # Opposite later-validated outcomes within a matched question.
            gap = p[:, None]-p
            use = match & (np.abs(gap) >= .25) & (np.abs(gap) > confidence[:, :, bit])
            out['different'][:, :, bit][use] = gap[use]
            confidence[:, :, bit][use] = np.abs(gap[use])
        out['same'][confidence > 0] = 0
        out['mask'][:] = weight > 0
        out['compose'] /= np.maximum(1, weight)
        if roles:
            # Update a joint distribution rather than independently sampling
            # eight marginals. A role cannot invent an unobserved joint event.
            offsets = (out['compose'] - prob @ BITS)*out['mask']
            prob *= np.exp(np.clip(offsets @ (2*BITS.T-1), -3, 3))
        out['law'][:] = normalized(prob)
        return out

    def novel(self, y):
        """New combinations of previously known outcome components only."""
        counts = self.counts[0].sum(0)
        pair = counts.reshape(16, 16)
        return ((counts[y] == 0) & (pair.sum(1)[y >> 4] > 0)
                & (pair.sum(0)[y & 15] > 0))

    def state_dict(self):
        return dict(counts=self.counts.tobytes(), context=self.context.tobytes(),
                    support=self.support.tobytes(), graph=self.graph.state_dict())

    def load_state_dict(self, s):
        for key in ('counts', 'support', 'context'):
            a = getattr(self, key)
            a[:] = np.frombuffer(s[key], np.int64).reshape(a.shape)
            if (a < 0).any() or a.max() > 1 << 40:
                raise ValueError('bad count')
        if not (self.context.sum(2) == self.counts.sum(2)).all():
            raise ValueError('mismatched observation counts')
        self.graph.load_state_dict(s['graph'])
        self._cache = None


class Memory:
    def __init__(self, library):
        self.noise = Noise(library)
        self.scopes = [Scope(i) for i in range(8)]
        self.end = 128

    def pair(self, h):
        j = 2*DELAYS.index(h)
        return self.scopes[j:j+2]

    def read(self, h, inputs, mode='full', training=True):
        n = len(inputs[0])
        if mode == 'no_memory':
            return [empty(n), empty(n)]
        return [scope.read(x, self.noise, mode != 'no_children', training)
                for scope, x in zip(self.pair(h), inputs)]

    def observe(self, group, end):
        """One atomic step after all 32 predictions on the group.

        group maps each horizon to (visible_pair, outcome_pair, source, text_present).
        """
        if end != self.end + 8 or set(group) != set(DELAYS):
            raise ValueError('wrong graph boundary')
        prepared = []
        for h in DELAYS:
            xx, yy, src, present = group[h]
            if (src.dtype != np.int64 or src.ndim != 1 or not 0 < len(src) <= 192
                    or src.min() < self.end or src.max() >= end):
                raise ValueError('invalid source order')
            if (len(xx) != 2 or len(yy) != 2 or present.dtype != np.bool_
                    or present.shape != src.shape):
                raise ValueError('invalid paired evidence')
            for k, scope in enumerate(self.pair(h)):
                x, y = xx[k], yy[k]
                if (x.dtype != np.uint8 or y.dtype != np.uint8
                        or x.shape != (len(src), scope.width) or y.shape != src.shape
                        or (x > 1).any()):
                    raise ValueError('expected discrete evidence')
                if k:
                    prepared.append((scope, x[present], y[present], src[present]))
                else:
                    prepared.append((scope, x, y, src))
        # Validate every horizon before advancing any graph or source view.
        for scope, x, y, s in prepared:
            scope.graph.update(x, y, s, end)
        for i in range(self.end, end):
            for scope, x, y, s in prepared:
                select = s == i
                hist = scope.hist(x[select], y[select])
                for j in range(6):
                    self.noise.observe(scope.index*6+j, i, hist[j])
        self.end = end

    def stats(self):
        stats = [a.graph.stats for a in self.scopes]
        return dict(noise=self.noise.stats(), recordings_through=self.end,
                    live=sum(len(a.graph.live) for a in self.scopes),
                    **{k: (max if k == 'max_depth' else sum)(s[k] for s in stats)
                       for k in stats[0]})

    def state_dict(self):
        return dict(noise=self.noise.state_dict(), end=self.end,
                    tables=[s.state_dict() for s in self.scopes])

    def load_state_dict(self, state):
        if len(state['tables']) != 8 or state['end'] < 128 or state['end'] % 8:
            raise ValueError('invalid graph state')
        self.end = state['end']
        self.noise.load_state_dict(state['noise'])
        for a, s in zip(self.scopes, state['tables']):
            a.load_state_dict(s)
