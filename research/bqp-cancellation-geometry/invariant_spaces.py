"""Gate equations and commuting subspaces. Only the optional LP proposer uses SciPy."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

from bqp_experiment_v5 import (cone, normalize, parity, local_rotation,
                               global_bits, local_bits)


def _add(row, key, value):
    v = row.get(key, 0)+value
    if v:
        row[key] = v
    else:
        row.pop(key, None)


def _result(low, high):
    assert -1 <= low <= high <= 1
    a, b = F(1-low)/2, F(1-high)/2
    third = F(1, 3)
    label = ('NO' if a <= third else 'YES' if b >= 2*third else
             'GAP' if third < b and a < 2*third else 'UNRESOLVED')
    out = dict(interval=(b, a), label=label)
    if label == 'UNRESOLVED':
        if a < 2*third:
            out['promise_label'] = 'NO'
        elif b > third:
            out['promise_label'] = 'YES'
    if a == b:
        out['probability'] = a
    return out


class Plan:
    """Build a DAG of moment queries. A zero column denotes the constant 1."""
    def __init__(self, circuit, output=0, width=3, bridges=True, splits=True, full=False,
                 limit=100000):
        if type(width) is not int or width < 1:
            raise ValueError('width must be positive')
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError('expected a nonnegative expansion limit or None')
        gs = cone(normalize(circuit, output, 0), output)
        wires = sorted({output} | {q for g in gs for q in g[1:]})
        pos = {q: j for j, q in enumerate(wires)}
        gs = [(g[0], tuple(pos[q] for q in g[1:])) for g in gs]
        masks = [sum(1 << q for q in qs) for _, qs in gs]
        used = [0]
        for mask in masks:
            used.append(used[-1] | mask)
        self.stats = Counter(gates=len(gs), wires=len(wires))
        self.keys, lookup = [None], {}

        @lru_cache(None)
        def query(t, x, z):
            # Skip disjoint gates and controls commuting with the word.
            while t:
                name, qs = gs[t-1]
                if (x | z) & masks[t-1]:
                    if name == 'H' or x & (masks[t-1] ^ (1 << qs[-1])) or z >> qs[-1] & 1:
                        break
                t -= 1
            # At this earlier cut untouched wires are still independent zeros.
            key = (0, 1, 0) if x & ~used[t] else (t, x, z & used[t])
            if key not in lookup:
                lookup[key] = len(self.keys)
                self.keys.append(key)
            return lookup[key]

        self.target = query(len(gs), 0, 1 << pos[output])
        self.rules, self.parts = {}, {}
        for j, key in enumerate(self.keys, 0):  # children are appended to the queue
            if not j:
                continue
            if limit is not None and j > limit:
                self.stats['unexpanded'] = len(self.keys)-j
                break
            t, x, z = key
            support = x | z
            assert not parity(x & z)
            if t == 0:
                self.rules[j] = {} if x else {0: F(1)}
                continue
            name, qs = gs[t-1]
            shift, words = local_rotation(name, local_bits(x, qs), local_bits(z, qs), len(qs))
            expansion = {}
            for a, b, c in words:
                xx = x & ~masks[t-1] | global_bits(a, qs)
                zz = z & ~masks[t-1] | global_bits(b, qs)
                if not xx & ~used[t-1]:
                    _add(expansion, (xx, zz & used[t-1]), F(c, 1 << shift))
            small = support.bit_count() <= width
            fits = small and all((a | b).bit_count() <= width for a, b in expansion)
            if fits or (bridges and len(expansion) <= 1):
                if not fits:
                    self.stats['bridges'] += 1
                rule = {}
                for (a, b), c in expansion.items():
                    _add(rule, query(t-1, a, b), c)
                self.rules[j] = rule
            else:
                self.stats['blocked'] += 1
            if not small or not splits or (fits and not full):
                continue
            # One copy per unordered partition, retaining real symmetric factors.
            s = (support-1) & support
            while s > (support ^ s):
                if not parity(x & z & s):
                    a = query(t, x & s, z & s)
                    b = query(t, x & ~s, z & ~s)
                    self.parts.setdefault(j, []).append((a, b))
                s = (s-1) & support
        self.stats['questions'] = len(lookup)
        self.stats['partitions'] = sum(map(len, self.parts.values()))
        self.order = sorted(range(1, len(self.keys)),
                            key=lambda j: (self.keys[j][0],
                                           (self.keys[j][1] | self.keys[j][2]).bit_count()))

    def forward(self):
        """Exact rational interval pass over the dependency DAG."""
        box = {0: (F(1), F(1))}
        tightened = fixed = 0
        for j in self.order:
            lo, hi = F(-1), F(1)
            if j in self.rules:
                left = right = F(0)
                for k, c in self.rules[j].items():
                    a, b = box[k]
                    left += c*(a if c >= 0 else b)
                    right += c*(b if c >= 0 else a)
                lo, hi = max(lo, left), min(hi, right)
            old = lo, hi
            for a, b in self.parts.get(j, ()):
                l, u = box[a]
                r, v = box[b]
                lo = max(lo, l+r-1, -u-v-1)
                hi = min(hi, 1-l+v, 1+u-r)
            assert lo <= hi
            tightened += (lo, hi) != old
            fixed += lo == hi and abs(lo) == 1
            box[j] = lo, hi
        ans = _result(*box[self.target])
        ans.update(tightened=tightened, fixed=fixed, stats=dict(self.stats))
        return ans

    def rows(self):
        """Yield sparse inequalities sum(row[i]*m[i]) <= 0, with m[0]=1."""
        for j, equation in self.rules.items():
            row = {j: 1}
            for i, c in equation.items():
                _add(row, i, -c)
            yield row
            yield {i: -c for i, c in row.items()}
        for j, pairs in self.parts.items():
            for a, b in pairs:
                for u in (-1, 1):
                    for v in (-1, 1):
                        row = {0: -1, j: -u*v}
                        _add(row, a, -u)
                        _add(row, b, -v)
                        yield row

    def upper(self, direction, weights):
        """Exact certificate. Missing or poorly rounded dual terms only weaken it."""
        if direction not in (1, -1):
            raise ValueError('expected sign')
        left = {self.target: F(direction)}
        seen = 0
        for i, row in enumerate(self.rows()):
            if i in weights:
                w = F(weights[i])
                if w < 0:
                    raise ValueError('negative multiplier')
                seen += 1
                for j, c in row.items():
                    _add(left, j, -w*c)
        if seen != len(weights):
            raise ValueError('unknown row')
        return left.pop(0, F(0)) + sum(map(abs, left.values()), F(0))

    def verify(self, certificate):
        return _result(-self.upper(-1, certificate[-1]), self.upper(1, certificate[1]))

    def joint(self, iterations=10000, *, witnesses=False):
        """Floating point proposes dual weights. Only rational proofs set the bounds."""
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        rr, cc, data, rhs = [], [], [], []
        for i, row in enumerate(self.rows()):
            rhs.append(-float(row.get(0, 0)))
            for j, c in row.items():
                if j:
                    rr.append(i)
                    cc.append(j-1)
                    data.append(float(c))
        n = len(self.keys)-1
        mat = coo_matrix((data, (rr, cc)), shape=(len(rhs), n)).tocsr()
        cert, proposals = {}, {}
        for direction in (-1, 1):
            obj = np.zeros(n)
            obj[self.target-1] = -direction
            ans = linprog(obj, A_ub=mat, b_ub=rhs, bounds=(-1, 1), method='highs',
                          options={'maxiter': iterations})
            cert[direction] = ({i: F(float(-c)).limit_denominator(1 << 24)
                                for i, c in enumerate(ans.ineqlin.marginals) if c < 0}
                               if ans.success else {})
            if witnesses and ans.success:
                proposals[direction] = (F(1),) + tuple(
                    F(float(x)).limit_denominator(1 << 24) for x in ans.x)
        out = self.verify(cert)
        out.update(certificate=cert, stats=dict(self.stats))
        if witnesses:
            out['unverified_points'] = proposals
        return out
