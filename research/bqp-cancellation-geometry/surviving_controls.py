"""Exact reduction of fair controls by a backward affine bound on sign paths.

All wires start at zero. The reducer never evaluates an output probability.
Only the tests use a simulator. Python 3.10+ and bqp_experiment_v5.py.
"""
from bqp_experiment_v5 import normalize, cone


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask ^= b


def basis(rows):
    """An echelon basis with distinct high pivots."""
    pivots = {}
    for r in rows:
        while r:
            p = r.bit_length()-1
            if p not in pivots:
                pivots[p] = r
                break
            r ^= pivots[p]
    return [pivots[p] for p in sorted(pivots)]


def kernel(rows, n):
    eq = basis(rows)
    free = ((1 << n)-1) ^ sum(1 << (r.bit_length()-1) for r in eq)
    for i in bits(free):
        v = 1 << i
        for r in eq:
            if (r & v).bit_count() & 1:
                v |= 1 << (r.bit_length()-1)
        yield v


def periods(polys, features, m):
    """Common translations fixing every degree <= 2 polynomial in a span."""
    checks = []
    for p in polys:
        linear, polar, pairs = 0, {}, []
        for j in bits(p):
            f = features[j]
            if f.bit_count() == 1:
                linear ^= f
            else:
                a, b = f & -f, f ^ (f & -f)
                polar[a] = polar.get(a, 0) ^ b
                polar[b] = polar.get(b, 0) ^ a
                pairs.append(f)
        checks.append((linear, pairs, list(polar.values())))
    rad = list(kernel((r for _, _, rows in checks for r in rows), m))
    # Q is linear on the common polar radical, even with cross terms.
    linear_tests = []
    for linear, pairs, _ in checks:
        mask = 0
        for i, v in enumerate(rad):
            if ((linear & v).bit_count()+sum(v & f == f for f in pairs)) & 1:
                mask |= 1 << i
        linear_tests.append(mask)
    out = []
    for code in kernel(linear_tests, len(rad)):
        v = 0
        for i in bits(code):
            v ^= rad[i]
        out.append(v)
    return basis(out)


def fair_controls(gates, output):
    seen, eligible = set(), set()
    for op, *qs in gates:
        t = qs[-1]
        if op == 'H' and t not in seen and t != output:
            eligible.add(t)
        else:
            eligible.discard(t)
        seen.update(qs)
    return sorted(eligible)


def envelope(gates, output, fair):
    """Return a basis of possible phase polynomials, the feature table and stats.

    Row zero is an affine origin. Further rows span differences. Dependent
    differences are harmless. New directions are appended only on branching.
    """
    pos = {q:i for i,q in enumerate(fair)}
    wires = sorted(({output} | {q for g in gates for q in g[1:]}) - pos.keys())
    x = {q:1 << i for i,q in enumerate(wires)}
    n = len(wires)
    z = {q:b << n for q,b in x.items()}
    features = {}
    first = {}
    for i,g in enumerate(gates):
        for q in g[1:]:
            if q in x:
                first.setdefault(q,i)
    rows = [z[output] if output in first else 0]
    peak = splits = 0
    for i in reversed(range(len(gates))):
        op, *controls, t = gates[i]
        if t in pos:  # the initial fair H
            continue
        fixed = sum(1 << pos[q] for q in controls if q in pos)
        data = [q for q in controls if q not in pos]
        if op == 'H':
            both = x[t] | z[t]
            rows = [r ^ both if (r & both).bit_count()==1 else r for r in rows]
        elif not data:
            # A conditional X contributes a phase exactly when Z_t is present.
            if fixed:
                b = 1 << (2*n + features.setdefault(fixed,len(features)))
                rows = [r ^ b if r & z[t] else r for r in rows]
        elif len(data) == 1:
            c = data[0]
            def delta(r):
                return (x[t] if r & x[c] else 0) | (z[c] if r & z[t] else 0)
            if fixed:
                # Conditioned CX. Take the affine hull of both Fourier branches.
                changes = basis(delta(r) for r in rows)
                if changes:
                    b = 1 << (2*n + features.setdefault(fixed,len(features)))
                    rows.extend(changes+[b])
                    splits += 1
            else:
                rows = [r ^ delta(r) for r in rows]
        else:
            # CCX = H_t CCZ H_t. With one nonzero local X label, CCZ
            # adds its orthogonal plane. Two distinct ones span all 3 shifts.
            a,b = data
            read = (x[a], x[b], z[t])
            write = (z[a], z[b], x[t])
            local = basis(sum(1 << j for j,k in enumerate(read) if r & k)
                          for r in rows)
            if local:
                plane = kernel(local,3) if len(local)==1 else (1,2,4)
                rows.extend(sum(write[j] for j in bits(v)) for v in plane)
                splits += 1
        peak = max(peak,len(rows)-1)
        for q in gsites(gates[i],first,i):
            # Fresh |0> kills X components, then drops the Z bit.
            p = next((j for j in range(1,len(rows)) if rows[j] & x[q]), None)
            if p is not None:
                v = rows.pop(p)
                rows = [r ^ v if r & x[q] else r for r in rows]
            elif rows[0] & x[q]:
                return [], list(features), dict(empty=True, splits=splits, peak=peak)
            rows = [r & ~z[q] for r in rows]
    return (basis(r >> (2*n) for r in rows), list(features),
            dict(empty=False,splits=splits,peak=peak))


def gsites(gate, first, i):
    return (q for q in gate[1:] if first.get(q)==i)


def clean(gates, output):
    """Drop zero controls, propagate known basis bits, prune the backward cone."""
    known = {}
    kept = []
    for op,*controls,t in gates:
        if op == 'H':
            known[t] = None
            kept.append(('H',t))
            continue
        if any(known.get(q,0)==0 for q in controls):
            continue
        live = [q for q in controls if known.get(q,0) is None]
        v = known.get(t,0)
        known[t] = None if live or v is None else 1-v
        kept.append((('X','CX','CCX')[len(live)],*live,t))
    return cone(kept,output)


def reduce_controls(circuit, output=0):
    """One pass. Return the shortened circuit and a replayable certificate.

    Variable masks use increasing wire labels in cert['fair']. A feature mask
    encodes one monomial. The output keeps the original wire label.
    """
    gates = normalize(circuit,output,0)
    fair = fair_controls(gates,output)
    polys, features, stats = envelope(gates,output,fair)
    shifts = periods(polys,features,len(fair))
    removed = [fair[v.bit_length()-1] for v in shifts]
    skip = set(removed)
    reduced = clean([g for g in gates if g[-1] not in skip],output)
    return reduced, dict(fair=fair, periods=shifts, removed=removed,
                         polys=polys, features=features, **stats)


def sign_sum(poly, n):
    """Sum (-1)^Q over n bits, using 0 for the constant monomial."""
    poly = set(poly)
    scale = 1
    while True:
        pair = next((p for p in poly if p.bit_count()==2), None)
        if pair is None:
            if poly - {0}:
                return 0
            return (-scale if 0 in poly else scale) << n
        a = pair & -pair
        b = pair ^ a
        poly.remove(pair)
        left = [p ^ a for p in poly if p & a]
        right = [p ^ b for p in poly if p & b]
        poly = {p for p in poly if not p & pair}
        for u in left:
            for v in right:
                poly.symmetric_difference_update([u | v])
        n -= 2
        scale *= 2


def counts(polys, features, m, depth, value):
    """Counts by signature under an assignment of the first depth bits."""
    fixed = (1 << depth)-1
    qs = []
    for p in polys:
        q = set()
        for j in bits(p):
            f = features[j]
            if not f & fixed & ~value:
                q.symmetric_difference_update([f & ~fixed])
        qs.append(q)
    sums = []
    for mask in range(1 << len(qs)):
        q = set()
        for i in bits(mask):
            q ^= qs[i]
        sums.append(sign_sum(q, m-depth))
    k = 1
    while k < len(sums):
        for j in range(0,len(sums),2*k):
            for h in range(j,j+k):
                a,b = sums[h],sums[h+k]
                sums[h],sums[h+k] = a+b,a-b
        k *= 2
    return [s >> len(qs) for s in sums]


def weighted_cases(circuit, output=0, *, max_rank=6):
    """Exact mixture of residual circuits. Children need not satisfy the promise.

    Return None before enumerating if the phase space exceeds the rank cap.
    Otherwise return (denominator, [(multiplicity, bit assignment, gates), ...]).
    """
    gates = normalize(circuit,output,0)
    fair = fair_controls(gates,output)
    polys, features, _ = envelope(gates,output,fair)
    if len(polys)>max_rank:
        return None
    m = len(fair)
    freq = counts(polys, features, m, 0, 0)
    cases = []
    for sig, weight in enumerate(freq):
        if not weight:
            continue
        y = 0
        for i in range(m):
            if not counts(polys, features, m, i+1, y)[sig]:
                y |= 1 << i
        ones = {fair[i] for i in bits(y)}
        fixed = set(fair)
        sub = []
        for g in gates:
            if g[-1] not in fixed:
                sub.append(g)
            elif g[-1] in ones:
                sub.append(('X',g[-1]))
        cases.append((weight,y,clean(sub,output)))
    return 1 << m, cases


def decide_by_mass(circuit, output=0, *, max_rank=6):
    """Bound the original output by counting only deterministic child results.

    No promise is applied to a child. A decision assumes the parent promise.
    """
    from fractions import Fraction
    mixture = weighted_cases(circuit, output, max_rank=max_rank)
    if mixture is None:
        return dict(label='UNRESOLVED', reason='rank cap', lower=Fraction(0), upper=Fraction(1))
    total, cases = mixture
    zero = one = 0
    for weight, _, sub in cases:
        if any(g[0]=='H' for g in sub):
            continue
        high = set()
        for op, *controls, t in sub:
            if all(q in high for q in controls):
                high.symmetric_difference_update([t])
        if output in high:
            one += weight
        else:
            zero += weight
    no = 3*one <= total
    yes = 3*zero <= total
    label = (('UNRESOLVED' if yes else 'NO') if no else ('YES' if yes else 'GAP'))
    return dict(label=label, lower=Fraction(one,total), upper=Fraction(total-zero,total),
                cases=len(cases), unknown_mass=Fraction(total-one-zero,total))
