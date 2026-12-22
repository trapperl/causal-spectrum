"""Averaged parallel reflection updates for a chain of orthogonal projections.

solve() uses integer weighted diagrams. Bounds are unconditional. Decisions
use the promise. A cap preserves the last completed interval.
"""
from fractions import Fraction as F
from math import isqrt
from bqp_experiment_v5 import BudgetExceeded, normalize
from influence_space import Reader, compile_actions, root, verdict


def parameters(m):
    """Return h and a sufficient round count with strict sign error < 1/3."""
    if m < 1:
        raise ValueError("nonempty chain required")
    h = isqrt(m - 1) + 1
    # Uniform linear (dual) bound (m+h^2)/(h*k).
    return h, 3 * (m + h*h) // h + 1


def radius(m, h, k, norm2):
    """Upper radius from the energy, the dual estimate and the actual iterate."""
    a = m + h*h
    return min(root(F(a, 2*h*k)), F(a, h*k), root(a*norm2)/(2*h*k))


def solve(circuit, output=0, *, rounds=None, early=True,
          node_cap=100000, work_cap=2000000):
    """Apply a round to the whole chain, with common integer denominators.

    'rounds' overrides the theorem's sufficient count. Set early=False to
    continue after a decision. Unsupported circuits return UNRESOLVED.
    """
    if any(type(t) != int or t < 1 for t in (node_cap, work_cap)
           + (() if rounds is None else (rounds,))):
        raise ValueError("positive integer caps required")
    mode, flip, nd, ns, ops, ids = compile_actions(normalize(circuit, output, 0), output)
    result = dict(mode=mode, lower=F(0), upper=F(1), label='UNRESOLVED',
                  history=[], probes=0, rounds=0)
    if mode != 'masked':
        return dict(result, reason='requires projection chain')
    m = len(ids)
    result.update(actions=m, sides=ns)
    if not m:
        return dict(result, lower=F(flip), upper=F(flip), label=verdict(flip, flip),
                    reason='constant')
    h, limit = parameters(m)
    result.update(h=h, sufficient=limit, reason='round limit')
    # Replace each conditional PASS by Z on the same arm. On the other
    # arm identity is already its own reflection 2I-I.
    refs = [(frame, ('Z', test[1]), side, bit) for frame, test, side, bit in ops]
    reader = None
    try:
        reader = Reader(nd, ns, refs, node_cap, work_cap)
        d = reader.d
        v, _ = reader.initial
        y = [d.zero] * m
        denom = 1
        total = F(0)
        powers = [1]
        for _ in ids:
            powers.append(powers[-1]*(1+h))
        for k in range(1, (rounds or limit)+1):
            z = d.scale(v, denom)
            images = []
            for i, op in enumerate(ids):
                # z_{i+1}=(y_{i+1}+h*z_i)/(1+h), denominator D*(1+h)^(i+1).
                z = d.add(d.scale(y[i], powers[i]), d.scale(z, h))
                arg = d.add(d.scale(z, 2), d.scale(y[i], -powers[i+1]))
                images.append(reader.act(op, (arg, 0)))
            denom *= powers[m]
            total += reader.gram(reader.initial, (z, 0)) / denom
            shift = max(q for _, q in images)
            y = [d.scale(e, powers[m-1-i] << (shift-q))
                 for i, (e, q) in enumerate(images)]
            denom <<= shift
            norm2 = sum((reader.gram((e, 0), (e, 0)) for e in y), F(0)) / denom**2
            center = (-1 if flip else 1) * total / k
            error = radius(m, h, k, norm2)
            lo = max(result['lower'], (1-center-error)/2)
            hi = min(result['upper'], (1-center+error)/2)
            if lo > hi:
                raise ArithmeticError("contradictory certificates")
            result['history'].append(dict(center=center, error=error, norm2=norm2))
            result.update(rounds=k, lower=lo, upper=hi, label=verdict(lo, hi))
            if early and result['label'] != 'UNRESOLVED':
                result['reason'] = 'promise'
                break
    except RecursionError:
        result['reason'] = 'recursion cap'
    except BudgetExceeded as exc:
        result['reason'] = str(exc)
    if reader:
        result.update(nodes=len(reader.d.nodes), work=reader.d.work,
                      probes=reader.probes, gate_visits=reader.gates)
    return result


def fit_path(G, H, *, penalties=None):
    """Minimize total squared projection defect in a supplied common span.

    Rational Gram G = B^T B, H[i] = B^T P_i B in chronological order.
    The first column of B must be the unit input. Returns the raw overlap
    before any output flip. The caller must supply valid Gram data.
    Optional nonnegative penalties charge the last coordinate squared per step.
    """
    from influence_space import dot, inverse, mv
    m, n = len(H), len(G)
    if not n or G[0][0] != 1:
        raise ValueError("first column must have norm one")
    G = [list(map(F, row)) for row in G]
    if penalties is None:
        penalties = [0]*m
    if len(penalties)!=m or any(t<0 for t in penalties):
        raise ValueError("need one nonnegative penalty per step")
    c0 = [F(1)] + [F(0)]*(n-1)
    # Schur complements of the positive definite block tridiagonal system.
    # c_i = offset_i + transfer_i c_{i+1} after eliminating earlier blocks.
    blocks = []
    for i, A in enumerate(H):
        C = [[m*t for t in row] for row in H[i+1]] if i+1 < m else [[0]*n for _ in G]
        D = [[G[j][k]+(m-1)*A[j][k]+C[j][k] for k in range(n)] for j in range(n)]
        D[-1][-1] += penalties[i]
        if i:
            prev, T = blocks[-1]
            cols = list(zip(*T))
            D = [[D[j][k]-m*dot(A[j], cols[k]) for k in range(n)] for j in range(n)]
        else:
            prev = c0
        inv = inverse(D)
        offset = mv(inv, [m*t for t in mv(A, prev)])
        transfer = [[dot(row, col) for col in zip(*C)] for row in inv]
        blocks.append((offset, transfer))
    cur = [F(0)]*n
    rev = []
    for offset,T in reversed(blocks):
        cur = [a+b for a,b in zip(offset, mv(T, cur))]
        rev.append(cur)
    path = [c0]+rev[::-1]
    miss = drift = F(0)
    for A, left, right in zip(H, path, path[1:]):
        diff = [a-b for a,b in zip(right,left)]
        miss += dot(right,mv(G,right)) - dot(right,mv(A,right))
        drift += dot(diff,mv(A,diff))
    miss += sum(t*z[-1]**2 for t,z in zip(penalties,path[1:]))
    objective = miss + m*drift
    # The last diagonal block of the inverse is the final inverse Schur
    # complement. This measures the squared norm of terminal evaluation.
    response = dot(G[0],mv(inv,G[0])) if m else F(0)
    return dict(response=response, center=dot(G[0],path[-1]), error=min(root(2*objective),
                root(miss)+root(m*drift)), objective=objective, path=path)
