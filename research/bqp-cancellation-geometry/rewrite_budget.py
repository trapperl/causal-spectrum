"""Charge bounded-degree substitutions, parity splits and terminal work together."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt

from bqp_experiment_v5 import bitlist, substitute
from cancellation_budget import cancellation_plan, reduce_phase, solve as previous
from function_compiler import Unsupported
from parity_sets import sliced_sum, basis, _span
from predictive_compiler import Forecast, forecast


def _rank(polys, degree):
    pivots = {}
    for p in polys:
        row = {m for m in p if m.bit_count() >= degree}
        while row:
            lead = max(row)
            if lead not in pivots:
                pivots[lead] = row
                break
            row ^= pivots[lead]
    return len(pivots)


def _echelon(equations):
    # Highest variable first. A single-bit pivot can use only earlier bits.
    pivots = {}
    for row in equations:
        while row:
            m = max(row)
            if m not in pivots:
                pivots[m] = row
                break
            row ^= pivots[m]
    return pivots


@dataclass(frozen=True)
class Task:
    live: int
    phase: frozenset
    checks: tuple
    d: int
    excess: int
    impossible: bool

    @property
    def work(self):
        return (1 + 3*max(self.d, 0) + self.excess)**2


def task(live, phase, checks, d):
    """Value 2**d times the uniform signed mean with every check zero."""
    if live < 0 or type(d) is not int:
        raise ValueError('expected a live mask and integer exponent')
    phase = frozenset(phase)
    checks = tuple(map(frozenset, checks))
    if any(m < 0 or m & ~live or m.bit_count() > 4 for p in (phase, *checks) for m in p):
        raise ValueError('expected polynomials through degree four on the live bits')
    rows = _echelon(checks)
    # Normalize the phase modulo the equations, retaining its sign on solutions.
    for m in sorted(rows, reverse=True):
        if m in phase:
            phase ^= rows[m]
    equations = tuple(rows.values())
    excess = sum(_rank((phase, *equations), j) for j in (3, 4))
    return Task(live, phase, equations, d, excess, 0 in rows)


def declare(plan):
    return task(plan.live, plan.phase, ({0},) if plan.impossible else plan.checks,
                plan.live.bit_count()-plan.hadamards)


def inline(node, stats):
    """One batch of topologically ordered definitions. Reject a degree overflow."""
    rows = _echelon(node.checks)
    phase, live, d = node.phase, node.live, node.d
    pivots = sorted((m for m in rows if m.bit_count() == 1), reverse=True)
    if not pivots:
        return None
    stats['batch trials'] += 1
    for bit in pivots:
        rhs = rows.pop(bit) - {bit}
        assert all(m < bit for m in rhs)
        stats['substitutions'] += 1
        # Earlier pivot definitions cannot mention this bit.
        phase = substitute(phase, bit, rhs)
        if any(m.bit_count() > 4 for m in phase):
            stats['degree stops'] += 1
            return None
        for key, row in rows.items():
            if any(m & bit for m in row):
                new = substitute(row, bit, rhs)
                if any(m.bit_count() > 4 for m in new):
                    stats['degree stops'] += 1
                    return None
                rows[key] = new
        live ^= bit
        d -= 1
    return task(live, phase, rows.values(), d)


def _candidates(node):
    """At most 15 proposals per high-degree row plus the individual bits."""
    seen = set()
    for p in (node.phase, *node.checks):
        degree = max(map(int.bit_count, p), default=0)
        if degree < 3:
            continue
        top = [m for m in p if m.bit_count() == degree]
        witness = min(top)
        extensions = {b: b for b in bitlist(witness)}
        for m in top:
            missing = witness & ~m
            if missing.bit_count() == 1:
                extensions[missing] ^= m & ~witness
        sub = witness
        while sub:
            v = 0
            for b in bitlist(sub):
                v ^= extensions[b]
            seen.add(v)
            sub = (sub-1) & witness
    return sorted(seen | set(bitlist(node.live)), key=lambda b: (b.bit_count(), b))


def split(node, parity):
    if not parity or parity & ~node.live:
        raise ValueError('expected a nonzero live parity')
    bit = parity & -parity
    rest = set(bitlist(parity ^ bit))
    for value in (0, 1):
        rhs = rest | ({0} if value else set())
        yield task(node.live ^ bit, substitute(node.phase, bit, rhs),
                   (substitute(c, bit, rhs) for c in node.checks), node.d)


def _popular(node, depth, stats):
    """Recover frequently shared linear factors of simple top-degree terms."""
    votes = Counter()
    for p in (node.phase, *node.checks):
        degree = max(map(int.bit_count, p), default=0)
        if degree < 3:
            continue
        rows = {}
        for m in p:
            if m.bit_count() == degree:
                for b in bitlist(m):
                    rows[m ^ b] = rows.get(m ^ b, 0) ^ b
        span = basis(rows.values())
        if len(span) == degree:
            # All nonzero factors of this top form, at most 15.
            votes.update(v for v in _span(span) if v)
            stats['factor rows'] += 1
    forms = ()
    for count in sorted(set(votes.values()), reverse=True):
        if count < 2:
            break
        forms = basis((*forms, *(v for v in votes if votes[v] == count)))
        if len(forms) > depth:
            break
        if len(forms) < 2:
            continue
        stats['factor trials'] += 1
        layer = _slices(node, forms, stats)
        if all(not q.excess for q in layer):
            return layer
    return ()


def _slices(node, forms, stats):
    layer = (node,)
    for form in forms:
        layer = tuple(q for item in layer for q in split(item, form))
        stats['slice builds'] += len(layer)
    return layer


def _batch(node, stats, *, factors=True):
    """Find a coordinate cover for an entire degree drop, with a priced search."""
    leaf_price = (1 + 3*max(node.d, 0))**2
    depth = ((node.work-1)//leaf_price).bit_length()-1
    if depth < 2:
        return ()
    if factors:
        hidden = _popular(node, depth, stats)
        if hidden:
            return hidden
    terms = tuple(sorted({m for p in (node.phase, *node.checks)
                          for m in p if m.bit_count() > 2}))

    def visit(chosen, left):
        stats['cover visits'] += 1
        witness = next((m & ~chosen for m in terms if (m & ~chosen).bit_count() > 2), 0)
        if not witness:
            return chosen
        if not left:
            return None
        for b in list(bitlist(witness))[:3]:
            hit = visit(chosen | b, left-1)
            if hit is not None:
                return hit
        return None

    # Iterative deepening bounds both trial costs and the number of children.
    for k in range(2, depth+1):
        mask = visit(0, k)
        if mask is None:
            continue
        layer = _slices(node, bitlist(mask), stats)
        assert all(not q.excess for q in layer)
        assert sum(q.work for q in layer) < node.work
        return layer
    return ()


def _range(node):
    if node.impossible:
        return F(0), F(0)
    scale = F(2)**node.d
    if node.phase - {0}:
        return -scale, scale
    if not node.checks:
        value = -scale if node.phase else scale
        return value, value
    return (-scale, F(0)) if node.phase else (F(0), scale)


def _terminal(node, stats, limit, cap):
    """Return a sign interval or None. No child is assumed to be promised."""
    lo, hi = _range(node)
    if lo == hi:
        stats['constants'] += 1
        return lo, hi
    if node.excess:
        return None
    stats['terminal plans'] += 1
    h = node.live.bit_count()-node.d
    f = Forecast(None, h, 0, node.live, node.phase, node.checks, False)
    live, p, d = reduce_phase(f)
    if d is None:
        return F(0), F(0)
    if d > limit and any(m.bit_count() == 3 for m in p):
        stats["scale stops"] += 1
        return None
    try:
        plan = cancellation_plan(p, F(4)**(-d)/16, tests=cap)
    except Unsupported:
        stats['rank tests'] += cap
        stats['rank stops'] += 1
        return None
    stats['rank tests'] += plan.tests
    if plan.forms is None:
        stats['bounded leaves'] += 1
        return max(lo, -F(1, 4)), min(hi, F(1, 4))
    if cap is not None and (1 << len(plan.forms)) > cap:
        stats['sum stops'] += 1
        return None
    stats['quadratic sums'] += 1 << len(plan.forms)
    sign = F(2)**d * F(sliced_sum(live, p, plan.forms), 1 << live.bit_count())
    assert lo <= sign <= hi
    return sign, sign


def compile_task(root, *, cutoff=None, cap=4096, grouped=True, product_terminal=False):
    """Expand a work-decreasing tree. cap=None uses the analytical leaf bound."""
    if cutoff is None:
        cutoff = isqrt(max(1, root.live.bit_count()).bit_length())
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError('expected a nonnegative cutoff')
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError('expected a nonnegative terminal cap')
    stats = Counter()
    trace = []
    todo = [(root, F(1))]
    reserve = root.work
    low = high = error = F(0)
    while todo:
        node, weight = todo.pop()
        stats['nodes'] += 1
        reserve -= node.work
        children, action, cut = (), 'terminal', None
        result = _terminal(node, stats, cutoff, cap)
        if result is None and product_terminal:
            from product_compiler import terminal
            result = terminal(node, stats)
        if result is None:
            nxt = inline(node, stats)
            if nxt is not None and nxt.work < node.work:
                action = 'inline'
                children = ((nxt, weight),)
            elif nxt is not None:
                stats['overpriced batches'] += 1
        if result is None and not children and node.excess:
            for cut in _candidates(node):
                stats['cut trials'] += 1
                pair = tuple(split(node, cut))
                if sum(c.work for c in pair) < node.work:
                    action = 'split'
                    children = tuple((c, weight/2) for c in pair)
                    break
                stats['rejected cuts'] += 1
            if not children and grouped:
                batch = _batch(node, stats)
                if batch:
                    action = 'grouped'
                    children = tuple((q, weight/len(batch)) for q in batch)
        if not children:
            if result is None:
                action, result = 'open', _range(node)
                stats['open'] += 1
            low += weight*result[0]
            high += weight*result[1]
            error += weight*(result[1]-result[0])/2
        else:
            stats[action] += 1
            assert sum(w for _, w in children) == weight
            assert sum(c.work for c, _ in children) < node.work
            pooled = {}
            for child, mass in children:
                pooled[child] = pooled.get(child, 0) + mass
            stats['reuses'] += len(children)-len(pooled)
            children = tuple(pooled.items())
            todo.extend(reversed(children))
        after = sum(c.work for c, _ in children)
        assert node.work >= 1+after
        stats['retired'] += node.work-1-after
        reserve += after
        assert reserve + stats['nodes'] + stats['retired'] == root.work
        trace.append((action, node.d, node.excess, node.work, after,
                      cut if action == 'split' else None))
    assert reserve == 0 and error == (high-low)/2
    return dict(sign=(low, high), radius=error, stats=dict(stats), trace=trace,
                allowance=root.work, cutoff=cutoff)


def solve(circuit, output=0, *, variables=2048, cutoff=None, cap=4096, grouped=True, fallback=True,
          product_terminal=False):
    """Return a certified interval. Only promise_label may use the promise."""
    try:
        gates = list(circuit)
        root = declare(forecast(gates, output, variables=variables))
        result = compile_task(root, cutoff=cutoff, cap=cap, grouped=grouped,
                              product_terminal=product_terminal)
    except (Unsupported, RecursionError) as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    a, b = result['sign']
    lo, hi = max(F(0), (1-b)/2), min(F(1), (1-a)/2)
    assert lo <= hi
    third = F(1, 3)
    label = ('NO' if hi <= third else 'YES' if lo >= 2*third else
             'GAP' if lo > third and hi < 2*third else 'UNRESOLVED')
    result.update(label=label, interval=(lo, hi), primary_label=label)
    if lo == hi:
        result['probability'] = lo
    if label == 'UNRESOLVED' and (lo > third or hi < 2*third):
        result['promise_label'] = 'YES' if lo > third else 'NO'
    if fallback and label == 'UNRESOLVED':
        # One separate, bounded attempt on the original representation only.
        alt = previous(gates, output, variables=variables, tests=10000, sums=512)
        result['fallback'] = alt['label']
        cert = alt.get('certificate')
        if cert:
            result['fallback_tests'] = cert.tests
            if cert.forms is not None and 'probability' in alt:
                result['fallback_sums'] = 1 << len(cert.forms)
        if alt['label'] != 'UNRESOLVED':
            result['label'] = alt['label']
            result.pop('promise_label', None)
            if 'probability' in alt:
                p = alt['probability']
                assert lo <= p <= hi
                result.update(interval=(p, p), probability=p, sign=(1-2*p, 1-2*p), radius=F(0))
    return result
