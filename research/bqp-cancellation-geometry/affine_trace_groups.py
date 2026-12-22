"""Group interfering branches by their affine action on a jointly uniform data register."""
from fractions import Fraction

from bqp_experiment_v5 import normalize
from cancellation_geometry_v17 import insert
from cancellation_geometry_v51 import apply
from cancellation_geometry_v69 import Certificate
from conditional_agreement import affine_mass
from joint_pattern import conjunction_cut, pattern_interval


def _indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def _compose(first, second):
    """Homogeneous rows, constant in bit zero; execute first and then second."""
    return tuple(apply(first, row) for row in second)


def _trace(action):
    basis = {}
    for i, row in enumerate(action):
        insert(basis, row ^ (1 << i))
    return affine_mass(basis)


def _read_bank(gates):
    pos = 0
    data, occupied = {}, set()
    while pos+1 < len(gates):
        h, cx = gates[pos:pos+2]
        if h[0] != 'H' or cx[:2] != ('CX', h[1]) or occupied.intersection(cx[1:]):
            break
        data[h[1]] = len(data)+1
        occupied.update(cx[1:])
        pos += 2
    if not data:
        return None
    # Either side of this purification may evolve unitarily on its own.
    spectators = occupied.difference(data)
    while pos < len(gates):
        wires = gates[pos][1:]
        if not (all(q in data for q in wires) or all(q in spectators for q in wires)):
            break
        pos += 1
    end = max((i+1 for i, g in enumerate(gates) if g[0] == 'H'), default=0)
    identity = tuple(1 << i for i in range(len(data)+1))
    active, flags, maps = set(), {}, {}
    previous = None
    while pos < end:
        name, *qs = gates[pos]
        if name == 'H':
            q = qs[0]
            if q in active:
                active.remove(q)
            elif q not in flags and q not in occupied:
                flags[q] = len(flags)
                active.add(q)
            else:
                return None
            pos += 1
            continue
        is_swap = name == 'CX' and all(q in data for q in qs)
        if is_swap:
            if pos+2 >= end or gates[pos+2] != gates[pos]:
                return None
            mid = gates[pos+1]
            if mid[0] != 'CCX' or mid[-1] != qs[0] or qs[1] not in mid[1:3]:
                return None
            flag = next(q for q in mid[1:3] if q != qs[1])
        elif name in ('CX', 'CCX') and qs[-1] in data:
            controls = [q for q in qs[:-1] if q in active]
            if len(controls) != 1 or any(q not in data and q not in active for q in qs[:-1]):
                return None
            flag = controls[0]
        else:
            return None
        if flag not in active or (flag in maps and flag != previous):
            return None
        if flag not in maps:
            maps[flag] = list(identity)
        rows = maps[flag]
        if is_swap:
            a, b = (data[q] for q in qs)
            rows[a], rows[b] = rows[b], rows[a]
        else:
            source = next((data[q] for q in qs[:-1] if q != flag), 0)
            rows[data[qs[-1]]] ^= rows[source]
        previous = flag
        pos += 3 if is_swap else 1
    if active or not flags:
        return None
    actions = [tuple(maps[q]) if q in maps else identity for q in flags]
    for i, a in enumerate(actions):
        if _compose(a, a) != identity:
            return None
        if any(_compose(a, b) != _compose(b, a) for b in actions[:i]):
            return None
    return end, occupied, flags, identity, actions


def _read_pattern(gates, output, end, occupied, flags):
    stop = len(gates)
    flipped = stop > end and gates[-1] == ('X', output)
    stop -= int(flipped)
    # OR synthesized as two copies and a product into a fresh target.
    tail = gates[stop-3:stop] if stop-end >= 3 else []
    if (len(tail) == 3 and [g[0] for g in tail] == ['CX', 'CX', 'CCX']
            and all(g[-1] == output for g in tail)
            and {tail[0][1], tail[1][1]} == set(tail[2][1:3])
            and all(g[-1] != output for g in gates[:stop-3])):
        factors, desired = tail[2][1:3], 0
        flip = not flipped
        affine = gates[end:stop-3]
    else:
        prefix, factors, flip = conjunction_cut(gates, output)
        if len(prefix) < end:
            return None
        affine, desired = prefix[end:], 1
    if occupied.intersection(factors):
        return None
    wires = {q: 1 << (j+1) for q, j in flags.items()}
    for name, *qs in affine:
        if name not in ('X', 'CX') or occupied.intersection(qs):
            return None
        change = 1 if name == 'X' else wires.get(qs[0], 0)
        wires[qs[-1]] = wires.get(qs[-1], 0) ^ change
    return [wires.get(q, 0) ^ desired for q in factors], flip


def _product(generators, mask, identity):
    value = identity
    for i in _indices(mask):
        value = _compose(value, generators[i])
    return value


def _adapted_basis(generators, identity):
    # Row spaces V_{i+1} = sum_g V_i (g-I), strictly decreasing until zero.
    levels = [identity]
    current = identity
    while current:
        pivots = {}
        for g in generators:
            for row in current:
                insert(pivots, apply(g, row) ^ row)
        current = tuple(pivots.values())
        if current:
            levels.append(current)
    pivots, ordered = {}, []
    for level in reversed(levels):
        for v in level:
            if insert(pivots, v):
                ordered.append(v)
    return ordered


def _character_basis(generators, target, identity):
    """Eliminate dependent commuting involutions, tracking the requested signs."""
    vectors = _adapted_basis(generators, identity)
    pivots = {}
    for j, g in enumerate(generators):
        bit = (target >> j) & 1
        while g != identity:
            for i, v in enumerate(vectors):
                delta = v ^ apply(g, v)
                if delta:
                    break
            key = i, delta.bit_length()
            if key not in pivots:
                pivots[key] = g, bit
                break
            h, other = pivots[key]
            g, bit = _compose(g, h), bit ^ other
        else:
            if bit:
                return None
    return list(pivots.values())


def _interval(checks, identity, actions, precision):
    basis = {}
    for row in checks:
        insert(basis, row)
    if 0 in basis:
        return Fraction(0), Fraction(0), 'inconsistent affine flag equations'
    rows = list(basis.values())
    target = sum((row & 1) << i for i, row in enumerate(rows))
    generators = [_product(actions, row >> 1, identity) for row in rows]
    signs = {identity: 1}
    for j, g in enumerate(generators):
        sign = -1 if target >> j & 1 else 1
        if g in signs:
            if signs[g] != sign:
                return Fraction(0), Fraction(0), 'opposite signs on equal actions'
        elif len(signs) < 128:
            signs.update({_compose(h, g): s*sign for h, s in signs.items()})
        else:
            # We have eight independent generators. Wire permutations admit a rank bound.
            limit = Fraction(3, 4)**8
            if limit < Fraction(1, max(8, precision)) and all(
                    row.bit_count() == 1 and row != 1 for a in generators for row in a[1:]):
                return Fraction(0), limit, 'permutation orbit bound'
            reduced = _character_basis(generators, target, identity)
            if reduced is None:
                return Fraction(0), Fraction(0), 'opposite signs on equal actions'
            independent = [h for h, _ in reduced]
            character = sum(b << i for i, (_, b) in enumerate(reduced))
            def moment(mask):
                return _trace(_product(independent, mask, identity))
            cert = pattern_interval(len(independent), character, moment, max(16, precision))
            return cert.lower, cert.upper, 'fixed-point traces on small-bias masks'
    p = sum(s*_trace(h) for h, s in signs.items())/len(signs)
    return p, p, 'signed groups of identical affine actions'


def analyze(circuit, output, inverse_error=4):
    if type(inverse_error) is not int or inverse_error < 2:
        raise ValueError('inverse_error must be an integer of at least two')
    gates = normalize(circuit, output, 0)
    bank = _read_bank(gates)
    if bank is None:
        return None
    end, occupied, flags, identity, actions = bank
    pattern = _read_pattern(gates, output, end, occupied, flags)
    if pattern is None:
        return None
    checks, flip = pattern
    lo, hi, method = _interval(checks, identity, actions, inverse_error)
    if flip:
        lo, hi = 1-hi, 1-lo
    return Certificate(method, lo, hi)
