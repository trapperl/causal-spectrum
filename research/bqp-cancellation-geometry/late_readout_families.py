"""Nonlinear second reads on a finite-state first pass over uniformly scrambled data."""
from random import Random


def _uniform_register(n):
    rng = Random(781+n)
    return [('H', i) for i in range(n)] + [
        ('CCX', *rng.sample(range(n), 3)) for _ in range(3*n)]


def _increment(gates, bit, low, high):
    gates.extend([('CCX', bit, low, high), ('CX', bit, low)])


def product_parity(m, flip=False):
    """The first pass asks whether the pair-product count is 1 mod 4."""
    if m < 2:
        raise ValueError('at least two pairs required')
    n = 2*m
    low, high, out = range(n, n+3)
    gates = _uniform_register(n)
    for i in range(m):
        helper = n+3+i
        gates.append(('CCX', i, m+i, helper))
        _increment(gates, helper, low, high)
    gates.extend([('X', high), ('CCX', low, high, out)])
    pairs = list(range(m))
    Random(317+m).shuffle(pairs)
    gates.extend(('CCX', i, m+i, out) for i in pairs)
    if flip:
        gates.append(('X', out))
    return gates, out


def equality(m, adjacent=True, flip=False):
    """XOR a weight-mod-four flag with word equality. Only the first-pass order varies."""
    if m < 2:
        raise ValueError('at least two pairs required')
    n = 2*m
    low, high, out = range(n, n+3)
    gates = _uniform_register(n)
    order = [q for i in range(m) for q in (i, m+i)] if adjacent else range(n)
    for bit in order:
        _increment(gates, bit, low, high)
    gates.extend([('X', high), ('CCX', low, high, out)])
    acc = None
    for i in range(m):
        match = n+3+2*i
        gates.extend([('X', match), ('CX', i, match), ('CX', m+i, match)])
        if acc is None:
            acc = match
        else:
            gates.append(('CCX', acc, match, match+1))
            acc = match+1
    gates.append(('CX', acc, out))
    if flip:
        gates.append(('X', out))
    return gates, out


def changed_comparison(m, flip=False):
    """Compare the same top two bits, then use different reversible lower-bit keys."""
    if m < 5:
        raise ValueError('at least five bits per word required')
    rng = Random(351+m)
    middle = [('CCX', *rng.sample(range(m, 2*m-2), 3)) for _ in range(4*m)]
    return comparison_pair(m, middle, flip)


def comparison_pair(m, middle, flip=False):
    """Compare twice with a caller-supplied reversible middle circuit."""
    if m < 2:
        raise ValueError('at least two bits per word required')
    gates = _uniform_register(2*m)
    x, y = range(m), range(m, 2*m)
    first, next_wire = append_comparison(gates, x, y, 2*m)
    gates.extend(middle)
    second, _ = append_comparison(gates, x, y, next_wire)
    gates.append(('CX', second, first))
    if flip:
        gates.append(('X', first))
    return gates, first


def append_comparison(gates, left, right, next_wire):
    """Append strict unsigned less-than. Both input words are least-significant first."""
    if len(left) != len(right) or not left:
        raise ValueError('expected nonempty words of equal length')
    less = next_wire
    next_wire += 1
    for x, y in zip(left, right):
        a, b, diff, update = range(next_wire, next_wire+4)
        next_wire += 4
        gates.extend([('CX', x, a), ('CX', y, b), ('CX', a, diff), ('CX', b, diff),
                      ('CX', less, update), ('CX', b, update), ('CCX', diff, update, less)])
    return less, next_wire
