"""116. Linear consequences of the exact-one arrival rule, over GF(2)."""
from collections import defaultdict
from math import fsum

import numpy as np


def equations(options, x, y=None):
    """Return (bit mask, RHS) rows for one panel, indexed by flat origin.

    Bit i selects the second destination of grain i when set. Equal options
    fix the route, so this grain contributes no unknown. Ignore departures.
    With y absent, give the rows guaranteed before observing the board, with
    zero RHS. Their rank measures independent constraints. Their forced keys
    identify recoverable sites, but their forced values are placeholders.
    """
    options = np.asarray(options)
    x = np.asarray(x).ravel()
    if (options.shape != (x.size, 2) or options.dtype.kind not in 'iu'
            or (options < 0).any() or (options >= x.size).any()):
        raise ValueError('Expected two destination indices per site')
    if y is not None:
        y = np.asarray(y).ravel()
        if y.size != x.size:
            raise ValueError('Expected one outcome per site')

    # At an initially empty target the first choice contributes 1 XOR bit,
    # the second contributes bit. A fixed sender counts only once.
    fixed = defaultdict(int)
    senders = defaultdict(list)
    for i in np.flatnonzero(x == 1).tolist():
        a, b = options[i].tolist()
        if a == b:
            fixed[a] += 1
        else:
            senders[a].append((i, 1))
            senders[b].append((i, 0))

    rows = []
    if y is not None:
        # Include unexplained arrivals, even those with no possible senders.
        for target in np.flatnonzero((x == 0) & (y == 1)).tolist():
            fixed.setdefault(target, 0)
    for target in sorted(fixed.keys() | senders.keys()):
        if x[target] != 0:
            continue
        terms = senders.get(target, ())
        count = fixed.get(target, 0)
        arrived = y is not None and y[target] == 1
        if count + len(terms) > 2:
            # Three proposals also leave the target empty. On arrival,
            # exactly one proposal implies odd parity for any fan-in.
            if not arrived:
                continue
            if count:
                if count > 1:
                    rows.append((0, 1))
                rows.extend((1 << i, constant) for i, constant in terms)
                continue
        mask = sum(1 << i for i, _ in terms)
        rhs = (count + sum(c for _, c in terms) + int(arrived)) % 2
        rows.append((mask, rhs if y is not None else 0))
    return rows


def _insert(basis, mask, rhs):
    """Extend an echelon basis if consistent. Leave it intact on conflict."""
    while mask:
        key = mask.bit_length()-1
        if key not in basis:
            basis[key] = (mask, rhs)
            return True
        row, value = basis[key]
        mask ^= row
        rhs ^= value
    return rhs == 0


def _reduce(rows):
    """Reduce each pivot to a function of the free bits only."""

    basis = {}
    for mask, rhs in rows:
        mask, rhs = int(mask), int(rhs)
        if mask < 0 or rhs not in (0, 1):
            raise ValueError('Expected a nonnegative mask and a binary RHS')
        if not _insert(basis, mask, rhs):
            raise ValueError('Inconsistent arrival equations')

    pivots = 0
    for key in sorted(basis):
        mask, rhs = basis[key]
        while mask & pivots:
            row, value = basis[(mask & pivots).bit_length()-1]
            mask ^= row
            rhs ^= value
        basis[key] = (mask, rhs)
        pivots |= 1 << key
    return basis


def eliminate(rows):
    """Return rank and singleton consequences. Other pivots depend on free bits."""
    basis = _reduce(rows)
    return len(basis), {i: rhs for i, (mask, rhs) in basis.items() if mask == 1 << i}


def complete(rows, preferred, weights):
    """Choose one consistent assignment. Guesses carry no certificate.

    For unary and pair equations each unforced group has one free bit.
    Maximize the total weight of agreements independently in each group.
    For a more general reduced system use greedy consistent extension by
    decreasing weight. Both methods break ties by lower site index.
    """
    preferred = np.asarray(preferred).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    basis = _reduce(rows)
    if (weights.size != preferred.size or max(basis, default=-1) >= preferred.size
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not ((preferred == 0) | (preferred == 1)).all()):
        raise ValueError('Expected one binary preference and finite nonnegative weight per site')
    answer = preferred.astype('u1')
    if any(mask.bit_count() > 2 for mask, _ in basis.values()):
        for i in np.argsort(-weights, kind='stable').tolist():
            if not _insert(basis, 1 << i, int(answer[i])):
                answer[i] ^= 1
        return answer

    groups = defaultdict(list)
    for i, (mask, rhs) in basis.items():
        free = mask ^ (1 << i)
        if free:
            groups[free.bit_length()-1].append((i, rhs))
        else:
            answer[i] = rhs
    for root, members in groups.items():
        # Highest-index pivots leave the smallest site as the free root.
        members.append((root, 0))
        vote = fsum(weights[i] if answer[i] != flip else -weights[i] for i, flip in members)
        choice = int(answer[root]) if vote == 0 else int(vote > 0)
        for i, flip in members:
            answer[i] = choice ^ flip
    return answer
