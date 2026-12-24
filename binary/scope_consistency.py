"""115. Localize a replay failure and constrain the map on the original panels."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

import scope_design as design
import scope_questions as questions

N = questions.N
CELLS = N*N


@dataclass
class View:
    known: tuple
    x: np.ndarray
    y: np.ndarray
    routes: np.ndarray
    accepted: np.ndarray
    error: np.ndarray


def inspect(graph, bit, known, x, y):
    if x.shape != (4, N, N) or x.shape != y.shape or not (x.sum(0) == 1).all():
        raise ValueError('Four panels must probe each origin once')
    routes, accepted = questions.decode(graph, bit, known, x, y)
    error = design.predict(graph, x, routes, bit) != y
    return View(known, x, y, routes, accepted, error)


def addresses(offsets):
    """Return the flat destination of each origin for each candidate offset."""
    y, x = divmod(np.arange(CELLS), N)
    return np.array([((y+dy) % N)*N+(x+dx) % N for dy, dx in offsets], dtype=np.int32)


def _evidence(v):
    filled = (v.x == 0) & (v.y == 1)
    moved = (v.x == 1) & (v.y == 0)
    # A departure without a known arrival, or an arrival without a known
    # departure, must involve an omitted direction.
    out, inc = moved.copy(), filled.copy()
    open_only = (v.x == 1) & (v.y == 1)
    for dy, dx in v.known:
        out &= ~np.roll(filled, (-dy, -dx), axis=(1, 2))
        inc &= ~np.roll(moved, (dy, dx), axis=(1, 2))
        open_only &= np.roll(v.x == 0, (-dy, -dx), axis=(1, 2))
    return moved, filled, out, inc, open_only


def localize(v):
    """A mover with no explanation is certain. A stayer could have a rival."""
    if not v.error.any():
        return None, 'consistent'
    _, _, out, _, open_only = _evidence(v)
    for mask, reason in ((out.any(0), 'departure'), (open_only.any(0), 'stationary'),
                         (~v.accepted, 'signature'), (v.error.any(0), 'residual')):
        if mask.any():
            return int(np.flatnonzero(mask)[0]), reason
    raise ValueError('Replay mismatch without an affected cell')


def infer_one(v):
    """Query-free comparison under the additional single-omission hypothesis."""
    moved, filled, out, inc, _ = _evidence(v)
    if not out.any() and not inc.any():
        return None
    t, r, c = np.where(out)
    u, y, x = np.where(inc)
    survivors = []
    for dy, dx in questions.WINDOW:
        if (filled[t, (r+dy) % N, (c+dx) % N].all()
                and moved[u, (y-dy) % N, (x-dx) % N].all()):
            survivors.append((dy, dx))
    return survivors[0] if len(survivors) == 1 else None


def _constraints(v, offsets, pin):
    """Each row is a possible displacement, each column one origin."""
    dest = addresses(offsets)
    panel = v.x.reshape(4, -1).argmax(0)
    keys = dest + CELLS*panel
    filled = ((v.x == 0) & (v.y == 1)).ravel()
    empty = ((v.x == 0) & (v.y == 0)).ravel()
    left = ((v.x == 1) & (v.y == 0)).any(0).ravel()
    viable = filled[keys] == left
    if pin is not None:
        site, answer = pin
        viable[:, site] &= np.array([d == answer for d in offsets])
    return viable, keys, filled, empty


def _propagate(options, constraints):
    """Remove impossible senders until stable. Return None on contradiction.

    A new arrival requires exactly one sender. An initially empty site
    remaining empty takes zero or at least two proposals. An occupied
    destination tells us nothing about proposal count.
    """
    while True:
        before = int(options.sum())
        for keys, filled, empty in constraints:
            sizes = options.sum(0)
            if not sizes.min():
                return None
            fixed = options & (sizes == 1)
            possible = np.bincount(keys[options], minlength=filled.size)
            forced = np.bincount(keys[fixed], minlength=filled.size)
            if (filled & ((possible == 0) | (forced > 1))).any():
                return None
            exclude = (empty & (possible == 1))[keys]
            exclude |= (filled & (forced == 1))[keys] & ~fixed
            require = (filled & (possible == 1)) | (empty & (possible == 2) & (forced == 1))
            must = options & require[keys]
            if (must.sum(0) > 1).any():
                return None
            options &= ~exclude & (~must.any(0) | must)
        if int(options.sum()) == before:
            return options


def solve(views, offsets, pins):
    """One or two commands. The joint model assumes a common partition.

    Try all bijections between the *observed* displacement sets. Union
    surviving possibilities over all bijections. Propagation is a necessary
    test and can overestimate ambiguity. It never breaks ties by truth.
    """
    if not offsets[0] or any(len(k) != len(offsets[0]) for k in offsets):
        return None, 0
    constraints = [_constraints(*args) for args in zip(views, offsets, pins, strict=True)]
    union = [np.zeros_like(c[0]) for c in constraints]
    count = 0
    orders = permutations(range(len(offsets[0]))) if len(views) == 2 else [()]
    for order in orders:
        viable, *base = constraints[0]
        options = viable.copy()
        checks = [base]
        if order:
            other, keys, filled, empty = constraints[1]
            options &= other[list(order)]
            if not options.any(0).all():
                continue
            checks.append((keys[list(order)], filled, empty))
        support = _propagate(options, checks)
        if support is None:
            continue
        count += 1
        union[0] |= support
        if order:
            union[1][list(order)] |= support
    return (union if count else None), count


def _project(v, offsets, pin, support):
    """Keep 114's choice when still viable. Mark all unresolved guesses."""
    routes = v.routes.copy()
    certain = np.zeros(CELLS, bool)
    if support is not None:
        dest = addresses(offsets)
        certain = support.sum(0) == 1
        keep = (support & (dest == routes)).any(0)
        best = dest[support.argmax(0), np.arange(CELLS)]
        routes[~keep] = best[~keep]
    if pin is not None:
        site, answer = pin
        routes[site] = addresses([answer])[0, site]
        certain[site] = True
    return routes, certain


def _check_replay(graph, bit, v, result):
    routes, certain = result
    errors = int((design.predict(graph, v.x, routes, bit) != v.y).sum())
    if errors and certain.all():
        raise ValueError('Resolved map contradicts the frozen graph')
    return routes, certain, errors


def repair(graph, views, offsets, pins, paired=True):
    """Returns both maps. No simulator, true labels or new boards are available."""
    if not any(v.error.any() for v in views):
        return [(v.routes, v.accepted, 0) for v in views], 0
    masks, count = solve(views, offsets, pins) if paired else (None, 0)
    results = []
    for bit, (v, k, pin) in enumerate(zip(views, offsets, pins, strict=True)):
        if masks is not None:
            mask = masks[bit]
        elif not v.error.any() and pin is None:
            results.append((v.routes, v.accepted, 0))
            continue
        else:
            single, _ = solve([v], [k], [pin])
            mask = None if single is None else single[0]
        results.append(_check_replay(graph, bit, v, _project(v, k, pin, mask)))
    return results, count
