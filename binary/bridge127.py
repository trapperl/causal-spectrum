"""127. Prove hidden alignment ambiguity and decode a shared measurement."""
from dataclasses import dataclass

import numpy as np

import scope_consistency as solver
import scope_design as design
import scope_parity as parity


N = solver.N


@dataclass(frozen=True)
class Ambiguity:
    sites: np.ndarray
    dest: np.ndarray
    info: dict
    fixed: np.ndarray
    graph: tuple
    views: tuple


def _binary(x, shape):
    return x.shape == shape and x.dtype.kind in 'biu' and ((x == 0) | (x == 1)).all()


def inspect(graph, views, offsets, pins):
    """Recognize F independent choices and one unknown relation between commands.

    The offsets are measured sets, not class lists aligned by the source.
    For each command order the horizontal pair by displacement. At every
    free site the first command uses x_i and the other uses x_i XOR flip.
    Outside the free set all links must already be forced under either flip.
    """
    if len(views) != 2 or len(offsets) != 2 or len(pins) != 2:
        raise ValueError('Expected two commands')
    root, nodes = design.frozen()
    if graph[0] != root or not np.array_equal(graph[1], nodes):
        raise ValueError('Requires frozen graph 110')
    for v, shifts in zip(views, offsets, strict=True):
        if (not _binary(v.x, (4, N, N)) or not _binary(v.y, v.x.shape)
                or not (v.x.sum(0) == 1).all()):
            raise ValueError('Expected four disjoint binary calibration boards')
        if (len(shifts) != 3 or len(set(shifts)) != 3
                or any(d not in solver.questions.WINDOW for d in shifts)):
            return None
    masks, count = solver.solve(views, offsets, pins)
    if count != 2:
        return None
    sites = np.flatnonzero(masks[0].sum(0) == 2)
    if not sites.size:
        return None
    sizes = np.ones(N*N, int)
    sizes[sites] = 2
    pairs, dest, fixed, shifts = [], [], [], []
    for v, ds, pin, mask in zip(views, offsets, pins, masks, strict=True):
        if not np.array_equal(mask.sum(0), sizes):
            return None
        pair = sorted(np.flatnonzero(mask[:, sites[0]]).tolist(), key=ds.__getitem__)
        if not mask[pair][:, sites].all() or any(ds[j][0] for j in pair):
            return None
        address = solver.addresses(ds)
        options = address[pair].T
        panels = v.x.reshape(4, -1)
        placed = panels[:, sites].argmax(0)
        if not panels[placed[:, None], options[sites]].all():
            return None
        ids = mask.argmax(0)
        if pin is not None and (sizes[pin[0]] != 1 or ds[ids[pin[0]]] != pin[1]):
            return None
        pairs.append(pair)
        dest.append(options)
        fixed.append(address[ids, np.arange(N*N)])
        shifts.append([list(map(int, ds[j])) for j in pair])

    # Propagation gives only necessary masks. Prove both permutations by
    # replaying a completion. Every other assignment has identical effects
    # since the two possible destinations at each free origin were occupied.
    orders = []
    for flip in (0, 1):
        order = [None]*3
        for j, left in enumerate(pairs[0]):
            order[left] = pairs[1][j ^ flip]
        order[order.index(None)] = 3-sum(pairs[1])
        if not np.array_equal(masks[0], masks[1][order]):
            return None
        for b, v in enumerate(views):
            sample = fixed[b].copy()
            sample[sites] = dest[b][sites, b & flip]
            if not np.array_equal(design.predict(graph, v.x, sample, b), v.y):
                return None
        orders.append(order)
    info = dict(free=len(sites), log2_maps=len(sites)+1, min_grains=len(sites)+1,
                orders=orders, shifts=shifts)
    dest, fixed = np.stack(dest), np.stack(fixed)
    for array in (sites, dest, fixed):
        array.setflags(write=False)
    return Ambiguity(sites, dest, info, fixed, graph, tuple(views))


def _measure(q, panels, answers):
    """Build exact arrival and departure constraints separately by command."""
    if len(panels) not in (2, 3) or len(answers) != len(panels):
        raise ValueError('Expected two or three responses')
    seen = np.zeros((2, N*N), bool)
    rows = ([], [])
    for (b, x), y in zip(panels, answers, strict=True):
        if b not in (0, 1) or not _binary(x, (N, N)) or not _binary(y, x.shape):
            raise ValueError('Invalid panel or response')
        sites = np.flatnonzero(x)
        if seen[b, sites].any():
            raise ValueError('Repeated origin under the same command')
        seen[b, sites] = True
        # At most two senders could target any one cell. Thus an odd
        # number of proposals to an empty cell means exactly one arrival.
        rows[b].extend(parity.equations(q.dest[b], x, y))
        filled = ((x == 0) & (y == 1)).ravel()
        viable = filled[q.dest[b, sites]] == (y.ravel()[sites, None] == 0)
        if not viable.any(1).all():
            raise ValueError('Impossible departure')
        forced = viable.sum(1) == 1
        rows[b].extend((1 << i, int(value)) for i, value in
                       zip(sites[forced].tolist(), viable[forced, 1], strict=True))
    shared = np.flatnonzero(seen.all(0))
    if len(shared) != 1 or not np.array_equal(np.flatnonzero(seen.any(0)), q.sites):
        raise ValueError('Expected each free site and one repeated witness')
    return rows, int(shared[0])


def decode(q, panels, answers, baseline):
    """Return nearest compatible point map and uncertainty on each link.

    Conditioning on each alignment leaves only unary and two-site equations.
    The nearest completion minimizes link Hamming distance independently
    per connected component. Non-invariant links never earn a certificate.
    """
    if baseline.shape != q.fixed.shape:
        raise ValueError('Expected a pair of route tables')
    rows, anchor = _measure(q, panels, answers)
    history = [(b, v.x, v.y) for b, v in enumerate(q.views)]
    history.extend((b, x, y) for (b, x), y in zip(panels, answers, strict=True))
    pending = np.zeros_like(q.fixed, bool)
    maps, orders, candidates = 0, [], []
    for flip, order in enumerate(q.info['orders']):
        # Reversing every label in a parity row changes its right side
        # exactly when the number of variables in the row is odd.
        constraints = rows[0]+[(m, rhs ^ (flip & m.bit_count())) for m, rhs in rows[1]]
        try:
            rank, forced = parity.eliminate(constraints)
        except ValueError:
            continue
        costs = (q.dest[0] != baseline[0, :, None]).astype(int)
        costs += q.dest[1, :, ::1-2*flip] != baseline[1, :, None]
        delta = costs[:, 0]-costs[:, 1]
        choice = parity.complete(constraints, delta > 0, np.abs(delta))
        routes = q.fixed.copy()
        for b in (0, 1):
            routes[b, q.sites] = q.dest[b, q.sites, choice[q.sites] ^ (b & flip)]
        if any(not np.array_equal(design.predict(q.graph, x, routes[b], b), y)
               for b, x, y in history):
            raise ValueError('Completion failed replay')
        open_sites = np.zeros(N*N, bool)
        open_sites[q.sites] = True
        open_sites[list(forced)] = False
        pending |= open_sites
        if candidates:
            pending |= routes != candidates[0]
        candidates.append(routes)
        orders.append(order)
        maps += 1 << (len(q.sites)-rank)
    # Coefficients are identical across flips. Each surviving alignment
    # contributes equally many maps and the two map families are disjoint.
    if not maps or maps & (maps-1):
        raise ValueError('Inconsistent answers')
    routes = min(candidates, key=lambda m: int((m != baseline).sum()))
    info = dict(remaining=maps.bit_length()-1, orders=orders, anchor=anchor,
                pending=int(pending.any(0).sum()), unresolved_links=int(pending.sum()))
    return routes, pending, info
