"""125. Detect two alignments, buy one witness, and retain any unresolved links."""
from dataclasses import dataclass

import numpy as np

import alignment124 as diagnostic
import scope_coloring as coloring
import scope_consistency as solver
import scope_design as design
import scope_parity as parity


@dataclass(frozen=True)
class Proposal:
    info: dict
    panels: tuple = ()
    masks: tuple = ()
    addresses: tuple = ()
    graph: tuple = ()
    views: tuple = ()

    def shuffle(self, rng):
        return _locked(coloring.shuffle(list(self.panels), rng))


def _locked(panels):
    for _, x in panels:
        x.setflags(write=False)
    return tuple(panels)


def prepare(graph, views, offsets, pins):
    """Choose *both* boards from calibration alone. No answers or source pairing.

    The certificate is conditional on complete displacement sets and the
    frozen 110 graph. Surviving permutations alone do not prove ambiguity.
    A unique alignment is left to the existing observation procedure.
    """
    if len(views) != 2 or len(offsets) != 2 or len(pins) != 2:
        raise ValueError('Expected two calibrated commands')
    root, nodes = design.frozen()
    if graph[0] != root or not np.array_equal(graph[1], nodes):
        raise ValueError('Requires frozen graph 110')
    for v in views:
        if (v.x.shape != (4, design.N, design.N) or v.x.shape != v.y.shape
                or not ((v.x == 0) | (v.x == 1)).all() or not (v.x.sum(0) == 1).all()
                or not ((v.y == 0) | (v.y == 1)).all()):
            raise ValueError('Invalid calibration panels')
    if any(len(d) != 3 or len(set(d)) != 3 or any(t not in solver.questions.WINDOW for t in d)
           for d in offsets):
        return Proposal(dict(status='unsupported', reason='incomplete shifts', count=None))
    masks, count = solver.solve(views, offsets, pins)
    if count != 2:
        status = 'unique' if count == 1 else 'unsupported'
        return Proposal(dict(status=status, reason='alignment count', count=count))

    # A revealing site may distinguish the permutations only under command 1.
    # Always store permutations in command 0 -> 1 order, including on reversal.
    failures = []
    for bit in (0, 1):
        step = 1-2*bit
        try:
            orders, anchor, pair, boards, stripe = diagnostic.proposals(
                masks[::step], offsets[::step])
            orders = [np.argsort(p).tolist() if bit else list(p) for p in orders]
            proof = diagnostic.certificate(graph, views, offsets, pins, masks, orders)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        panels = _locked([(bit, x) for x in boards])
        info = dict(status='certified', count=count, reason=None, bit=bit, anchor=anchor,
                    certificate=proof, orders=orders, pair=pair.tolist(), stripe=stripe)
        addresses = tuple(solver.addresses(k) for k in offsets)
        return Proposal(info, panels, tuple(masks), addresses, graph, tuple(views))
    return Proposal(dict(status='unsupported', count=count, reason=' / '.join(dict.fromkeys(failures))))


def _observations(q, panels, answers):
    """Arrival parity is exact here. At most two origins can send to a cell.

    Include departures, since a shuffled board can hide arrivals by collision.
    A grain leaves iff its chosen destination changes from empty to occupied.
    """
    if not q.panels or len(panels) != 2 or len(answers) != 2:
        raise ValueError('Expected a supported design and two responses')
    bit = q.info['bit']
    dest = q.addresses[bit][q.info['pair']].T
    sites = np.flatnonzero(q.panels[0][1] | q.panels[1][1])
    rows = []
    for (b, x), (_, planned), y in zip(panels, q.panels, answers, strict=True):
        if (b != bit or x.shape != planned.shape or x.sum() != planned.sum()
                or y.shape != x.shape or not ((x == 0) | (x == 1)).all()
                or not ((y == 0) | (y == 1)).all()):
            raise ValueError('Invalid panel or answer')
        rows.extend(parity.equations(dest, x, y))
        ids = np.flatnonzero(x)
        filled = ((x == 0) & (y == 1)).ravel()
        allowed = filled[dest[ids]] == (y.ravel()[ids, None] == 0)
        if not allowed.any(1).all():
            raise ValueError('Impossible departure')
        fixed = allowed.sum(1) == 1
        rows.extend((1 << i, int(choice)) for i, choice in
                    zip(ids[fixed].tolist(), allowed[fixed, 1], strict=True))
    if not np.array_equal(np.sort(np.concatenate([np.flatnonzero(x) for _, x in panels])), sites):
        raise ValueError('Different origins')
    return sites, rows


def decode(q, panels, answers, baseline, *, link_mask=False):
    """Use the same exact inference on either the designed or matched schedule.

    In each alignment the witness has a known direction. All other measured
    choices are independent before probing. Reducing the resulting equations
    gives every forced link, even if several choices are correlated. Choose
    the compatible map nearest the frozen forecast. Return uncertainty per site
    (either link unresolved) or, with link_mask=True, per link.
    """
    sites, rows = _observations(q, panels, answers)
    bit, anchor = q.info['bit'], q.info['anchor']
    pair = np.array(q.info['pair'])
    a, b = q.masks
    union = np.zeros_like(q.masks)
    orders, maps, candidates = [], 0, []
    history = [(j, v.x, v.y) for j, v in enumerate(q.views)]
    history.extend((j, x, y) for (j, x), y in zip(panels, answers, strict=True))
    for order in q.info['orders']:
        perm = np.asarray(order)
        support = a & b[perm]
        labels = np.argsort(perm)[pair] if bit else pair
        witness = support[labels, anchor]
        if witness.sum() != 1:
            raise ValueError('Witness does not fix the alignment')
        try:
            constraints = [*rows, (1 << anchor, int(witness[1]))]
            basis = parity._reduce(constraints)
        except ValueError:  # The response excludes this alignment.
            continue
        # Each parity component has one binary choice. Prefer the setting
        # closest to the previous map under both commands together.
        cost = sum((table[ids] != prior).astype(int) for table, ids, prior in
                   zip(q.addresses, (labels, perm[labels]), baseline, strict=True))
        choice = parity.complete(constraints, cost[1] < cost[0], abs(cost[1]-cost[0]))
        sample = support.argmax(0)
        sample[sites] = labels[choice[sites]]
        for site, (mask, rhs) in basis.items():
            if mask == 1 << site:
                support[labels[1-rhs], site] = False
        routes = [d[ids, np.arange(len(ids))] for d, ids in
                  zip(q.addresses, (sample, perm[sample]), strict=True)]
        if any(not np.array_equal(design.predict(q.graph, x, routes[j], j), y)
               for j, x, y in history):
            raise ValueError('Completion does not replay the history')
        candidates.append(np.stack(routes))
        union[0] |= support
        union[1, perm] |= support
        orders.append(order)
        maps += 1 << (len(sites)-len(basis))
    # Adding a witness equation changes rank independently of its RHS, so
    # either one alignment survives or two disjoint sets of the same size.
    if not maps or maps & (maps-1):
        raise ValueError('Inconsistent answers')
    pending_links = union.sum(1) != 1
    pending = pending_links.any(0)
    routes = min(candidates, key=lambda m: int((m != baseline).sum()))
    info = dict(remaining=maps.bit_length()-1, orders=orders, pending=int(pending.sum()),
                unresolved_links=int(pending_links.sum()))
    return routes, pending_links if link_mask else pending, info
