"""125. Fixed families of new layouts. Do not filter worlds by solver output."""
import numpy as np

import extend_inputs as grid
import scope_consistency as solver
import scope_counter as old
import scope_inquiry as inquiry
import scope_questions as questions
import scope_repair as repair


SUPPORTED = ('paired', 'changed')
GROUPS = (*SUPPORTED, 'unique', 'blind', 'mixed')
N = old.world.N


def setting(seed, group):
    """Return source law, target law and hidden field for the evaluator only."""
    if group not in GROUPS:
        raise ValueError('Unknown alignment family')
    if group == 'unique':
        return old._setting(seed, 'ordinary')

    target = old.patches._field(seed+50000)
    rng = np.random.default_rng([seed, 125001])

    def pick(values):
        return int(rng.choice(values))

    if group in SUPPORTED:
        # The two visible directions select column residues in 115. One
        # residue is split at row 24. The masked direction can leave its
        # panel only at a split or seam. Opposite vertical signs expose
        # disjoint strips, leaving no shared identification of this pair.
        def triple(sign):
            fixed = (0, pick((-6, -3, 3, 6)))
            across = (pick(range(-6, 7)), pick((-5, -4, -2, -1, 1, 2, 4, 5)))
            hidden = (sign*pick((3, 4, 5, 6)), pick((-6, -3, 0, 3, 6)))
            return fixed, across, hidden
        sign = pick((-1, 1))
        a, b = triple(sign), triple(-sign)
        return (a, b), (a, b[::-1] if group == 'changed' else b), target

    def horizontal(n):
        xs = [d for d in range(-6, 7) if d]
        return tuple((0, int(x)) for x in rng.choice(xs, n, replace=False))

    if group == 'blind':
        # The vertical direction is visible. Neither horizontal direction
        # can be distinguished in row panels, under either command.
        def blind():
            return (*horizontal(2), (pick((-3, -2, -1, 1, 2, 3)), pick(range(-6, 7))))
        law = blind(), blind()
    else:
        # In a two-row band one of the two vertical displacements stays
        # inside, depending on row parity. The second command stays inside.
        law = ((*horizontal(1), (1, pick(range(-6, 7))), (-1, pick(range(-6, 7)))),
               horizontal(3))
    return law, law, target


def _control(seed, group, graph, source_step, target_step):
    """Use observed directions and deliberately uninformative target panels."""
    views, offsets, pins, actions, source = [], [], [], [], []
    width = 2 if group == 'mixed' else 1
    color = np.indices((N, N))[0]//width % 4
    panels = (color == np.arange(4)[:, None, None]).astype('u1')
    for bit in (0, 1):
        x = old.patches._scenes(seed, 114002+bit, 8)
        y = source_step(bit, x)
        source.append((x, y))
        known, src = repair._source(
            seed, bit, x, y, lambda z: source_step(bit, z))
        observed = target_step(bit, panels)
        v = solver.inspect(graph, bit, known, panels, observed)
        site = None
        if group == 'mixed' and bit == 1 and src is None:
            # Pin the other command at one observed mover. This fixes a
            # single correspondence, leaving two live alignments.
            first = views[0]
            moved = np.flatnonzero(((first.x == 1) & (first.y == 0)).any(0))
            if len(moved):
                site = int(moved[0])
        answer = questions.ask(site, lambda z: target_step(bit, z))
        views.append(v)
        offsets.append(inquiry._update(known, answer))
        pins.append((site, answer) if answer is not None else None)
        isolated = int(src is not None)+int(site is not None)
        actions.append(dict(source=grid._hash(x, y), known=inquiry._pairs(known),
                            source_site=src, calibration=grid._hash(panels, observed),
                            before=int(v.error.sum()), site=site, reason=group,
                            answer=list(answer) if answer is not None else None,
                            grains=int((x == 1).sum()+panels.sum())+isolated))
    baseline, _ = solver.repair(graph, views, offsets, pins)
    return views, offsets, pins, actions, source, baseline


def calibrate(seed, group, graph, source_law, truth, target):
    """Use 119 unchanged for both primary groups and the solved control."""
    if group in SUPPORTED or group == 'unique':
        mode = 'ordinary' if group == 'unique' else 'double'
        c = old._calibrate(seed, mode, graph, source_law, truth, target)
    elif group in ('blind', 'mixed'):
        src = inquiry.source_field(seed, 0)
        c = _control(seed, group, graph,
                     lambda b, x: old.world.step(x, src, source_law[b]),
                     lambda b, x: old.world.step(x, target, truth[b]))
    else:
        raise ValueError('Unknown alignment family')
    for action in c[3]:
        action['boards'] = 12+int(action['source_site'] is not None)+int(action['site'] is not None)
    return c
