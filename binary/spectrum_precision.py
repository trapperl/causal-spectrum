"""Development-only arithmetic audit for the frozen 32-step integer planner.

Run separately from the timed contest. The reference temporarily replaces
arithmetic in this process, leaving the search algorithm and tie rules alone.
"""
from decimal import Decimal, localcontext, ROUND_CEILING
import json
from unittest.mock import patch

import numpy as np

import spectrum_check as check
import spectrum_demo as demo
import spectrum_guided as guided
import spectrum_plan as beam
import world126


def audit_tables():
    """Round up an independent logarithm. Handle exact powers of two directly."""
    def cost(p):
        p = max(1, p)
        if not p & (p-1):
            return 64*(beam.BITS+1-p.bit_length())
        value = 64*(Decimal(beam.Q)/p).ln()/Decimal(2).ln()
        return int(value.to_integral_value(rounding=ROUND_CEILING))

    with localcontext() as ctx:
        ctx.prec = 60
        expected = [cost(p) for p in range(beam.Q+1)]
    np.testing.assert_array_equal(beam._COST, expected)
    np.testing.assert_array_equal(guided.LOSS,
                                  [expected[(2*i+1)*beam.Q//130] for i in range(65)])

    # A move into the center or a departure from it depends on a five-cell
    # line. Test every binary occupancy and arrow assignment on that line.
    patterns = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    for bit in (0, 1):
        boards = np.zeros((1024, 24, 24), 'u1')
        links = np.zeros((*boards.shape, 2), bool)
        line = (slice(None), 12, slice(10, 15)) if not bit else (slice(None), slice(10, 15), 12)
        boards[line] = patterns[:, :5]
        links[line+(bit,)] = patterns[:, 5:]
        np.testing.assert_array_equal(world126.predict(boards, links, bit),
                                      world126.step(boards, links, bit))
    return dict(log_costs=len(expected), smoothed_costs=65, local_patterns=2048)


def project(flow, boards, steps, suffix=()):
    """Unrounded mean-field flow using binary64 scatter sums on the same edges."""
    mass = boards.reshape(-1, beam.CELLS).astype(float)
    dest = flow.dest
    keys = dest[:, None, :] + beam.CELLS*np.arange(len(mass))[None, :, None]
    for cmd in (None,)*steps+tuple(suffix):
        vacancy = np.ones((len(mass), beam.CELLS+1))
        vacancy[:, :-1] -= mass
        following = mass.copy()
        for b in ((0, 1) if cmd is None else (cmd,)):
            flux = mass*vacancy[:, dest[b]]*vacancy[:, flow.rival[b]]
            if cmd is None:
                flux *= 0.5
            following -= flux
            following += np.bincount(keys[b].ravel(), weights=flux.ravel(),
                                     minlength=mass.size).reshape(mass.shape)
        mass = following
    return mass


def log_cost(p):
    return -64*np.log2(np.maximum(p, 1/beam.Q))


class _RealCost:
    """Support the beam's existing probability indexing syntax."""

    def __getitem__(self, correct):
        return log_cost(correct/beam.Q)


def rank_endings(links, start, goal, steps, choices):
    flow = beam._Flow(links)

    def cost(word):
        p = project(flow, start[None], steps-len(word), word)
        return log_cost(np.where(goal.ravel(), p, 1-p)).sum()

    return sorted(choices, key=cost)


def score(outcomes, goal):
    # Count unpacked bits and use normalized probabilities. For the spatial
    # penalty, the relation Q**2 / 2**29 = 1/32 leaves weights 1 and 1/32.
    data = np.ascontiguousarray(outcomes.T, dtype='<u8')
    bits = np.unpackbits(data.view('u1'), axis=1, bitorder='little')
    hits = bits.reshape(len(data), 24, 24, 64).sum(axis=3).astype(float)
    correct = np.where(goal, hits, 64-hits)
    loss = log_cost((correct+.5)/65).sum((1, 2))

    def smooth(x):
        return 4*x + sum(np.roll(x, d, a) for a in (1, 2) for d in (-1, 1))

    near = smooth(hits/64-goal)
    far = smooth(near)
    return loss+(near**2+far**2/32).sum((1, 2))


def reference(model, start, goal):
    # The frozen retry divides inherited scores with //8. Scale first to
    # retain 30 fractional bits through that operation. The ordering scale
    # is constant across all candidates including their inherited costs.
    def real(flow, boards, remaining):
        return project(flow, boards, remaining)*beam.Q

    def fractional(outcomes, target):
        return score(outcomes, target)*(1 << 30)

    with (patch.object(beam._Flow, 'project', real),
          patch.object(beam, '_COST', _RealCost()),
          patch.object(guided, '_rank_endings', rank_endings),
          patch.object(guided, '_score', fractional)):
        return list(model.guided(start, goal, 32))


def paired(model, start, goal):
    """Compare on the integer beam's own candidates before the paths diverge."""
    project_int = beam._Flow.project
    stats = dict(frontiers=0, changed_sets=0, changed_best=0, max_probability_gap=0.)

    def observe(flow, boards, remaining):
        mass = project_int(flow, boards, remaining)
        p = project(flow, boards, remaining)
        stats['max_probability_gap'] = max(stats['max_probability_gap'],
                                           float(np.max(abs(mass/beam.Q-p))))
        fixed = beam._COST[np.where(goal.ravel(), mass, beam.Q-mass)].sum(1)
        precise = log_cost(np.where(goal.ravel(), p, 1-p)).sum(1)
        a, b = [np.argsort(v, stable=True)[:16] for v in (fixed, precise)]
        stats['changed_best'] += int(a[0] != b[0])
        stats['changed_sets'] += int(set(a) != set(b))
        stats['frontiers'] += 1
        return mass

    score_int = guided._score
    stats.update(packed_rounds=0, packed_changed_sets=0)

    def observe_score(outcomes, target):
        # Isolate the score difference before adding the parent's penalty.
        integer = score_int(outcomes, target)
        a, b = [np.argsort(v, stable=True)[:guided.WIDTH]
                for v in (integer, score(outcomes, target))]
        stats['packed_rounds'] += 1
        stats['packed_changed_sets'] += int(set(a) != set(b))
        return integer

    stream = model.guided(start, goal, 32)
    with patch.object(beam._Flow, 'project', observe):
        first = next(stream)
    with patch.object(guided, '_score', observe_score):
        return [first, *stream], stats


def packed_replay(links, start, goal):
    """Exercise all 64 lanes of one 32-move batch against unpacked execution."""
    masks, _ = guided._words(32, [(0, 1, 0, 1, 0, 1)])
    packed = guided._Futures(links).run(start[None], masks)
    states = np.broadcast_to(start, (64, 24, 24)).astype('u1')
    for bits in np.unpackbits(masks.view('u1'), bitorder='little').reshape(32, 64):
        states = np.where(bits[:, None, None], world126.step(states, links, 1),
                          world126.step(states, links, 0))
    raw = packed.copy().view('u1')
    unpacked = np.unpackbits(raw, axis=1, bitorder='little').T.reshape(states.shape)
    np.testing.assert_array_equal(unpacked, states)
    errors = (states != goal).sum((1, 2))
    np.testing.assert_equal(guided._closest(packed, goal), (0, errors.argmin(), errors.min()))


def audit(seed):
    actual, model, count = check._layout(seed, False)
    if count != 8 or not model.measured.all():
        raise AssertionError('Expected exactly eight complete direct observations')
    np.testing.assert_array_equal(model.links, actual)
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(actual, start, witness)[-1]
    packed_replay(model.links, start, goal)
    fixed, stats = paired(model, start, goal)
    precise = reference(model, start, goal)
    for answer in fixed+precise:
        observed = demo._replay(actual, start, answer.commands)
        np.testing.assert_array_equal(model.forecast(start, answer.commands), observed)
        np.testing.assert_array_equal(answer.end, observed[-1])
        np.testing.assert_equal(answer.distance, np.count_nonzero(goal != observed[-1]))
    return dict(seed=seed, **stats,
                initial_distances=[fixed[0].distance, precise[0].distance],
                final_distances=[fixed[-1].distance, precise[-1].distance],
                initial_word_changed=fixed[0].commands != precise[0].commands,
                final_word_changed=fixed[-1].commands != precise[-1].commands)


if __name__ == '__main__':
    print(json.dumps(dict(tables=audit_tables(),
                          rows=[audit(i) for i in range(32640100, 32640104)]), indent=2))
