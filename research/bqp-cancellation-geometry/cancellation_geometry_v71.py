"""Exact output-observable contraction with a fixed table-entry budget."""
import json
import sys
from dataclasses import asdict
from fractions import Fraction

import numpy as np

from bqp_experiment_v5 import bitlist, decision_polynomial
from cancellation_geometry_v37_planner import elimination_order
from cancellation_geometry_v50 import bags, core
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v70 import decide as previous_decide


def forecast(phase, live, order):
    sizes = [scope.bit_count() for scope in bags(phase, live, order)]
    return sum(1 << k for k in sizes), max(sizes, default=0)


def factor_product(axes, factors):
    table = np.ones((2,) * len(axes), dtype=np.int64)
    bound = 1
    for scope, values, magnitude in factors:
        bound *= magnitude
        if bound.bit_length() >= 63 and table.dtype != object:
            table = table.astype(object)
        table *= values.reshape([2 if q in scope else 1 for q in axes])
    return table, bound


def contract(phase, order, *, split_at=None):
    """Bucket tables have sorted binary axes. Keep a global power of two.

    Each intermediate is checked against an integer bound before arithmetic.
    Python integers take over if signed 64-bit arithmetic could overflow.
    """
    buckets = {x: [] for x in order}
    rank = {x: j for j, x in enumerate(order)}
    scalar = -1 if 0 in phase else 1
    exponent = 0
    for term in phase:
        if term:
            axes = tuple(bitlist(term))
            values = np.ones((2,) * len(axes), dtype=np.int64)
            values.flat[-1] = -1
            buckets[min(axes, key=rank.get)].append((axes, values, 1))
    for x in order:
        factors = buckets.pop(x)
        if not factors:
            exponent += 1
            continue
        axes = sorted({q for scope, _, _ in factors for q in scope})
        if split_at and len(axes) >= split_at:
            # Contract the two eliminated-bit slices before forming their union.
            short_axes = [q for q in axes if q != x]
            halves = []
            bounds = []
            for side in (0, 1):
                slices = []
                for scope, values, magnitude in factors:
                    index = tuple(side if q == x else slice(None) for q in scope)
                    part = values[index]
                    if isinstance(part, int):
                        # Indexing a unary object array returns a native Python integer.
                        part = np.asarray(part, dtype=object)
                    slices.append((tuple(q for q in scope if q != x), part, magnitude))
                half, bound = factor_product(short_axes, slices)
                halves.append(half)
                bounds.append(bound)
            if sum(bounds).bit_length() >= 63:
                halves[0] = halves[0].astype(object)
            values = np.asarray(halves[0] + halves[1])
        else:
            table, bound = factor_product(axes, factors)
            if (2 * bound).bit_length() >= 63 and table.dtype != object:
                table = table.astype(object)
            values = np.asarray(table.sum(axis=axes.index(x)))
        axes.remove(x)
        if not axes:
            scalar *= int(values.item())
            if not scalar:
                return 0
            continue
        combined = int(np.bitwise_or.reduce(values.ravel()))
        if not combined:
            return 0
        shift = (combined & -combined).bit_length() - 1
        if shift:
            values = values >> shift
            exponent += shift
        magnitude = max(abs(int(values.min())), abs(int(values.max())))
        if values.dtype == object and magnitude.bit_length() < 63:
            values = values.astype(np.int64)
        buckets[min(axes, key=rank.get)].append((tuple(axes), values, magnitude))
    return scalar << exponent


def decide(circuit, output=0, initial=0, *, fallback=previous_decide):
    order = []
    phase, live, h = decision_polynomial(circuit, output, initial, retirement_order=order)
    reduced, active, scale = core(phase, live)
    if scale == 0:
        return Certificate('zero signed sum', Fraction(1, 2), Fraction(1, 2))
    greedy, _ = elimination_order(reduced, active, max_width=active.bit_count())
    choices = [
        ('raw temporal', phase, live, order, 1),
        ('reduced temporal', reduced, active, [x for x in order if x & active], scale),
        ('reduced min-fill', reduced, active, greedy, scale),
    ]
    eligible = []
    for name, poly, mask, seq, multiple in choices:
        entries, width = forecast(poly, mask, seq)
        if width <= 19 and entries <= 130_000_000:
            eligible.append((entries, name, poly, seq, multiple))
    if not eligible:
        return fallback(circuit, output, initial)
    _, name, poly, seq, multiple = min(eligible, key=lambda item: item[0])
    signed = multiple * contract(poly, seq)
    assert h % 2 == 0
    p = (1 - Fraction(signed, 1 << (h // 2))) / 2
    assert 0 <= p <= 1
    return Certificate(name, p, p)


if __name__ == '__main__':
    problem = json.load(sys.stdin)
    result = decide(problem['gates'], problem.get('output', 0), problem.get('initial', 0))
    print(json.dumps(dict(label=result.label, **asdict(result)), default=str))
