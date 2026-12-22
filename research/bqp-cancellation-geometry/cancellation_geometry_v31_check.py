"""Exhaustively compare half coverage and surviving sums on small cubic phases."""
from functools import reduce
from operator import and_
from random import Random

from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_check import oracle
from cancellation_geometry_v31 import find_halves, integrate


def check(phase, n, basis):
    plan = compile_stream(phase, n, basis)
    valid, gaps = oracle(phase, plan)
    cases = covered = 0
    for h in range(plan.k + 1):
        hits = find_halves(plan, h)
        observed = {}
        total, visits = integrate(plan, h, hits, observed)
        assert total == sum(gaps) and visits == len(observed)
        width = 1 << h
        for start in range(0, len(valid), width):
            members = valid[start:start + width]
            skip = set()
            if reduce(and_, members):
                skip.update(range(width))
            for axis in range(h):
                for side in (0, 1):
                    group = [i for i in range(width) if (i >> axis) & 1 == side]
                    if reduce(and_, (members[i] for i in group)):
                        skip.update(group)
            for i in range(width):
                if i in skip:
                    assert start + i not in observed and gaps[start+i] == 0
                else:
                    assert observed[start + i] == gaps[start + i]
            cases += 1
            covered += len(skip)
    return cases, covered


if __name__ == '__main__':
    rng = Random(31031)
    totals = [0, 0]
    phases = 0
    for d in range(5):
        for k in range(5):
            terms = [m for m in range(1 << (d+k))
                     if m.bit_count() <= 3 and (m & ((1 << d)-1)).bit_count() <= 2]
            for _ in range(16):
                phase = [m for m in terms if rng.randrange(4) == 0]
                blocks, skipped = check(phase, d+k, [1 << i for i in range(d)])
                totals[0] += blocks
                totals[1] += skipped
                phases += 1
    print(f'PASS: {phases} phases, {totals[0]} block checks, {totals[1]} skipped member checks')
