"""Independent truth tables for every coordinate subcube; a planted size control."""
from functools import reduce
from operator import and_
from random import Random

from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_check import oracle
from cancellation_geometry_v32 import CubeSearch, traverse


def small_checks():
    rng = Random(32017)
    checked = 0
    for d in range(5):
        for k in range(5):
            terms = [m for m in range(1 << (d+k)) if m.bit_count() <= 3
                     and (m & ((1 << d)-1)).bit_count() <= 2]
            for _ in range(12):
                phase = [m for m in terms if rng.randrange(4) == 0]
                plan = compile_stream(phase, d+k, [1 << i for i in range(d)])
                valid, _ = oracle(phase, plan)
                search = CubeSearch(plan)
                for free in range(1 << k):
                    for anchor in range(1 << k):
                        if free & anchor:
                            continue
                        expected = reduce(and_, (vs for a, vs in enumerate(valid)
                                                  if a & ~free == anchor))
                        shift = search.witness(free, anchor)
                        assert bool(expected) == (shift is not None)
                        if shift is not None:
                            assert (expected >> shift) & 1
                        checked += 1
    print(f'PASS {checked} subcubes against exhaustive original-phase truth tables')


def planted_control():
    # Phase (1+s)x + sy + sx times the parity of all other outer bits.
    # At s=0 flip x; at s=1 flip y. Both are needed. All outer bits occur.
    for k in (10, 14, 20, 28):
        selector = 1 << (k+1)
        phase = {1, 1|selector, 2|selector}
        phase.update(1|selector|(1<<j) for j in range(2,k+1))
        plan = compile_stream(phase,k+2,[1,2])
        opened, certs, trials = traverse(plan,8,'descending')
        assert not opened and len(certs) == 2 and trials == 3
        assert {(anchor, z) for _, anchor, z in certs} == {(0,1),(selector >> 2,2)}
        print(f'planted k={k}, groups={1 << (k-8)}, opened=0, node tests={trials}')


if __name__ == '__main__':
    small_checks()
    planted_control()
