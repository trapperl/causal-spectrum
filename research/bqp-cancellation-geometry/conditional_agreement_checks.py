"""Run from this directory with Python 3."""
from fractions import Fraction
from itertools import permutations
from random import Random

from bqp_experiment_v5 import reference
from conditional_agreement import analyze
from late_readout_families import changed_comparison
from shared_value_messages import decide


def random_checks():
    rng = Random(43251)
    for _ in range(180):
        wires = [3, 13, 27, 41, 111, 197, 233]
        seeds = rng.sample(wires, rng.randrange(1, 6))
        rest = [q for q in wires if q not in seeds]
        gates = [('H', q) for q in seeds]
        # The first non-preparation gate uses scratch, so equations reference these seeds.
        gates.append(('CX', seeds[0], rest[0]))
        for _ in range(20):
            name, k = rng.choice([('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample(wires, k)))
        out = rng.choice(wires)
        result = analyze(gates, out)
        cert = result.certificate
        p = reference(gates, out)[0]
        assert cert.lower <= p <= cert.upper
        for word in range(1 << len(seeds)):
            bits = {q: (word >> i) & 1 for i, q in enumerate(seeds)}
            packed = 1 + sum(bits[q] << j for j, q in enumerate(result.seeds, 1))
            for _, *qs in gates[len(seeds):]:
                if all(bits.get(q, 0) for q in qs[:-1]):
                    t = qs[-1]
                    bits[t] = 1 ^ bits.get(t, 0)
            for row in result.equations[bits.get(out, 0)]:
                assert (packed & row).bit_count() % 2 == 0
    assert analyze([('H', 1), ('H', 1)], 1) is None
    assert analyze([('H', 1), ('CX', 1, 2), ('H', 4)], 1) is None


def overwrite_example():
    # Seven dense, overlapping affine selectors, including dependent rows and offsets.
    # The two initial answer bits differ. A shared selected value overwrites both.
    seeds = (0, 1, 2, 3, 4, 5)
    masks = (7, 14, 28, 7 ^ 14, 14 ^ 28, 7 ^ 28, 7 ^ 14 ^ 28)
    gates = [('H', q) for q in seeds] + [('X', 9)]
    for j, mask in enumerate(masks):
        control = 20 + 3*j
        for i in seeds:
            if mask >> i & 1:
                gates.append(('CX', i, control))
        if (mask & 5).bit_count() % 2:
            gates.append(('X', control))
        for offset, target in enumerate((8, 9), 1):
            work = control + offset
            gates.extend([('CX', target, work), ('CX', 5, work),
                          ('CCX', control, work, target)])
    gates.append(('CX', 9, 8))
    ans = analyze(gates, 8)
    assert len(ans.equations[1]) == 3
    assert ans.certificate.upper == reference(gates, 8)[0] == Fraction(1, 8)
    # Requiring a selector and its complement eliminates every possible disagreement.
    gate = [('X', 20)]
    for w, t in ((100, 8), (101, 9)):
        gate += [('CX', t, w), ('CX', 5, w), ('CCX', 20, w, t)]
    inconsistent = gates[:-1] + gate + gates[-1:]
    assert analyze(inconsistent, 8).certificate.upper == reference(inconsistent, 8)[0] == 0


def sparse_event(n):
    # Keep seen-one and seen-two flags using fresh work; accept weight at most one.
    gates = [('H', i) for i in range(n)]
    seen, two = n, n+1
    for i in range(n):
        hit, new_two, new_seen = range(n+2+3*i, n+5+3*i)
        gates.extend([('CCX', seen, i, hit), ('CX', two, new_two), ('CX', hit, new_two),
                      ('CCX', two, hit, new_two), ('CX', seen, new_seen), ('CX', i, new_seen),
                      ('CX', hit, new_seen)])
        seen, two = new_seen, new_two
    return gates + [('X', two)], two


def family_checks():
    for m in (5, 10, 12, 32, 64, 128):
        for flip in (False, True):
            gates, out = changed_comparison(m, flip)
            ans = analyze(gates, out)
            expected = (Fraction(3, 4), 1) if flip else (0, Fraction(1, 4))
            assert (ans.certificate.lower, ans.certificate.upper) == expected
            top = {sum(1 << (ans.seeds.index(q)+1) for q in (i, i+m))
                   for i in (m-2, m-1)}
            assert set(ans.equations[int(not flip)]) == top
            if m in (10, 12):
                result = decide(gates, out)
                assert (result.lower, result.upper) == ((Fraction(7, 8), 1) if flip else (0, Fraction(1, 8)))
    for size in (2, 4, 8):
        worst = max(sum(abs(i-j) for i, j in enumerate(p)) for p in permutations(range(size)))
        assert worst == size*size//2
    for n in (5, 9):
        gates, out = sparse_event(n)
        ans = analyze(gates, out)
        assert ans.equations == ((), ())
        assert ans.certificate.label == 'UNRESOLVED'
        assert reference(gates, out)[0] == Fraction(n+1, 2**n)


if __name__ == '__main__':
    random_checks()
    overwrite_example()
    family_checks()
    print('180 random circuits matched statevector bounds and all reported equations held per input.')
    print('Seven dependent affine guards gave rank three; conflicting guards gave zero mass.')
    print('Comparison bounds recovered through 128-bit words; four previous misses now decided.')
    print('The weight-at-most-one event has no necessary affine equation at sizes 5 and 9.')
