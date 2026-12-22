"""R46: find every single parity that quadraticizes a cubic, then decide R45's circuit."""
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from time import perf_counter

from bqp_experiment_v5 import binary_kernel, reference
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import insert, packed_tensor, recover as rank_recover
from cancellation_geometry_v22 import hyperplane, proposals
from cancellation_geometry_v28_cover import bits
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import cover_of, layout, monomial_oracle, predicate, restricted_gap


def selectors(first, n):
    """All successful nonzero masks for a nonquadratic cubic; at most seven."""
    cubic = {term for term in first if term.bit_count() == 3}
    if not cubic:
        raise ValueError("quadratic phase needs no selector")
    anchor = min(cubic)
    variables = (1 << n)-1
    answer = []
    seed = anchor
    while seed:
        mask = seed
        for bit in bits(variables ^ anchor):
            # The quartic coefficient of L*F on anchor U {bit} must vanish.
            if sum(((anchor ^ a) | bit) in cubic for a in bits(seed)) % 2:
                mask |= bit
        if all(all(t.bit_count() <= 2 for t in branch)
               for branch, _ in hyperplane(cubic, variables, mask)):
            answer.append(mask)
        seed = (seed-1) & anchor
    return sorted(answer)


def paired_expectation(first, delta, n, shift, mask):
    # Restrict both input copies and their Fourier cross terms in the same
    # affine charts. The physical output shift and second phase stay untouched.
    joined = first ^ {t << n for t in first} ^ {t << (2*n) for t in delta}
    joined.symmetric_difference_update(b << n for b in bits(shift))
    for i in range(n):
        x, z, y = 1 << i, 1 << (n+i), 1 << (2*n+i)
        joined.symmetric_difference_update((x|y, z|y))
    if not mask:
        return Fraction(restricted_gap(joined, 0, 0, 3*n), 1 << (2*n))
    fixed = (mask & -mask) * (1 + (1 << n))
    total = 0
    for one, live in hyperplane(joined, (1 << (3*n))-1, mask):
        for two, _ in hyperplane(one, live, mask << n):
            total += restricted_gap(two, fixed, 0, 3*n)
    return Fraction(total, 1 << (2*n))


@dataclass(frozen=True)
class Decision:
    probability: Fraction
    selector_wires: tuple
    quadratic_sums: int


def solve(circuit, output):
    for data, prefix, marker, oracle, marker2, shift, offset in phase_blocks(circuit, output):
        n = len(data)
        try:
            first = predicate(data, prefix[n:], marker)
            second = predicate(data, oracle, marker2)
        except Unsupported:
            continue
        shift_mask = sum(1 << i for i,w in enumerate(data) if w in shift)
        delta = derivative(second, shift_mask)
        if any(t.bit_count() > 2 for t in delta) or any(t.bit_count() > 3 for t in first):
            continue
        choices = selectors(first,n) if any(t.bit_count()==3 for t in first) else [0]
        if not choices:
            continue
        mask = min(choices, key=lambda a: (a.bit_count(),a))
        expectation = paired_expectation(first,delta,n,shift_mask,mask)
        p = (1 + (expectation if offset else -expectation))/2
        assert 0 <= p <= 1
        return Decision(p, tuple(w for i,w in enumerate(data) if mask >> i & 1), 4 if mask else 1)
    raise Unsupported("no verified single-parity reduction for this layout and readout")


def random_chart(n, rng):
    rows, echelon = [], {}
    while len(rows) < n:
        row = rng.randrange(1,1 << n)
        if insert(echelon,row):
            rows.append(row)
    # Reduce [A | I] to [I | inverse(A)], then transpose the right half.
    aug = [r | (1 << (n+i)) for i,r in enumerate(rows)]
    for j in range(n):
        pivot = next(i for i in range(j,n) if (aug[i] >> j) & 1)
        aug[j],aug[pivot] = aug[pivot],aug[j]
        for i in range(n):
            if i != j and aug[i] & (1 << j):
                aug[i] ^= aug[j]
    dual = [sum(1 << j for j,row in enumerate(aug) if row >> (n+i) & 1) for i in range(n)]
    return rows,dual


def scrambled(m, seed):
    """Test fixture only. Compile transformed phases into shuffled monomials."""
    rng = Random(seed)
    n = 2*m+1
    rows,dual = random_chart(n,rng)
    forms = [set(bits(row)) for row in rows]
    xs, ys = forms[1:m+1],forms[m+1:]
    q0, q1 = set(),set()
    for a,b in zip(xs,ys):
        q0 ^= mul(a,b)
    for a,b in zip(xs[:-1],ys[:-1]):
        q1 ^= mul(a^xs[-1],b^ys[-1])
    f = q0 ^ mul(forms[0],q0^q1)
    a,b = 0,0
    for r in dual[1:m+1]:
        a ^= r
    for r in dual[m+1:]:
        b ^= r
    t = set(bits(dual[0]))
    g = mul(t, mul({0}|set(bits(a)), {0}|set(bits(b))))
    def compile_phase(terms):
        terms = sorted(terms)
        rng.shuffle(terms)
        return monomial_oracle(n, terms)
    shift = [b.bit_length()-1 for b in bits(rows[0])]
    return n,f,compile_phase(f),compile_phase(g),compile_phase(g^t),shift,rows[0]


def checks():
    rng = Random(4601)
    tested = 0
    for n in range(3,8):
        triples = [i for i in range(1 << n) if i.bit_count()==3]
        for _ in range(20):
            f = {i for i in triples if rng.randrange(3)==0} or {triples[0]}
            valid = [l for l in range(1,1 << n)
                     if all(all(t.bit_count() <= 2 for t in h)
                            for h,_ in hyperplane(f,(1<<n)-1,l))]
            assert selectors(f,n) == valid
            tested += 1
    assert selectors({7,56},6) == []
    assert len(selectors({7},3)) == 7
    assert rank_recover(packed_tensor({7},6),6,1)[0] is None
    degenerate = selectors({7},6)
    assert degenerate == list(range(1,8))
    g,o = layout(6,monomial_oracle(6,[7,56]),[],[0])
    try:
        solve(g,o)
    except Unsupported:
        pass
    else:
        raise AssertionError("unexpected single-parity reduction")
    g,o = layout(5,monomial_oracle(5,[3,12]),[],[1])
    result = solve(g,o)
    assert result.quadratic_sums == 1 and result.probability == reference(g,o)[0]
    print("exhaustive selector comparisons:", tested)
    print("low-rank ambiguity, two-selector rejection, and quadratic control passed")
    runs = 0
    for m in (2,4,8,12,16):
        for trial in range(3):
            n,f,first,second,flipped,shift,planted = scrambled(m,46000+100*m+trial)
            assert selectors(f,n) == [planted]
            coordinate = cover_of(f,n).bit_count()
            occupied = 0
            for term in sorted(f):
                if term.bit_count()==3 and not occupied & term:
                    occupied |= term
            baseline, queries, _ = rank_recover(packed_tensor(f,n),n,1)
            rank_ok = baseline is not None and list(binary_kernel(baseline,(1<<n)-1)) == [planted]
            counts, _, _ = proposals(f,n)
            top_ok = bool(counts) and counts.most_common(1)[0][0] == planted
            elapsed = 0.0
            for oracle,expected in [(second,Fraction(1,8)),(flipped,Fraction(7,8))]:
                gates,out = layout(n,first,oracle,shift)
                start = perf_counter()
                result = solve(gates,out)
                elapsed += perf_counter() - start
                assert result.selector_wires == tuple(shift) and result.probability == expected
                assert result.quadratic_sums == 4
                if m <= 4:
                    assert reference(gates,out)[0] == expected
                runs += 1
            print("case", n,trial,planted.bit_count(),occupied.bit_count()//3,coordinate,
                  rank_ok,queries,top_ok,len(gates),round(elapsed,3),flush=True)
            if m <= 4:
                # Hold the phase fixed; the output mask no longer identifies its selector.
                other = next(i for i in range(n) if (1 << i) != planted)
                gates,out = layout(n,first,second,[other])
                result = solve(gates,out)
                assert result.selector_wires == tuple(shift)
                assert result.probability == reference(gates,out)[0]
    print("scrambled promised decisions:",runs)


if __name__ == '__main__':
    checks()
