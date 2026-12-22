"""R45. Two phase layers with an implicit, potentially dense intermediate state.

Run python cancellation_geometry_v45.py. solve() receives only gates and output.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import reference, toggle
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import qgap
from cancellation_geometry_v28_cover import bits, bounded_coordinate_cover
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks, walsh


def predicate(data, gates, marked):
    """Exact Boolean ANFs on physical wires; cap stored degree at four."""
    state = {wire: {1 << i} for i,wire in enumerate(data)}
    for name, *controls, target in gates:
        if name == 'X':
            update = {0}
        elif name == 'CX':
            update = state.get(controls[0], set())
        elif name == 'CCX':
            update = set()
            for a in state.get(controls[0], ()):
                for b in state.get(controls[1], ()):
                    toggle(update, a | b)
        else:
            raise Unsupported("classical gates required inside phase block")
        new = state.get(target, set()) ^ update
        if any(term.bit_count() > 4 for term in new):
            raise Unsupported("a wire exceeds the supported intermediate degree")
        state[target] = new
    return state.get(marked, set())


def cover_of(phase, n):
    greedy = bounded_coordinate_cover(phase, n, node_cap=0).mask
    # The union of a maximal disjoint cubic packing is also a cover, and
    # has size <= 3 times the minimum cover. Either cover may be smaller.
    packing = 0
    for term in sorted(phase):
        if term.bit_count() == 3 and not term & packing:
            packing |= term
    return min((greedy, packing), key=int.bit_count)


def restricted_gap(phase, fixed, ones, dimension):
    rows = [0]*dimension
    linear = constant = 0
    zeros = fixed ^ ones
    for term in phase:
        if term & zeros:
            continue
        residual = term & ~fixed
        if not residual:
            constant ^= 1
        elif residual & (residual-1):
            a = residual & -residual
            b = residual ^ a
            assert b & (b-1) == 0
            rows[a.bit_length()-1] ^= b
            rows[b.bit_length()-1] ^= a
        else:
            linear ^= residual
    # The Gauss routine also sums the now-absent fixed coordinates.
    return qgap(rows, linear, constant) // (1 << fixed.bit_count())


@dataclass(frozen=True)
class Result:
    probability: Fraction
    cover_wires: tuple
    quadratic_sums: int


def solve(circuit, output):
    for data, prefix, first_mark, oracle, second_mark, shift, offset in phase_blocks(circuit, output):
        n = len(data)
        s = sum(1 << i for i,w in enumerate(data) if w in shift)
        try:
            first = predicate(data, prefix[n:], first_mark)
            second = predicate(data, oracle, second_mark)
        except Unsupported:
            continue
        delta = derivative(second, s)
        if any(m.bit_count() > 3 for m in first) or any(m.bit_count() > 2 for m in delta):
            continue
        # Registers, in ascending bit order: x,z,y. The phase is
        # F(x)+F(z)+y.(x+z)+s.z+G(y)+G(y+s).
        joined = set(first) ^ {m << n for m in first} ^ {m << (2*n) for m in delta}
        joined.symmetric_difference_update(bit << n for bit in bits(s))
        for i in range(n):
            x, z, y = 1 << i, 1 << (n+i), 1 << (2*n+i)
            joined.symmetric_difference_update((x|y, z|y))
        cover = cover_of(first, n)
        fixed = cover | (cover << n)
        total = 0
        ones = fixed
        while True:
            total += restricted_gap(joined, fixed, ones, 3*n)
            if not ones:
                break
            ones = (ones-1) & fixed
        expectation = Fraction(total, 1 << (2*n))
        probability = (1 + (expectation if offset else -expectation))/2
        assert 0 <= probability <= 1
        return Result(probability, tuple(data[i] for i in range(n) if cover & (1<<i)),
                      1 << fixed.bit_count())
    raise Unsupported("no verified layout with a cubic first phase and quadratic readout derivative")


def monomial_oracle(n, terms):
    gates = []
    for term in terms:
        controls = [b.bit_length()-1 for b in bits(term)]
        if len(controls) <= 2:
            gates.append((('X','CX','CCX')[len(controls)], *controls, n))
        else:
            # Compute a product with clean scratch, use it, then undo.
            chain = []
            product = controls[0]
            for i, wire in enumerate(controls[1:-1]):
                chain.append(('CCX',product,wire,n+1+i))
                product = n+1+i
            gates += chain + [('CCX',product,controls[-1],n)] + chain[::-1]
    return gates


def layout(n, first, second, shift, offset=False):
    hs = [('H',w) for w in range(n)]
    mark = [('H',n),('X',n),('H',n)]
    circuit = (hs + first + mark + first[::-1] + hs
               + second + mark + second[::-1] + hs)
    out = shift[0]
    circuit.extend(('CX',w,out) for w in shift[1:])
    if offset:
        circuit.append(('X',out))
    return circuit, out


def broad(m, mode):
    n = 2*m+1
    xs = [1 << i for i in range(1,m+1)]
    ys = [1 << i for i in range(m+1,2*m+1)]
    q0 = {x|y for x,y in zip(xs,ys)}
    q1 = set()
    for x,y in zip(xs[:-1],ys[:-1]):
        for a in (x,xs[-1]):
            for b in (y,ys[-1]):
                toggle(q1,a|b)
    first = q0 | {1|p for p in q0 ^ q1}
    second = []
    if mode != 'off':
        # Mark t times the indicators that both global parities are even.
        parities = [('X',n+1),('X',n+2)]
        parities += [('CX',w,n+1) for w in range(1,m+1)]
        parities += [('CX',w,n+2) for w in range(m+1,2*m+1)]
        second = parities + [('CCX',n+1,n+2,n+3),('CCX',0,n+3,n)]
        if mode == 'flip':
            second.append(('CX',0,n))
    return layout(n,monomial_oracle(n, sorted(first)),second,[0]), first


def checks():
    rng = Random(4501)
    for trial in range(75):
        n = rng.randint(2,6)
        def terms(k):
            return {sum(1 << w for w in rng.sample(range(n), rng.randint(0,min(n,k))))
                    for _ in range(rng.randrange(14))}
        f, g = terms(3), terms(3)
        shift = rng.sample(range(n), rng.randint(1,n))
        circuit, out = layout(n,monomial_oracle(n,f),monomial_oracle(n,g),shift,trial%2)
        assert solve(circuit,out).probability == reference(circuit,out)[0]
    print("75 random gate lists matched the exact statevector")
    for m in (2,4,16,64,128):
        n = 2*m+1
        for mode, target in [('off',Fraction(1,2)),('on',Fraction(1,8)),('flip',Fraction(7,8))]:
            (circuit,out), f = broad(m, mode)
            result = solve(circuit,out)
            assert result.probability == target and result.quadratic_sums == 4
            if m <= 4:
                assert reference(circuit,out)[0] == target
                raw = walsh((-1)**(sum(x&t == t for t in f)%2) for x in range(1<<n))
                assert {abs(a) for a in raw} == {2**m,3*2**m}
                assert sum(abs(a) == 3*2**m for a in raw) == (1 << (n-3))
            print(n, mode, len(circuit), result.cover_wires, result.quadratic_sums, target)
    # The cover is discovered from gates even after a sparse wire renaming.
    (gates,out), _ = broad(4, 'on')
    wires = sorted({w for gate in gates for w in gate[1:]})
    labels = [10**6+19*i for i in range(len(wires))]
    Random(4511).shuffle(labels)
    mapping = dict(zip(wires, labels))
    renamed = [(gate[0], *(mapping[w] for w in gate[1:])) for gate in gates]
    result = solve(renamed, mapping[out])
    assert result.cover_wires == (mapping[0],) and result.probability == Fraction(1,8)
    for k in range(1,5):
        n = 3*k
        first = monomial_oracle(n,[7 << (3*i) for i in range(k)])
        gates, out = layout(n,first,[],[0])
        result = solve(gates,out)
        assert len(result.cover_wires) == k and result.quadratic_sums == 4**k
    print("renamed hidden selector and disjoint-triple cost controls passed")
    # Quartic terms may disappear in a specific readout direction.
    first = monomial_oracle(5,[7])
    quartic = monomial_oracle(5,[15])
    for shift, supported in [([4],True), ([0],False)]:
        gates, out = layout(5,first,quartic,shift)
        try:
            result = solve(gates,out)
        except Unsupported:
            assert not supported
        else:
            assert supported and result.probability == reference(gates,out)[0]
    print("readout-dependent quartic acceptance and rejection passed")


if __name__ == '__main__':
    checks()
