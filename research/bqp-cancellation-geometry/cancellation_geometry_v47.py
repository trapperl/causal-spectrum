"""R47. Complete bounded-codimension search for cubic Boolean phases over GF(2).

solve() uses only gates and output, on the two-phase layout of R45. The default
selector budget is two. Run this file to reproduce the comparison and controls.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import binary_kernel, decision_polynomial, random_circuit, reference
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import (contract, insert, packed_tensor, recover as rank_recover,
                                       rows, span, verify)
from cancellation_geometry_v22 import hyperplane, joint_pick, lowrank_space, restriction_pair
from cancellation_geometry_v28_cover import bits
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import layout, monomial_oracle, predicate, restricted_gap
from cancellation_geometry_v46 import random_chart, selectors


def first_candidates(cubic, n, k):
    tensor = packed_tensor(cubic, n)
    if k == 2:
        # The restriction to these three axes is a volume form. No nonzero
        # probe in their span has zero contraction.
        axes = list(bits(min(cubic)))
    else:
        axes, independent = [], {}
        for i, matrix in enumerate(tensor):
            if insert(independent, matrix):
                axes.append(1 << i)
                if len(axes) == k+1:
                    break
        if len(axes) <= k:
            # At most k essential coordinates. A nonzero row vanishes on
            # the radical, so restricting by it drops that dimension by >=1.
            return [next(r for r in rows(tensor[axes[0].bit_length()-1],n) if r)]
    candidates = set()
    for a in span(axes)[1:]:
        candidates.update(lowrank_space(contract(tensor,a), n, cap=2*k))
    return sorted(candidates, key=lambda a: (a.bit_count(),a))


def find_cuts(phase, n, budget):
    """Find at most budget independent parities, or certify none exist."""
    if budget < 0:
        raise ValueError("negative selector budget")
    if any(t < 0 or t.bit_length() > n or t.bit_count() > 3 for t in phase):
        raise ValueError("expected a cubic or lower phase in the declared dimension")
    cubic = {t for t in phase if t.bit_count() == 3}
    if not cubic:
        return ()
    if budget == 0:
        return None
    if budget == 1:
        choices = selectors(cubic,n)
        return (min(choices, key=lambda a: (a.bit_count(),a)),) if choices else None
    for mask in first_candidates(cubic,n,budget):
        # The top cubic is identical on both parallel cosets. Removing the
        # pivot here makes every returned suffix independent of this mask.
        zero, _ = hyperplane(cubic, (1 << n)-1, mask)[0]
        suffix = find_cuts(zero, n, budget-1)
        if suffix is not None:
            return (mask,) + suffix
    return None


def minimum_cuts(phase,n,budget):
    if budget < 0:
        raise ValueError("negative selector budget")
    for k in range(min(budget,n)+1):
        cuts = find_cuts(phase,n,k)
        if cuts is not None:
            return cuts
    return None


def measured_probability(first, delta, n, shift, cuts, offset):
    joined = first ^ {m << n for m in first} ^ {m << (2*n) for m in delta}
    joined.symmetric_difference_update(b << n for b in bits(shift))
    for i in range(n):
        x,z,y = 1 << i,1 << (n+i),1 << (2*n+i)
        joined.symmetric_difference_update((x|y, z|y))
    masks = tuple(cuts) + tuple(m << n for m in cuts)
    z = Fraction(conditional_gap(joined,3*n,masks), 1 << (2*n))
    return (1 + (z if offset else -z))/2


def conditional_gap(phase, dimension, masks):
    full = (1 << dimension)-1

    def block(current, live, depth):
        if depth == len(masks):
            return restricted_gap(current, full^live, 0, dimension)
        return sum(block(branch, remaining, depth+1) for branch,remaining
                   in hyperplane(current,live,masks[depth]))

    return block(phase,full,0)


def ordinary_circuit(circuit, output, budget=2):
    """Run on the existing general circuit-to-cubic compiler. None is an
    exhausted selector budget in this representation, never a NO decision."""
    f, variables, h = decision_polynomial(circuit,output)
    n = variables.bit_count()
    assert variables == (1 << n)-1 and h % 2 == 0
    cuts = minimum_cuts(f,n,budget)
    if cuts is None:
        return None
    z = Fraction(conditional_gap(f,n,cuts),1 << (h//2))
    return (1-z)/2,len(cuts)


@dataclass(frozen=True)
class Decision:
    probability: Fraction
    parity_wires: tuple
    quadratic_sums: int


def solve(circuit, output, budget=2):
    if budget < 0:
        raise ValueError("negative selector budget")
    for data, prefix, marker, oracle, marker2, shift, offset in phase_blocks(circuit,output):
        n = len(data)
        try:
            first = predicate(data,prefix[n:],marker)
            second = predicate(data,oracle,marker2)
        except Unsupported:
            continue
        s = sum(1 << i for i,w in enumerate(data) if w in shift)
        delta = derivative(second,s)
        if any(t.bit_count()>2 for t in delta) or any(t.bit_count()>3 for t in first):
            continue
        cuts = minimum_cuts(first,n,budget)
        if cuts is not None:
            p = measured_probability(first,delta,n,s,cuts,offset)
            assert 0 <= p <= 1
            wires = tuple(tuple(w for i,w in enumerate(data) if a >> i & 1) for a in cuts)
            return Decision(p,wires,4**len(cuts))
    raise Unsupported("no supported layout with a verified cut within budget")


def exhaustive_pair(f,n):
    """Independent oracle: enumerate dual planes and test triples on their annihilator."""
    tensor = packed_tensor(f,n)
    for a,b in combinations(range(1,1 << n),2):
        if a < b < a^b:
            space = list(binary_kernel([a,b],(1 << n)-1))
            if verify(tensor,space,n):
                return True
    return False


def valid(f,n,cuts):
    basis = {}
    if not all(insert(basis,c) for c in cuts):
        return False
    space = list(binary_kernel(cuts,(1 << n)-1))
    return verify(packed_tensor(f,n),space,n)


def fixture(m, seed):
    """Two R45 controls with a cross-block second phase; hide both coordinates."""
    size = 2*m+1
    n = 2*size
    rng = Random(seed)
    rows_a, dual = random_chart(n,rng)
    f, g, tvals, avals = set(), set(), [], []
    for j in (0,size):
        forms = [set(bits(a)) for a in rows_a[j:j+size]]
        xs,ys = forms[1:m+1], forms[m+1:]
        q0,q1 = set(),set()
        for x,y in zip(xs,ys):
            q0 ^= mul(x,y)
        for x,y in zip(xs[:-1],ys[:-1]):
            q1 ^= mul(x^xs[-1],y^ys[-1])
        f ^= q0 ^ mul(forms[0],q0^q1)
        a,b = set(),set()
        for row in dual[j+1:j+1+m]:
            a ^= set(bits(row))
        for row in dual[j+m+1:j+size]:
            b ^= set(bits(row))
        t = set(bits(dual[j]))
        g ^= mul(t,mul({0}|a,{0}|b))
        tvals.append(t)
        avals.append(a)
    cross = mul(tvals[0],mul(avals[0],avals[1]))
    shift = [v.bit_length()-1 for v in bits(rows_a[0]^rows_a[size])]
    def compile_oracle(terms):
        terms = sorted(terms)
        rng.shuffle(terms)
        return monomial_oracle(n,terms)
    return n, f, compile_oracle(f), [compile_oracle(h) for h in
                                      (g, g^cross, g^cross^tvals[0])], shift


def checks():
    rng = Random(4701)
    positive = negative = 0
    for n in range(4,9):
        triples = [a for a in range(1 << n) if a.bit_count() == 3]
        for _ in range(10):
            f = {a for a in triples if rng.randrange(3)==0}
            cuts = find_cuts(f,n,2)
            expected = exhaustive_pair(f,n)
            assert expected == (cuts is not None)
            if expected:
                assert valid(f,n,cuts)
                positive += 1
            else:
                negative += 1
    print("exhaustive dual-plane controls:",positive,"yes,",negative,"no",flush=True)
    for k in (1,2,3,4):
        f = {7 << (3*i) for i in range(k)}
        n = 3*k
        assert find_cuts(f,n,k-1) is None
        cuts = find_cuts(f,n,k)
        assert len(cuts)==k and valid(f,n,cuts)
    assert valid({7},5,find_cuts({7},5,5))
    print("one through four disjoint triples, including insufficient budgets: passed",flush=True)
    for m in (1,2,4,6):
        for trial in range(2):
            n,f,first,oracles,shift = fixture(m,47000+100*m+trial)
            assert find_cuts(f,n,1) is None
            c = first_candidates({t for t in f if t.bit_count()==3},n,2)
            cuts = find_cuts(f,n,2)
            assert valid(f,n,cuts)
            old_rank, _, _ = rank_recover(packed_tensor(f,n),n,2)
            old_pair, _, _ = joint_pick(f,(1 << n)-1)
            old_good = old_pair is not None and all(all(t.bit_count()<=2 for t in h)
                       for h,_ in restriction_pair(f,(1 << n)-1,*old_pair))
            for oracle,p in zip(oracles,[Fraction(7,32),Fraction(9,32),Fraction(23,32)]):
                gates,out = layout(n,first,oracle,shift)
                answer = solve(gates,out)
                assert answer.probability == p and answer.quadratic_sums == 16
                if m <= 2:
                    assert reference(gates,out)[0] == p
            print("fixture",n,trial,"candidates",len(c),"rank baseline",old_rank is not None,
                  "joint baseline",old_good,"last circuit gates",len(gates),flush=True)
    from cancellation_geometry_v28_cases import RECIPES, circuit_cases
    rng = Random(4702)
    outcomes = {}
    for trial in range(64):
        n = rng.randint(3,6)
        gates = [('H',i) for i in range(n)] + random_circuit(n, rng.randint(6,26),rng)
        output = trial % n
        answer = ordinary_circuit(gates,output)
        key = None if answer is None else answer[1]
        outcomes[key] = outcomes.get(key,0)+1
        if answer is not None:
            assert answer[0] == reference(gates,output)[0]
    print("general compiler, 64 small circuits, minimum cuts (None exceeds two):",outcomes)
    for n,depth,seed,extended in RECIPES:
        gates = [('H',q) for q in range(n)] + random_circuit(n,depth,Random(seed))
        if extended:
            gates += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            output = n+3
        else:
            gates.append(('CCX',3,n-2,n))
            output = n
        answer = ordinary_circuit(gates,output)
        if answer is not None:
            assert reference(gates,output)[0] == answer[0]
        print("archived recipe, raw compiler",seed,answer,flush=True)
    for seed,phase,mask,truth in circuit_cases():
        n = mask.bit_count()
        cuts = minimum_cuts(phase,n,2)
        if cuts is not None:
            assert conditional_gap(phase,n,cuts) == truth
        print("archived residual",seed,n,None if cuts is None else len(cuts),flush=True)
    # End-to-end exercise of the optional third selector; force a coupling
    # in the readout derivative, then independently simulate all nine qubits.
    n = 9
    f = {7,56,448}
    gates,out = layout(n,monomial_oracle(n,f),monomial_oracle(n,{73,274}),[0,3,6])
    answer = solve(gates,out,budget=3)
    assert answer.quadratic_sums == 64 and reference(gates,out)[0] == answer.probability
    print("three-selector circuit",answer.probability,"with",answer.quadratic_sums,"sums")


if __name__ == '__main__':
    checks()
