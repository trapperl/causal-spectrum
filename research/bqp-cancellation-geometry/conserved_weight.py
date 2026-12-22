"""Exact one-bit probability from a locally certified Hamming-weight invariant."""
from fractions import Fraction

from bqp_experiment_v5 import normalize
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v69 import Certificate


def preserves_weight(block):
    """Check a reversible classical block on just the wires it touches."""
    sites = sorted({wire for gate in block for wire in gate[1:]})
    bit = {wire: 1 << i for i,wire in enumerate(sites)}
    flips = [(sum(bit[q] for q in gate[1:-1]),bit[gate[-1]]) for gate in block]
    for before in range(1 << len(sites)):
        after = before
        for controls,target in flips:
            if after & controls == controls:
                after ^= target
        if before.bit_count()!=after.bit_count():
            return False
    return True


def and_preparation(gates):
    """Read the disjoint fair-helper AND prefix of a normalized zero-input circuit."""
    helpers = set()
    cut = 0
    while cut<len(gates) and gates[cut][0]=='H':
        wire = gates[cut][1]
        if wire in helpers:
            raise Unsupported("preparation repeats a Hadamard wire")
        helpers.add(wire)
        cut += 1
    remaining = helpers.copy()
    data = set()
    while remaining:
        if cut==len(gates) or gates[cut][0]!='CCX':
            raise Unsupported("expected an AND from two fresh helpers")
        _,a,b,target = gates[cut]
        if a not in remaining or b not in remaining or target in helpers or target in data:
            raise Unsupported("preparations must use disjoint triples")
        data.add(target)
        remaining.difference_update((a,b))
        cut += 1
    return data,cut


def solve(circuit, output=0, initial=0, *, block_size=3):
    """Recognize independent AND preparations and a suffix of conservative blocks."""
    gates = normalize(circuit, output, initial)
    if initial or block_size<1:
        raise Unsupported("requires zero input and a positive block size")
    flipped = bool(gates and gates[-1]==('X',output))
    if flipped:
        gates.pop()
    data,cut = and_preparation(gates)
    suffix = gates[cut:]
    if output not in data or any(g[0]=='H' or not data.issuperset(g[1:]) for g in suffix):
        raise Unsupported("output and reversible suffix must use the prepared data")
    reachable = [True]+[False]*len(suffix)
    for start in range(len(suffix)):
        if reachable[start]:
            for end in range(start+1,min(start+block_size,len(suffix))+1):
                if not reachable[end] and preserves_weight(suffix[start:end]):
                    reachable[end] = True
    if not reachable[-1]:
        raise Unsupported("no partition into local weight-preserving blocks")
    probability = Fraction(3 if flipped else 1,4)
    return Certificate("conserved Hamming weight",probability,probability)
