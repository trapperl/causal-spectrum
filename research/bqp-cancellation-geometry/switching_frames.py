"""Choose sparse Clifford coordinates at each cut without enumerating switch histories."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from math import gcd

from bqp_experiment_v5 import bitlist, cone, echelon, normalize, parity, word_mul
from cancellation_geometry_v69 import Certificate
from commuting_core import expansion
from joint_pauli_readout import Readout, pull
from outcome_overlap import intersection
from parity_class_overlap import decide as previous_decide, lower_mass
from transported_charge import compact_gates


def transport(words, gates):
    readout = Readout(tuple(words), frozenset())
    for gate in gates:
        readout = pull(readout, gate, 0)  # Clifford conjugation needs only the wire labels.
    return readout.axes


def primitive(state):
    divisor = reduce(gcd, state.values(), 0)
    return {x:a//divisor for x,a in state.items()} if divisor > 1 else state


def apply_word(word, label, amplitude):
    x,z,sign = word
    return label ^ x, amplitude * (-sign if parity(z & label) else sign)


def reflect(state, axes):
    updated = defaultdict(int)
    for word, coeff in expansion(axes):
        for label, amplitude in state.items():
            dest, signed = apply_word(word,label,amplitude)
            updated[dest] += coeff*signed
    return primitive({x:a for x,a in updated.items() if a})


def convert(state, cliffords, n, cap):
    """Exact change of frame, up to a common nonzero scalar, or None if support exceeds cap."""
    if not cliffords:
        return state if len(state) <= cap else None
    zs = tuple((0,1 << i,1) for i in range(n))
    xs = tuple((1 << i,0,1) for i in range(n))
    tableau = transport(zs + xs, cliffords)
    basis = echelon(tableau[:n], n)
    shifts = [row for _,row in basis if row[0]]
    if (1 << len(shifts)) > len(state)*cap:
        return None

    # Construct the common signed column U|0>; squares of its entries are all 1/D.
    root = 0
    for pivot, (_,z,sign) in reversed(basis):
        if pivot < n and parity(z & root) != (sign < 0):
            root |= 1 << pivot
    column = {root:1}
    for row in shifts:
        column.update(dict(apply_word(row,y,a) for y,a in list(column.items())))
    result = defaultdict(int)
    for label, amplitude in state.items():
        word = (0,0,1)
        for bit in bitlist(label):
            word = word_mul(word,tableau[n + bit.bit_length()-1])
        for y, a in column.items():
            dest, signed = apply_word(word,y,a)
            result[dest] += amplitude*signed
    result = {y:a for y,a in result.items() if a}
    return primitive(result) if len(result) <= cap else None


@dataclass(frozen=True)
class Report:
    certificate: Certificate
    reached: int
    gates: int
    switches: tuple  # (gate cut, old anchor, new anchor) in the normalized output cone
    attempts: int
    peak: int       # retained entries, after each accepted conversion
    join_attempts: int


def analyze(circuit, output=0, initial=0, *, cap=32, split_cap=32):
    if type(cap) is not int or cap < 1 or type(split_cap) is not int or split_cap < 0:
        raise ValueError('positive state cap and nonnegative split cap required')
    gates = cone(normalize(circuit,output,initial),output)
    sites = sorted({output, *(q for gate in gates for q in gate[1:])})
    gates = compact_gates(gates,sites)
    n = len(sites)
    target = sites.index(output)
    initial = sum(((initial >> q)&1) << i for i,q in enumerate(sites))
    # Anchor numbers count actual Clifford gates; equal frames from adjacent Toffolis coincide.
    cliffs = []
    anchor = attempts = reached = 0
    state = {initial:1}
    switches = []
    peak = 1
    checkpoints = [(0,0,state)]  # anchor, Clifford count, exact unnormalized ket
    for cut,gate in enumerate(gates,1):
        if gate[0] != 'CCX':
            cliffs.append(gate)
        else:
            _,a,b,t = gate
            axes = ((0,1<<a,1),(0,1<<b,1),(1<<t,0,1))
            framed = transport(axes,reversed(cliffs[anchor:]))
            tentative = reflect(state,framed)
            if len(tentative) <= cap:
                state = tentative
            else:
                # Latest anchors first. Every candidate is tested from the same exact ket.
                for new in range(len(cliffs),-1,-1):
                    if new == anchor:
                        continue
                    attempts += 1
                    relative = (cliffs[anchor:new] if anchor < new
                                else list(reversed(cliffs[new:anchor])))
                    changed = convert(tentative,relative,n,cap)
                    if changed is not None:
                        switches.append((cut,anchor,new))
                        anchor,state = new,changed
                        break
                else:
                    break
        reached = cut
        peak = max(peak,len(state))
        checkpoints.append((anchor,len(cliffs),state))

    words = ((0,1<<target,-1),)
    best = Certificate('switching frames unresolved',Fraction(0),Fraction(1))
    joins = 0
    for cut in range(reached,-1,-1):
        anchor,cliff_count,state = checkpoints[cut]
        # lower_mass walks this list in reverse: physical suffix first, then frame.
        suffix = cliffs[anchor:cliff_count] + gates[cut:]
        norm = sum(a*a for a in state.values())
        hit = lower_mass([words],suffix,state,n,norm,split_cap)
        upper = hit.mass
        if hit.omitted:
            miss = lower_mass([((0,1<<target,1),)],suffix,state,n,norm,split_cap)
            upper = 1-miss.mass
        cert = Certificate('switching Clifford frames and parity overlap',hit.mass,upper,cut=cut)
        best = intersection(cert,best)
        joins += 1
        if best.label != 'UNRESOLVED':
            break
    return Report(best,reached,len(gates),tuple(switches),attempts,peak,joins)


def decide(circuit, output=0, initial=0, *, cap=32, split_cap=32):
    gates = list(circuit)
    cert = analyze(gates,output,initial,cap=cap,split_cap=split_cap).certificate
    if cert.label != 'UNRESOLVED':
        return cert
    return intersection(cert,previous_decide(gates,output,initial))
