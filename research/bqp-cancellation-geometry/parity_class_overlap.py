"""Meet an exact sparse prefix with a disjoint collection of stabilizer projectors."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist, echelon, known_value, normalize, parity, word_mul
from cancellation_geometry_v69 import Certificate
from joint_pauli_readout import Readout, product_word, pull, syndrome
from outcome_overlap import decide as previous_decide, evolve, intersection
from reachable_readout import Analysis
from transported_charge import compact_gates


def negate(word):
    x, z, sign = word
    return x, z, -sign


def projector_mass(words, state, n, norm):
    """One signed sum per X-orbit. All amplitudes share a common normalization."""
    basis = echelon(words, n)
    diagonal = [row for _, row in basis if not row[0]]
    shifts = [(p-n, row) for p, row in basis if row[0]]
    buckets = defaultdict(int)
    for label, amplitude in state.items():
        if any((sign < 0) != parity(z & label) for _, z, sign in diagonal):
            continue
        for pivot, (x, z, sign) in shifts:
            if label >> pivot & 1:
                amplitude *= -sign if parity(z & label) else sign
                label ^= x
        buckets[label] += amplitude
    return Fraction(sum(s*s for s in buckets.values()), norm << len(shifts))


def active_clifford(words, u, v):
    """Conjugate by a minus sign on the joint (-1,-1) space of u and v."""
    moved = []
    for word in words:
        a = syndrome(word, (u, v))
        row = word
        if a & 1:
            row = word_mul(row, v)
        if a & 2:
            row = word_mul(row, u)
        moved.append(negate(row) if a == 3 else row)
    return tuple(moved)


def split_gate(words, gate, n):
    """Return exact orthogonal preimages; None means no commuting guard exists."""
    if gate[0] != 'CCX':
        return (pull(Readout(words, frozenset()), gate, n).axes,)
    _, a, b, t = gate
    axes = ((0, 1 << a, 1), (0, 1 << b, 1), (1 << t, 0, 1))
    syn = [syndrome(w, words) for w in axes]
    if not any(syn):
        return (words,)
    basis = echelon(words, n)
    choice = None
    for h in (1, 2, 4, 3, 5, 6, 7):
        indices = [j for j in range(3) if h >> j & 1]
        mismatch = 0
        for j in indices:
            mismatch ^= syn[j]
        if mismatch:
            continue
        guard = product_word(axes, h)
        signed = negate(guard) if parity(h) else guard
        value = known_value(signed[0], signed[1], basis, n)
        if value is not None:
            choice = signed, indices[0], value*signed[2]
            break
        if choice is None:
            choice = signed, indices[0], None
    if choice is None:
        return None
    guard, pivot, fixed = choice
    if fixed == -1:
        return (words,)
    u,v = (axis for j,axis in enumerate(axes) if j != pivot)
    if fixed == 1:
        return (active_clifford(words, u, v),)
    return (words + (negate(guard),), active_clifford(words + (guard,), u, v))


@dataclass(frozen=True)
class Count:
    mass: Fraction
    splits: int
    completed: int
    omitted: int


def lower_mass(roots, suffix, state, n, norm, split_cap):
    mass = Fraction(0)
    splits = completed = omitted = 0
    stack = [(len(suffix), root) for root in reversed(roots)]
    while stack:
        end, words = stack.pop()
        while end:
            end -= 1
            children = split_gate(words, suffix[end], n)
            if children is None:
                omitted += 1
                break
            if len(children) == 2:
                if splits < split_cap:
                    stack.append((end, children[1]))
                    splits += 1
                else:
                    omitted += 1
            words = children[0]
        else:
            mass += projector_mass(words, state, n, norm)
            completed += 1
    return Count(mass, splits, completed, omitted)


@dataclass(frozen=True)
class Report:
    certificate: Certificate
    cut: int
    prefix_peak: int
    event: Count
    complement: Count | None


def analyze(circuit, checks, initial=0, *, state_cap=32, split_cap=32):
    """Probability that all (physical-wire mask, required XOR bit) equations hold."""
    if type(state_cap) is not int or state_cap < 1 or type(split_cap) is not int or split_cap < 0:
        raise ValueError('positive state cap and nonnegative split cap required')
    gates = normalize(circuit, 0, initial)
    checks = list(checks)
    if any(type(mask) is not int or mask < 0 or not isinstance(rhs,int) or rhs not in (0,1) for mask,rhs in checks):
        raise ValueError('nonnegative parity masks and binary parity values required')
    # Row reduction also detects a contradictory or empty conjunction.
    pivots = {}
    for mask,rhs in checks:
        while mask:
            p = mask.bit_length()-1
            if p not in pivots:
                pivots[p] = mask, rhs
                break
            m,v = pivots[p]
            mask, rhs = mask ^ m, rhs ^ v
        else:
            if rhs:
                return constant_report(0)
    if not pivots:
        return constant_report(1)

    live = {b.bit_length()-1 for mask, _ in pivots.values() for b in bitlist(mask)}
    retained = []
    for gate in reversed(gates):
        if live.intersection(gate[1:]):
            retained.append(gate)
            live.update(gate[1:])
    sites = sorted(live)
    masks = {q:1 << i for i,q in enumerate(sites)}
    gates = compact_gates(reversed(retained), sites)
    words = tuple((0, sum(masks[b.bit_length()-1] for b in bitlist(mask)), (-1)**rhs)
                  for mask,rhs in pivots.values())
    start = sum(masks[q] for q in sites if initial >> q & 1)
    state = {start:1}
    cut, peak = 0, 1
    for name,*qs in gates:
        op = (name, 1 << qs[-1], sum(1 << q for q in qs[:-1]))
        following = evolve(state, op)
        if len(following) > state_cap:
            break
        state = following
        peak = max(peak,len(state))
        cut += 1
    args = gates[cut:], state, len(sites), sum(a*a for a in state.values()), split_cap
    hit = lower_mass([words], *args)
    other = None
    upper = hit.mass
    if hit.omitted:
        # First violated equation partitions the complement into disjoint classes.
        other = lower_mass([words[:i]+(negate(row),) for i,row in enumerate(words)], *args)
        upper = 1-other.mass
    cert = Certificate('joint parity projector overlap', hit.mass, upper, cut=cut)
    return Report(cert,cut,peak,hit,other)


def constant_report(value):
    p = Fraction(value)
    return Report(Certificate('constant parity condition',p,p),0,1,Count(p,0,1,0),None)


def solve(circuit, output=0, initial=0, *, state_cap=32, split_cap=32):
    if not isinstance(output,int) or output < 0:
        raise ValueError('nonnegative output wire required')
    # Compact before building even a single mask for a possibly large wire label.
    gates = normalize(circuit, output, initial)
    sites = sorted({output, *(q for gate in gates for q in gate[1:])})
    bits = sum(((initial >> q) & 1) << i for i,q in enumerate(sites))
    return analyze(compact_gates(gates, sites), [(1 << sites.index(output),1)], bits,
                   state_cap=state_cap, split_cap=split_cap).certificate


def decide(circuit, output=0, initial=0, *, state_cap=32, split_cap=32):
    gates = list(circuit)
    cert = solve(gates,output,initial,state_cap=state_cap,split_cap=split_cap)
    if cert.label != 'UNRESOLVED':
        return cert
    def on_prefix(prefix, wire, bits):
        return solve(prefix,wire,bits,state_cap=state_cap,split_cap=split_cap)

    recovered = Analysis(gates,output,initial).decide(fallback=on_prefix)
    cert = intersection(cert,recovered)
    if cert.label != 'UNRESOLVED':
        return cert
    return intersection(cert,previous_decide(gates,output,initial))
