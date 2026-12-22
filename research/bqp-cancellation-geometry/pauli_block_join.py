"""Contract noncommuting Pauli blocks through affine constraints on basis-bit flips."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import BudgetExceeded, anti, bitlist, parity
from cancellation_geometry_v69 import Certificate
from commuting_core import compile_frame, conflict_edges, expansion
from joint_pauli_readout import decide as previous_decide


def components(triples):
    """Maximal connected sets of axis conflicts, ordered by first gate."""
    neighbors = [[] for _ in triples]
    for a, b in conflict_edges(triples):
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen = set()
    blocks = []
    for i in range(len(triples)):
        if i in seen:
            continue
        stack, members = [i], []
        seen.add(i)
        while stack:
            j = stack.pop()
            members.append(j)
            for k in neighbors[j]:
                if k not in seen:
                    seen.add(k)
                    stack.append(k)
        blocks.append([triples[j] for j in sorted(members)])
    return blocks


def multiply(terms, axes, *, left, measured):
    result = defaultdict(int)
    for (u, v, sign), factor in expansion(axes):
        # Left multiplication uses M R M; right multiplication uses R.
        coeff = sign*factor
        if left and anti((u, v), measured):
            coeff = -coeff
        for (x, z), c in terms.items():
            negative = parity(v & x) if left else parity(z & u)
            result[x ^ u, z ^ v] += (-coeff if negative else coeff)*c
    return {key: c for key, c in result.items() if c}


@dataclass
class Factor:
    terms: dict
    denominator: int


def local_factor(block, measured, term_cap):
    """Compute B = M U_block^dagger M U_block in its local Pauli span."""
    terms, denominator = {(0, 0): 1}, 1
    for axes in reversed(block):
        terms = multiply(terms, axes, left=True, measured=measured)
        terms = multiply(terms, axes, left=False, measured=measured)
        denominator *= 16
        if len(terms) > term_cap:
            raise BudgetExceeded('local block Pauli term cap')
        # All coefficients share a power-of-two denominator.
        shift = min(denominator.bit_length()-1,
                    min((abs(c) & -abs(c)).bit_length()-1 for c in terms.values()))
        if shift:
            terms = {word: c >> shift for word, c in terms.items()}
            denominator >>= shift
    return Factor(terms, denominator)


class Span:
    def __init__(self, source=None):
        self.rows = {} if source is None else source.rows.copy()

    def remainder(self, v):
        while v:
            row = self.rows.get(v.bit_length())
            if row is None:
                break
            v ^= row
        return v

    def add(self, v):
        v = self.remainder(v)
        if v:
            self.rows[v.bit_length()] = v


def boundaries(factors):
    """Affine hull of all remaining possible X masks at each cut."""
    n = len(factors)
    suffixes = [None]*(n+1)
    suffixes[n] = (0, Span())
    local = []
    for factor in factors:
        masks = {x for x, _ in factor.terms}
        offset = min(masks)
        diffs = Span()
        for x in masks:
            diffs.add(x ^ offset)
        local.append((offset, tuple(diffs.rows.values())))
    for i in reversed(range(n)):
        offset, rows = local[i]
        following, remaining = suffixes[i+1]
        span = Span(remaining)
        for v in rows:
            span.add(v)
        suffixes[i] = (offset ^ following, span)
    full_rank = len(suffixes[0][1].rows)
    past = Span()
    widths = [0]
    for i, (_, rows) in enumerate(local):
        for v in rows:
            past.add(v)
        widths.append(len(past.rows) + len(suffixes[i+1][1].rows) - full_rank)
    return suffixes, widths


@dataclass(frozen=True)
class JoinResult:
    probability: Fraction
    blocks: int
    largest_factor: int
    max_width: int
    peak_states: int


def contract(factors, measured, bits, state_cap):
    """Apply each commuting factor to the ket, keeping only closable displacements."""
    goal, final_z, final_sign = measured
    suffix, widths = boundaries(factors)
    max_width = max(widths)
    largest = max((len(f.terms) for f in factors), default=1)
    if suffix[0][1].remainder(goal ^ suffix[0][0]):
        return JoinResult(Fraction(1,2),len(factors),largest,max_width,0)
    # Work cap is on actual states after exact merging, not on a dimension estimate.
    amplitudes = {0: 1}
    denominator, peak = 1, 1
    for i, factor in enumerate(factors):
        offset, remaining = suffix[i+1]
        target = goal ^ offset
        next_states = defaultdict(int)
        for prev, amp in amplitudes.items():
            for (x, z), c in factor.terms.items():
                dest = prev ^ x
                if remaining.remainder(dest ^ target):
                    continue
                sign = -1 if parity(z & (bits ^ prev)) else 1
                next_states[dest] += amp*c*sign
        amplitudes = {v: a for v, a in next_states.items() if a}
        if len(amplitudes) > state_cap:
            raise BudgetExceeded('inter-block displacement cap')
        peak = max(peak, len(amplitudes))
        denominator *= factor.denominator
        if not amplitudes:
            break
    phase = -final_sign if parity(final_z & (bits ^ goal)) else final_sign
    mean = Fraction(phase*amplitudes.get(goal,0), denominator)
    p = (1-mean)/2
    assert 0 <= p <= 1
    return JoinResult(p,len(factors),largest,max_width,peak)


def shared_coordinates(factors, measured, limit):
    """Fair input X coordinates shared by blocks, and the mask of never-flipped bits."""
    all_x, all_z, _ = measured
    participants = defaultdict(int)
    for factor in factors:
        block_x = 0
        for x, z in factor.terms:
            block_x |= x
            all_z |= z
        all_x |= block_x
        for bit in bitlist(block_x):
            participants[bit] += 1
    eligible = [bit for bit, count in participants.items() if count >= 2 and not bit & all_z]
    eligible.sort(key=lambda bit: (-participants[bit], bit))
    return eligible[:limit], ~all_x


def restrict_terms(factor, fair_mask, minus, fixed_z, bits):
    terms = defaultdict(int)
    for (x, z), c in factor.terms.items():
        sign = -1 if parity((x & minus) ^ (z & fixed_z & bits)) else 1
        terms[x & ~fair_mask, z & ~fixed_z] += sign*c
    return Factor({w:c for w,c in terms.items() if c},factor.denominator)


@dataclass(frozen=True)
class SectorResult:
    certificate: Certificate
    fair_mask: int
    completed: int
    total: int


def sector_bounds(factors, measured, bits, state_cap, sector_bits):
    """Account for every sector, assigning the full probability interval to any unfinished join."""
    coords, fixed_z = shared_coordinates(factors, measured, sector_bits)
    fair = sum(coords)
    total = 1 << len(coords)
    completed, lower, upper = 0, Fraction(0), Fraction(0)
    x, z, sign = measured
    for pattern in range(total):
        minus = sum(bit for i,bit in enumerate(coords) if pattern >> i & 1)
        restricted = [restrict_terms(f,fair,minus,fixed_z,bits) for f in factors]
        neg = parity((x & minus) ^ (z & fixed_z & bits))
        reduced = x & ~fair, z & ~fixed_z, -sign if neg else sign
        try:
            p = contract(restricted,reduced,bits,state_cap).probability
        except BudgetExceeded:
            upper += 1
        else:
            completed += 1
            lower += p
            upper += p
    cert = Certificate('conditioned noncommuting blocks', lower/total, upper/total)
    return SectorResult(cert, fair, completed, total)


def prepare(circuit, output, initial, term_cap, state_cap):
    if any(not isinstance(v,int) or v < 1 for v in (term_cap,state_cap)):
        raise ValueError('positive integer term and state caps required')
    triples, measured, bits = compile_frame(circuit, output, initial)
    factors = [local_factor(block, measured, term_cap) for block in components(triples)]
    return factors, measured, bits


def analyze(circuit, output=0, initial=0, *, term_cap=256, state_cap=1024):
    factors, measured, bits = prepare(circuit,output,initial,term_cap,state_cap)
    return contract(factors, measured, bits, state_cap)


def solve(circuit, output=0, initial=0, *, term_cap=256, state_cap=1024, sector_bits=2):
    if not isinstance(sector_bits,int) or sector_bits < 0:
        raise ValueError('nonnegative integer sector budget required')
    try:
        factors, measured, bits = prepare(circuit,output,initial,term_cap,state_cap)
    except BudgetExceeded as err:
        return Certificate(str(err),Fraction(0),Fraction(1))
    try:
        result = contract(factors,measured,bits,state_cap)
    except BudgetExceeded:
        return sector_bounds(factors,measured,bits,state_cap,sector_bits).certificate
    return Certificate('noncommuting blocks with displacement join',result.probability,result.probability)


def decide(circuit, output=0, initial=0, *, term_cap=256, state_cap=1024, sector_bits=2):
    gates = list(circuit)
    cert = solve(gates,output,initial,term_cap=term_cap,state_cap=state_cap,sector_bits=sector_bits)
    if cert.label != 'UNRESOLVED':
        return cert
    old = previous_decide(gates,output,initial)
    return Certificate(old.method,max(cert.lower,old.lower),min(cert.upper,old.upper),cut=old.cut)
