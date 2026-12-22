"""Exactly matching small output marginals with separated AND probabilities."""
from fractions import Fraction
from math import lcm, prod

from late_readout_families import append_comparison


def laws(k):
    if type(k) is not int or k < 1:
        raise ValueError('positive marginal order required')
    nodes = [1] + [64*j*j for j in range(1,k+1)]
    q = 1 << (nodes[-1]-1).bit_length()
    signed = {0:Fraction(1)}
    for x in nodes:
        signed[x] = -prod(Fraction(y,y-x) for y in nodes if y != x)
    den = lcm(*(w.denominator for w in signed.values()))
    integers = {x:int(w*den) for x,w in signed.items()}
    positive = sum(w for w in integers.values() if w > 0)
    total = 1 << (positive.bit_length()+6)
    copies, remainder = divmod(total,positive)
    distributions = []
    for sign in (1,-1):
        counts = {x:copies*sign*w for x,w in integers.items() if sign*w > 0}
        counts[q] = counts.get(q,0)+remainder
        distributions.append(counts)
    return q,total,distributions


def probability(counts, total, q, width):
    return sum(Fraction(w,total)*Fraction(q-x,q)**width for x,w in counts.items())


def native_pattern(k, high):
    """Generate one native witness. The returned cut precedes the final AND."""
    q,total,distributions = laws(k)
    counts = distributions[0 if high else 1]
    gates = []
    next_wire = 0

    def register(size, value=0):
        nonlocal next_wire
        word = range(next_wire,next_wire+size)
        next_wire += size
        gates.extend(('X',wire) for i,wire in enumerate(word) if value >> i & 1)
        return word

    selector = register(total.bit_length()-1)
    gates.extend(('H',w) for w in selector)
    # Start at the last interval's threshold. Toggle each earlier difference
    # whose upper endpoint exceeds the selector; these differences telescope.
    atoms = sorted((x,w) for x,w in counts.items() if w)
    threshold = register(q.bit_length(),atoms[-1][0])
    end = 0
    for (x,w),(following,_) in zip(atoms,atoms[1:]):
        end += w
        constant = register(len(selector),end)
        below,next_wire = append_comparison(gates,selector,constant,next_wire)
        gates.extend(('CX',below,wire) for i,wire in enumerate(threshold) if (x^following) >> i & 1)
    bits = []
    for _ in range(4*q):
        word = register(len(threshold))
        gates.extend(('H',w) for w in word[:-1])  # uniform 0 through q-1
        bad,next_wire = append_comparison(gates,word,threshold,next_wire)
        gates.append(('X',bad))
        bits.append(bad)
    cut = len(gates)
    out = bits[0]
    for bit in bits[1:]:
        gates.append(('CCX',out,bit,next_wire))
        out = next_wire
        next_wire += 1
    return gates,out,bits,cut
