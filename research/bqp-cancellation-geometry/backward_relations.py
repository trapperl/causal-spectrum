"""Exact backward measurement on a certified prefix subspace, with a Clifford frame.
Requires bqp_experiment_v5.py from research/bqp-cancellation-geometry.
"""
from collections import defaultdict, deque
from fractions import Fraction
from bqp_experiment_v5 import normalize, prefix_symmetries, known_value, parity


def bits(m):
    while m:
        yield (m & -m).bit_length()-1
        m &= m-1


def solve_binary(equations):
    rows = {}
    for r, b in equations:
        while r:
            j = r.bit_length()-1
            if j not in rows:
                rows[j] = (r, b)
                break
            s, c = rows[j]
            r, b = r ^ s, b ^ c
        else:
            if b:
                return None
    sol = 0
    for j in sorted(rows):
        r, b = rows[j]
        sol |= (b ^ parity(r & sol)) << j
    return sol


def translation(v):
    """All possible nonzero X shifts, with the Z phase found by elimination."""
    a = next(iter(v))
    for b in v:
        x = a ^ b
        if not x or abs(v[a]) != abs(v[b]):
            continue
        equations = []
        for u, amp in v.items():
            other = v.get(u ^ x, 0)
            if abs(amp) != abs(other):
                break
            equations.append((u ^ a, int((other == amp) != (v[b] == v[a]))))
        else:
            z = solve_binary(equations)
            if z is not None:
                assert parity(x & z) == 0
                return x, z, int(v[b] != v[a]) ^ parity(a & z)
    return None


def pull(frame, x, z, sign):
    """Conjugate a real signed Pauli into the frame. All elementary gates self-invert."""
    for g in reversed(frame):
        name, i = g[:2]
        a = 1 << i
        if name == 'H':
            if (x & z) & a:
                sign = -sign
            if (x ^ z) & a:
                x ^= a
                z ^= a
        elif name == 'Z':
            if x & a:
                sign = -sign
        elif name == 'X':
            if z & a:
                sign = -sign
        elif name == 'CX':
            b = 1 << g[2]
            if x & a:
                x ^= b
            if z & b:
                z ^= a
        elif name == 'CZ':
            b = 1 << g[2]
            if x & a:
                z ^= b
            if x & b:
                z ^= a
            if x & a and x & b:
                sign = -sign
        else:
            raise ValueError(g)
    return x,z,sign


def frame_sign(frame, n, label):
    """Sign of <0|frame|label> when the frame sends label to +/-|0>.
    A real Clifford path sum has affine wires and a quadratic sign polynomial.
    Since every other output vanishes, summing over all outputs gives this sign.
    """
    wires = [(label >> i) & 1 for i in range(n)]
    linear, adj = 0, [0]
    def add_product(a, b):
        nonlocal linear
        linear ^= (a & b) ^ (b if a & 1 else 0) ^ (a if b & 1 else 0)
        for j in bits(a & ~1):
            adj[j] ^= b & ~1
        for j in bits(b & ~1):
            adj[j] ^= a & ~1
    for g in frame:
        name, i = g[:2]
        if name == 'H':
            new = 1 << len(adj)
            adj.append(0)
            add_product(wires[i], new)
            wires[i] = new
        elif name == 'X':
            wires[i] ^= 1
        elif name == 'Z':
            linear ^= wires[i]
        elif name == 'CX':
            wires[g[2]] ^= wires[i]
        elif name == 'CZ':
            add_product(wires[i], wires[g[2]])
        else:
            raise ValueError(g)
    # Sum (-1)^(uv + uA + vB) over u,v to get 2(-1)^(AB).
    for i in range(1, len(adj)):
        if adj[i]:
            j = next(bits(adj[i]))
            mask = (1 << i) | (1 << j)
            a = (adj[i] & ~mask) | ((linear >> i) & 1)
            b = (adj[j] & ~mask) | ((linear >> j) & 1)
            for k in bits(adj[i]):
                adj[k] ^= 1 << i
            for k in bits(adj[j]):
                adj[k] ^= 1 << j
            adj[i] = adj[j] = 0
            linear &= ~mask
            add_product(a, b)
    assert linear in (0,1)
    return 1-2*linear


class Relation:
    def __init__(self, n, output):
        # Column-stacked Z_out = sqrt(2)^n times a signed Bell product.
        self.frame = deque([('H',i) for i in range(n)] +
                           [('CX',i,i+n) for i in range(n)] + [('Z',output)])
        self.v = {0:1}
        self.exponent = -n
        self.peak = 1

    def apply(self, terms, denominator):
        dest = defaultdict(int)
        for x,z,s in terms:
            u,w,t = pull(self.frame, x,z,s)
            for b,amplitude in self.v.items():
                dest[b ^ u] += (-t if parity(b & w) else t)*amplitude
        self.v = {b:a for b,a in dest.items() if a}
        self.peak = max(self.peak, len(self.v))
        self.exponent += 2*denominator
        self.compress()

    def compress(self):
        while self.v:
            p = translation(self.v)
            if p is None:
                break
            x,z,negative = p
            i = next(bits(x))
            a = 1 << i
            # Fanout changes the translation to X_i; CZ and Z clear its sign.
            # The CX and phase gates are identity on the i=0 half.
            change = [('CX',i,j) for j in bits(x ^ a)]
            change += [('CZ',i,j) for j in bits(z & ~a)]
            if negative:
                change.append(('Z',i))
            change.append(('H',i))
            self.frame.extendleft(change)
            self.v = {b:amp for b,amp in self.v.items() if not b & a}
            self.exponent -= 1

    def project(self, row, shift):
        x,z,s = row
        self.apply([(0,0,1),(x << shift,z << shift,s)],1)

    def toffoli(self,a,b,t):
        # I + (X_t-I)(I-Z_a)(I-Z_b)/4
        terms = [(0,0,4)]
        for z,sign in [(0,1),(1<<a,-1),(1<<b,-1),((1<<a)|(1<<b),1)]:
            terms += [(1<<t,z,sign),(0,z,-sign)]
        self.apply(terms,2)


def effective(gate, basis, n):
    op,*qs = gate
    if op != 'CCX':
        return gate
    controls = [known_value(0, 1<<i, basis,n) for i in qs[:-1]]
    if 1 in controls or known_value(1<<qs[-1],0,basis,n) == 1:
        return None
    active = [q for q,v in zip(qs[:-1],controls) if v != -1]
    return (('X','CX','CCX')[len(active)],*active,qs[-1])


def evaluate(circuit, output, cap=64):
    """All-zero input. Returns exact p or None on budget exhaustion and diagnostics."""
    gates = normalize(circuit,output,0)
    sites = sorted({output} | {q for g in gates for q in g[1:]})
    pos = {q:i for i,q in enumerate(sites)}
    gates = [(g[0],*(pos[q] for q in g[1:])) for g in gates]
    out = pos[output]
    history,n,_ = prefix_symmetries(gates,out,0)
    r = Relation(n,out)
    widths = []
    def stats():
        return dict(peak_cut=max(widths,default=1), peak_temp=r.peak,
                    cuts=len(widths), frame=len(r.frame))
    def project_cut(i):
        for _,row in history[i]:
            for shift in [0,n]:
                r.project(row,shift)
                if not r.v:
                    return
    project_cut(len(gates))
    widths.append(len(r.v))
    for i in range(len(gates)-1,-1,-1):
        if not r.v:
            return Fraction(1,2),stats()
        g = effective(gates[i], history[i],n)
        if g is not None:
            for shift in [0,n]:
                qs = [j+shift for j in g[1:]]
                if g[0] == 'CCX':
                    r.toffoli(*qs)
                else:
                    r.frame.append((g[0],*qs))
        if len(history[i]) > len(history[i+1]):
            project_cut(i)
        widths.append(len(r.v))
        if widths[-1] > cap:
            return None, stats()
    if not r.v:
        return Fraction(1,2),stats()
    assert len(r.v) == 1 and r.exponent % 2 == 0
    b,amp = next(iter(r.v.items()))
    mean = frame_sign(r.frame, 2*n, b)*amp*Fraction(2)**(-r.exponent//2)
    return (1-mean)/2,stats()


def dependency_order(circuit, output):
    """Depth first traversal of the per-wire precedence graph, starting at readout.
    Keep even disconnected gates and preserve the gate order on every wire.
    """
    gates = normalize(circuit, output, 0)
    prev, deps = {}, []
    for j, g in enumerate(gates):
        deps.append(list(dict.fromkeys(prev[q] for q in reversed(g[1:]) if q in prev)))
        for q in g[1:]:
            prev[q] = j
    todo = list(range(len(gates)))
    if output in prev:
        todo.append(prev[output])
    done, ordered = set(), []
    while todo:
        i = todo.pop()
        if i in done:
            continue
        pending = [j for j in deps[i] if j not in done]
        if pending:
            todo.append(i)
            todo.extend(reversed(pending))
        else:
            ordered.append(gates[i])
            done.add(i)
    return ordered


def classical_relation(circuit, output, degree=3):
    """Alternative for H on fresh inputs and reversible gates. Try <=2 fair bits
    whose conditioning makes the output affine. Return (probability, peak, split).
    """
    from itertools import combinations, product
    from bqp_experiment_v5 import substitute
    gates = normalize(circuit,output,0)
    sites = sorted({output} | {q for g in gates for q in g[1:]})
    pos = {q:1 << j for j,q in enumerate(sites)}
    seen, fair = set(), []
    for op,*qs in gates:
        if op == 'H':
            if qs[0] in seen:
                return None,0,()
            fair.append(qs[0])
        seen.update(qs)
    form = frozenset({pos[output]})
    peak = 1
    for op,*qs in reversed(gates):
        if op == 'H':
            continue
        t = pos[qs[-1]]
        controls = sum(pos[j] for j in qs[:-1])
        form = substitute(form,t,{t,controls})
        peak = max(peak,len(form))
        if any(m.bit_count()>degree for m in form):
            return None,peak,()
    free = sum(pos[i] for i in fair)
    form = {m for m in form if not (m & ~free)}
    for size in range(3):
        for split in combinations(fair,size):
            total = Fraction()
            for values in product((0,1), repeat=size):
                leaf = form
                for q,v in zip(split,values):
                    leaf = substitute(leaf,pos[q],{0} if v else set())
                if any(m.bit_count()>1 for m in leaf):
                    break
                total += Fraction(1,2) if any(leaf) else int(0 in leaf)
            else:
                return total/(1<<size),peak,split
    return None,peak,()
