"""Independent checks of backward evidence and exact output-marginal witnesses."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v8 import subassignments
from joint_pattern import conjunction_cut
from paired_disagreements import analyze as paired
from shared_value_messages import decide
import sys
from output_marginal_witness import laws, native_pattern, probability
from output_pattern_evidence import certificate, forced_fair, parity_mean, read_layers
from paired_disagreement_families import phase_return
from visible_wire_sums_checks import grid_phase


def direct_means():
    rng = Random(82)
    for _ in range(65):
        n = rng.randrange(2,7)
        phases = [{m for m in range(1,1 << n) if m.bit_count() <= 3 and rng.randrange(5)==0}
                  for _ in range(2)]
        h = [('H',q) for q in range(n)]
        gates = list(h)
        for phase in phases:
            for m in sorted(phase):
                qs = [i for i in range(n) if m >> i & 1]
                gates.extend([('H',qs[-1]),(('X','CX','CCX')[len(qs)-1],*qs),('H',qs[-1])])
            gates.extend(h)
        mask = rng.randrange(1,1 << n)
        observed = gates+[('CX',i,n) for i in range(n) if mask >> i & 1]
        p = reference(observed,n)[0]
        assert parity_mean(*phases,n,mask,1 << n) == 1-2*p
        required = list(range(n))
        parsed = read_layers(gates,required,False)
        assert parsed is not None and list(parsed[0]) == phases
    for _ in range(100):
        gates = []
        for _ in range(20):
            op = rng.choice(('H','CX','CCX','X'))
            gates.append((op,*rng.sample(range(5),{'H':1,'CX':2,'CCX':3,'X':1}[op])))
        for q in range(5):
            if forced_fair(gates,q,split_once=True):
                assert reference(gates,q)[0] == Fraction(1,2)


def onsite_readout(s,flip=False):
    n = 3*s*s
    g,out = phase_return(n,grid_phase(s),2,flip)
    cut = len(g)-(2*n-1)-int(flip)
    layer = []
    for i in range(0,n,3):
        layer += [('H',i+2),('CCX',i,i+1,i+2),('H',i+2)]
    layer.extend(('H',i) for i in range(n))
    return g[:cut]+layer+g[cut:],out


def onsite_bias(terms, n):
    # Independent two-step Fourier expansion of the last and middle derivatives.
    phase = frozenset(sum(1 << q for q in word) for word in terms)
    axes = (1 << n)-1
    answer = Fraction(0)
    for t,last_sign in ((0,1),(2,1),(4,1),(6,-1)):
        middle = derivative(phase,t) ^ {1}
        linear = sum(m for m in middle if m.bit_count()==1)
        quad_axes = 0
        for m in middle:
            if m.bit_count()==2:
                quad_axes |= m
        for v in subassignments(quad_axes):
            u = v ^ linear
            coeff = quadratic_gap(middle.symmetric_difference(bitlist(u)),axes)
            word = derivative(phase,u).symmetric_difference(bitlist(t))
            answer += Fraction(last_sign*coeff*quadratic_gap(word,axes)*(-1)**((u&t).bit_count()%2),
                               2 << (2*n))
    return answer


def nonlocal_pattern_check():
    phases = ([1,4,7,11,13],[4,5,6,7,8,12,13])
    n = 4
    h = [('H',q) for q in range(n)]
    gates = list(h)
    for phase in phases:
        for m in phase:
            qs = [i for i in range(n) if m >> i & 1]
            gates.extend([('H',qs[-1]),(('X','CX','CCX')[len(qs)-1],*qs),('H',qs[-1])])
        gates.extend(h)
    for q in (1,2):
        gates.append(('X',q))
    gates.extend([('CCX',0,1,4),('CCX',4,2,5),('CCX',5,3,6)])
    cert = certificate(gates,6,16)
    assert cert.method == 'measured pattern parity evidence'
    assert cert.lower == cert.upper == reference(gates,6)[0] == Fraction(1,4)


def gate_replay(k, high):
    q,total,dist = laws(k)
    weights = dist[0 if high else 1]
    g,out,bits,cut = native_pattern(k,high)
    selector_bits = total.bit_length()-1
    ends = []
    end = 0
    for x,w in sorted(weights.items()):
        if w:
            ends.append((end,end+w,x))
            end += w
    # A deterministic classical execution conditional on each H seed.
    for low,top,x in ends:
        for sample in {low,top-1}:
            for word in {0,q-1,min(q-1,x)}:
                state = set()
                h_index = 0
                for name,*qs in g:
                    target = qs[-1]
                    if name == 'H':
                        if h_index < selector_bits:
                            flag = sample >> h_index & 1
                        else:
                            flag = word >> ((h_index-selector_bits) % (q.bit_length()-1)) & 1
                        if flag:
                            state.add(target)
                        h_index += 1
                    elif all(c in state for c in qs[:-1]):
                        state.symmetric_difference_update((target,))
                assert all((b in state) == (word >= x) for b in bits)
                assert (out in state) == (word >= x)
    assert len(g)-cut == 4*q-1


def witness_checks():
    for k in (1,2,3,6,12,24):
        q,total,(yes,no) = laws(k)
        assert sum(yes.values()) == sum(no.values()) == total
        for j in range(k+1):
            assert sum(w*x**j for x,w in yes.items()) == sum(w*x**j for x,w in no.items())
        p_hi = Fraction(yes[0],total)
        assert p_hi >= Fraction(63,64)*Fraction(63,67)
        assert p_hi*Fraction(20,27) > Fraction(2,3)
        assert 0 not in no and Fraction(7,27)+Fraction(1,50) < Fraction(1,3)
        if k <= 3:
            assert probability(yes,total,q,4*q) > Fraction(2,3)
            assert probability(no,total,q,4*q) < Fraction(1,50)
    for high in (False,True):
        gate_replay(1,high)
    for s,d in ((6,2),(8,3),(12,5)):
        for flip in (False,True):
            g,out = phase_return(3*s*s,grid_phase(s),d,flip)
            cert = certificate(g,out,4)
            assert (cert.lower,cert.upper) == ((Fraction(1,2),1) if flip else (0,Fraction(1,2)))
    for sites in (1,2,3):
        terms = [(3*i,3*i+1,3*i+2) for i in range(sites)]
        terms += [(3*i+k,3*(i+1)+k) for i in range(sites-1) for k in range(3)]
        n = 3*sites
        g,_ = phase_return(n,terms,2)
        data = g[:-(2*n-1)]
        for i in range(0,n,3):
            data += [('H',i+2),('CCX',i,i+1,i+2),('H',i+2)]
        data += [('H',i) for i in range(n)]
        assert onsite_bias(terms,n) == 1-2*reference(data,0)[0]
    for s in (3,6):
        g,out = onsite_readout(s)
        prefix,req,flip = conjunction_cut(g,out)
        assert read_layers(prefix,req,flip) is None
        assert not any(forced_fair(prefix,q) for q in req)
        assert forced_fair(prefix,req[0],split_once=True) == (s == 6)
        expected = Fraction(1,128) if s == 3 else 0
        assert onsite_bias(grid_phase(s),3*s*s) == expected
    if '--portfolio' in sys.argv:
        for flip in (False,True):
            g,out = onsite_readout(6,flip)
            result = decide(g,out)
            assert (result.lower,result.upper) == ((Fraction(1,2),1) if flip else (0,Fraction(1,2)))
            separate = paired(g,out).certificate
            assert (separate.lower,separate.upper) == (0,1)
            print(f'{len(g)}-gate three-layer circuit: {result.label}, paired pass unresolved', flush=True)
    print('Backward support, exact parity moments, native AND witnesses and depth-scaling grids verified.')


if __name__ == '__main__':
    direct_means()
    nonlocal_pattern_check()
    witness_checks()
