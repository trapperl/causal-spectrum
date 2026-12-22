"""General compiler regression, the archived promised input and a width obstruction."""
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, decision_polynomial, phase_polynomial, random_circuit, reference
from cancellation_geometry_v8 import stress
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v37_planner import elimination_order
from cancellation_geometry_v50 import bags
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v68 import solve


def compiler_checks():
    rng=Random(68001)
    controls=[([],0,0),([],5,32),([('TOFFOLI',5,3,7),('H',7)],7,40)]
    for n in range(3,8):
        for depth in range(1,25):
            controls.append((random_circuit(n,depth,rng),rng.randrange(n),rng.randrange(1<<n)))
    for circuit,out,initial in controls:
        order=[]
        annotated=decision_polynomial(circuit,out,initial,retirement_order=order)
        assert annotated==decision_polynomial(circuit,out,initial)
        assert sorted(order)==list(bitlist(annotated[1]))
        result=solve(circuit,out,initial)
        assert result.probability==reference(circuit,out,initial)[0]
        touched={q for gate in circuit for q in gate[1:]}|{out}
        assert result.width<=len(touched)+1
    order=[]
    assert phase_polynomial([],0,1,retirement_order=order)==(frozenset({1}),1,0)
    assert order==[1]
    emit('compiler',cases=len(controls),exact_matches=len(controls))


def replay():
    gates,out=stress()
    poly,live,_=decision_polynomial(gates,out)
    alternatives={'creation':list(bitlist(live)),
                  'min_fill':elimination_order(poly,live,max_width=live.bit_count())[0]}
    for label,order in alternatives.items():
        widths=[b.bit_count() for b in bags(poly,live,order)]
        emit('archive_forecast_only',order=label,width=max(widths),
             entry_bound=sum(1<<w for w in widths))
    for flip in (False,True):
        circuit=gates+([('X',out)] if flip else [])
        result=solve(circuit,out)
        assert result.probability==reference(circuit,out)[0]
        assert result.probability==Fraction(48929 if flip else 16607,65536)
        assert result.width==17 and result.entries<=result.entry_bound
        assert solve(circuit,out,max_width=16).probability is None
        emit('archived_stress',flip=flip,gates=len(circuit),**asdict(result))


def obstruction(n,flip):
    # Universal input gate list. Each H-Toffoli-H realizes one CCZ.
    gates=[('H',i) for i in range(n)]
    triples=list(combinations(range(n),3))
    for i,j,k in triples:
        gates.extend([('H',k),('CCX',i,j,k),('H',k)])
    gates.extend(('H',i) for i in range(n))
    gates.extend(('CX',i,0) for i in range(1,n))
    if flip:
        gates.append(('X',0))
    phase={sum(1<<i for i in triple) for triple in triples}
    assert not derivative(phase,(1<<n)-1)
    compiled,_,_=decision_polynomial(gates)
    assert phase<=compiled  # A complete graph survives on the initial path bits.
    result=solve(gates,max_width=12)
    assert result.width>=n
    if n<=10:
        assert result.probability==reference(gates)[0]==int(flip)
    else:
        assert result.probability is None
    emit('width_obstruction',wires=n,gates=len(gates),flip=flip,proved_p=int(flip),
         clique=n,statevector_checked=n<=10,**asdict(result))


if __name__=='__main__':
    compiler_checks()
    replay()
    for n in (6,10,14,22,30):
        for flip in (False,True):
            obstruction(n,flip)
