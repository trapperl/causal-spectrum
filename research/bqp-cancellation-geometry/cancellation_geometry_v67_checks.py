"""Audit the universal observable compiler, its scaling, and existing inputs."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import decision_polynomial, random_circuit, reference
from cancellation_geometry_v8 import stress
from cancellation_geometry_v24 import value
from cancellation_geometry_v28_cases import RECIPES
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v67 import decide


def classify(p):
    return 'NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'GAP'


def small_checks():
    rng=Random(67001)
    labels=Counter()
    checked=0
    for n in range(3,7):
        for depth in range(1,19):
            gates=random_circuit(n,depth,rng)
            out,initial=rng.randrange(n),rng.randrange(1<<n)
            p=reference(gates,out,initial)[0]
            label,(lo,hi),_,_=decide(gates,out,initial)
            assert lo<=p<=hi
            if label!='UNRESOLVED' and classify(p)!='GAP':
                assert label==classify(p)
            labels[label]+=1
            f,v,h=decision_polynomial(gates,out,initial)
            if v.bit_count()<=16:
                count=sum(1-2*value(f,x) for x in range(1<<v.bit_count()))
                assert Fraction(count,1<<(h//2))==1-2*p
                checked+=1
    emit('compiler_controls',circuits=72,direct_counts=checked,decisions=labels)


def archived():
    for n,depth,seed,extended in RECIPES:
        gates=[('H',i) for i in range(n)]+random_circuit(n,depth,Random(seed))
        if extended:
            gates+=[('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            out=n+3
        else:
            gates.append(('CCX',3,n-2,n))
            out=n
        for flip in (False,True):
            circuit=gates+([('X',out)] if flip else [])
            p=reference(circuit,out)[0]
            assert not list(phase_blocks(circuit,out))
            label,(lo,hi),info,nodes=decide(circuit,out)
            assert lo<=p<=hi and classify(p) in ('YES','NO')
            assert label in (classify(p),'UNRESOLVED')
            emit('archive',seed=seed,gates=len(circuit),output=out,flip=flip,reference=p,
                 interval=[lo,hi],decision=label,branch_nodes=nodes,**asdict(info))


def normalization():
    # HX has eighth power identity. The original decision stays deterministic.
    for repetitions in (1,4,16):
        for flip in (False,True):
            gates=[('H',0),('X',0)]*(8*repetitions)+([('X',0)] if flip else [])
            p=reference(gates)[0]
            label,interval,info,_=decide(gates)
            assert p==int(flip) and interval==(p,p) and label==classify(p)
            exponent=info.path_bits-info.hadamards//2
            bias=Fraction(1-2*p,1<<exponent)
            emit('scale_control',repetitions=repetitions,flip=flip,p=p,
                 uniform_bias=bias,excess=exponent)


if __name__=='__main__':
    small_checks()
    normalization()
    archived()
    gates,out=stress()
    label,interval,info,nodes=decide(gates,out)
    truth=reference(gates,out)[0]
    assert truth==Fraction(16607,65536) and label=='UNRESOLVED'
    assert interval==(0,1) and info.blocks==(116,) and info.bias_multiplier==1<<50
    emit('archived_stress',seed=2027,gates=len(gates),output=out,reference=truth,
         decision=label,interval=interval,branch_nodes=nodes,**asdict(info))
