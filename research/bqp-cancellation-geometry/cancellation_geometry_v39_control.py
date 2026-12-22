"""A cubic phase whose unique valid translation needs a three-way term."""
from cancellation_geometry_v38 import compile_stream, discover, labels_of_weight, linear_support
from cancellation_geometry_v30_check import oracle


def test():
    d,h=7,7
    # u + sum w_i(v_i + p_i * previous), with p_i disjoint parities.
    # Sign reversal fixes u's shift to one, propagating p0, p0*p1, p0*p1*p2.
    phase={1}
    previous=1
    for i,outer in enumerate(((0,3,6),(1,4),(2,5))):
        v,w=1<<(1+i),1<<(4+i)
        phase.add(v|w)
        for j in outer:
            phase.add(w|previous|(1<<(d+j)))
        previous=v
    plan=compile_stream(phase,d+h,[1<<j for j in range(d)])
    terms=linear_support(plan)
    assert discover(plan,terms,h,0,2)[0] is None
    form,probes=discover(plan,terms,h,0,3)
    assert form is not None
    valid,gaps=oracle(phase,plan)
    monomials=[m for w in (1,2,3) for m in labels_of_weight(h,w)]
    base,coeff=form
    for a in range(1<<h):
        z=base
        for m,shift in zip(monomials,coeff):
            if a&m==m:
                z ^= shift
        assert gaps[a]==0 and valid[a]==1<<z
    print('PASS: genuinely cubic translation recovered; all 128 unique shifts checked by exhaustive inner truth tables;',probes,'discovery probes.')


if __name__=='__main__':
    test()
