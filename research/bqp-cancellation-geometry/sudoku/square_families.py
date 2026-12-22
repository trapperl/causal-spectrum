"""Run the constructed comparisons and store two replayable integer certificates."""
import json
from pathlib import Path
import sys

from . import capacity, combined, rings, rounding, squares


def run():
    saved = {}
    for h in (4,8,16):
        data,correct = capacity.scramble(capacity.puzzle(h,chain=True)[0],471)
        for mode in ('capacity','raw'):
            result,report = combined.strip(*data,mode=mode)
            assert result==correct and report['linear']==0
            print('chain',h,mode,report['method'],len(result),report.get('search',{}),flush=True)
        if h==16:
            saved['chain'] = report['proof']
    for k,p in ((2,5),(3,7),(4,10),(5,11)):
        data,correct = capacity.scramble(rings.puzzle(k,p),471)
        for mode in (('capacity','raw','joined','combined') if k<5 else ('capacity','combined')):
            result,report = combined.strip(*data,mode=mode)
            assert not report['linear']
            assert not result or result==correct
            if mode=='capacity':
                assert not result
            if mode=='combined':
                assert result==correct and report['method']=='local'
                x,demand,t,proofs = report['proof']
                assert (demand,t,len(proofs))==(p,3,k)
            print('cycles',k,p,mode,report['method'],len(result),'of',len(correct),
                  report.get('search',{}),flush=True)
        if k==5:
            saved['cycles'] = report['proof']
    # Equal demand and true capacity. Both switch states extend to solutions.
    data,_ = capacity.scramble(rings.puzzle(2,4),471)
    result,report = combined.strip(*data)
    assert not result and not report['proof']
    print('balanced cycles 2 4 no false deduction')
    return saved


def replay(saved):
    # No numerical solver is required here. Derive the systems from the two boards.
    data,_ = capacity.scramble(capacity.puzzle(16,chain=True)[0],471)
    eqs,_,_ = combined.compressed(*data)
    pin,w = saved['chain']
    assert pin==-squares.priorities(eqs)[0]
    assert squares.verify(eqs,pin,w)
    assert not squares.verify(eqs,pin,[0]*len(w))
    print('chain exact replay, weights',len(w))
    data,_ = capacity.scramble(rings.puzzle(5,11),471)
    eqs,_,_ = combined.compressed(*data)
    cert = saved['cycles']
    assert rounding.verify_cut(eqs,cert)
    x,k,t,proofs = cert
    assert not rounding.verify_cut(eqs,(x,k,t,proofs[:-1]))
    assert not rounding.verify_cut(eqs,(x,k,t,[[0]*len(proofs[0])]+proofs[1:]))
    print('cycles exact replay, weights',[len(w) for w in proofs])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    path = Path(__file__).with_name('square_certificates.json')
    if sys.argv[1:]==['--replay']:
        replay(json.loads(path.read_text()))
    else:
        data = run()
        replay(data)
        if sys.argv[1:]==['--save']:
            path.write_text(json.dumps(data,separators=(',',':'))+'\n')
