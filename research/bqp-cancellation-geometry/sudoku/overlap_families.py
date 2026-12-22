"""Discover and replay certificates on relabelled Sudoku strips."""
import json
from pathlib import Path
import sys

from . import capacity, combined, overlap, weave


def cases():
    yield 'thirteen',13,weave.circular(13,(1,5)),5,'conditional'
    yield 'seventeen',17,weave.circular(17),7,'shortest'
    yield 'layers',26,weave.layers(2),9,'parts'
    yield 'bridge',24,weave.mixed(),10,'weighted'


def check(data,proof,kind,n):
    eqs,_,_ = combined.compressed(*data)
    guard,model = next(overlap.guarded(eqs))
    x,c = proof
    assert len(model.weight)==n and x==guard and c[0]==kind
    assert overlap.check(model,c)
    if kind=='parts':
        assert not overlap.check(model,[kind,c[1][:-1]])
        assert len(c[1])==2 and all(q[0]=='conditional' for q in c[1])
        return 'region sizes',[len(q[1]) for q in c[1]]
    if kind=='conditional':
        assert not overlap.check(model,[kind,c[1][:-1]])
        return 'cases',len(c[1])
    if kind=='shortest':
        assert not overlap.check(model,[kind,c[1],c[2]+1,c[3]])
        assert c[1:]==[5,34,[10]*17]
        return 'length, count, multiplicity',(c[1],c[2],c[3][0])
    assert not overlap.direct(model)
    assert not overlap.check(model,[kind,2*c[1],c[2]])
    lengths = sorted({len(vs) for _,k,vs in c[2] if k=='odd'})
    return 'terms, odd lengths',(len(c[2]),lengths)


def run():
    saved = {}
    for name,n,edges,p,kind in cases():
        board = weave.board(n,edges,p)
        for seed in (471,714):
            data,answer = capacity.scramble(board,seed)
            if seed==471 and n<=17:
                for mode in (('before','overlap') if n==13 else ('before',)):
                    result,info = combined.strip(*data,mode=mode)
                    assert not result and not info['proof']
                    print(name,seed,mode,0,'of',len(answer),flush=True)
            if seed==471 and kind=='parts':
                result,info = combined.strip(*data,mode='conditional')
                assert not result and not info['proof']
                print(name,seed,'conditional',0,'of',len(answer),flush=True)
            mode = 'counts' if seed==714 or kind=='parts' else 'combined'
            if kind=='weighted':
                mode = 'conditional'
            result,info = combined.strip(*data,mode=mode)
            assert result==answer and info['method']=='overlap' and not info['linear']
            details = check(data,info['proof'],kind,n)
            print(name,seed,mode,len(result),'of',len(answer),kind,*details,flush=True)
            if seed==471:
                saved[name] = info['proof']
        if n<=17:
            data,_ = capacity.scramble(weave.board(n,edges,p-1),471)
            result,info = combined.strip(*data,mode='conditional')
            assert not result and not info['proof']
            print(name,'feasible control',p-1,'no moves',flush=True)
    return saved


def replay(saved):
    for name,n,edges,p,kind in cases():
        data,_ = capacity.scramble(weave.board(n,edges,p),471)
        print(name,'verified, tamper rejected',*check(data,saved[name],kind,n),flush=True)


def counts():
    for name,n,edges,p,kind in cases():
        data,answer = capacity.scramble(weave.board(n,edges,p),471)
        result,info = combined.strip(*data,mode='counts')
        assert result==answer and info['method']=='overlap'
        cert = info['proof'][1]
        if kind=='weighted':
            assert cert[0]=='peel' and cert[2]==9
            assert [(g,b) for g,_,_,b in cert[1]]==[(5,6),(7,3)]
        else:
            assert cert[0]==kind
        print(name,'counts only',cert[0],len(result),'of',len(answer),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    path = Path(__file__).with_name('overlap_certificates.json')
    if sys.argv[1:]==['--counts']:
        counts()
    elif sys.argv[1:]==['--replay']:
        replay(json.loads(path.read_text()))
    else:
        saved = run()
        if sys.argv[1:]==['--save']:
            path.write_text(json.dumps(saved,separators=(',',':'))+'\n')
