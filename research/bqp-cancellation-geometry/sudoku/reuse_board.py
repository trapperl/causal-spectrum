"""Relabelled whole-strip comparison and exact replay."""
import json
from pathlib import Path
import sys
from . import capacity, combined, overlap, reuse, weave


def crossed():
    return weave.layers(2)|{(i,13+(i+3)%13) for i in range(13)}


def run(replay=False):
    path = Path(__file__).with_name('reuse_board.json')
    saved = json.loads(path.read_text()) if replay else {}
    board = weave.board(26,crossed(),9)
    for seed in (471,714):
        data,correct = capacity.scramble(board,seed)
        if not replay:
            old,_ = combined.strip(*data,mode='counts')
            assert not old
            result,info = combined.strip(*data,mode='reuse')
            assert result==correct and info['method']=='reuse'
            saved[str(seed)] = info['proof']
            print('seed',seed,'old counts',len(old),'reuse',len(result),'of',len(correct),flush=True)
        eqs,_,_ = combined.compressed(*data)
        guard,model = next(overlap.guarded(eqs))
        x,cert = saved[str(seed)]
        assert x==guard and reuse.check(model,cert)
        assert len(cert[1])==2 and not reuse.check(model,[cert[0],cert[1][1:]])
        print('seed',seed,'two groups verified, incomplete cover rejected',flush=True)
    if not replay:
        data,_ = capacity.scramble(weave.board(26,crossed(),8),471)
        result,info = combined.strip(*data,mode='reuse')
        assert not result and not info['proof']
        print('eight requests, no false deduction')
        if '--save' in sys.argv:
            path.write_text(json.dumps(saved,separators=(',',':'))+'\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    run('--replay' in sys.argv)
