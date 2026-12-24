"""Independent, post-score inspection of 105. No training or prefix sharing."""
from itertools import product
import json
from pathlib import Path

import numpy as np

import scope_run
import scope_transfer as study


def _require(ok):
    if not ok:
        raise ValueError('Replay mismatch')


def enumerate_local(entry,stride,length):
    # Evaluate the entire local input space with a scalar graph decoder.
    # No dependency on the fitted graph evaluator or the reference simulator.
    dy,dx = stride
    offsets = range(-length,length+1)
    columns = [(6+k*dy)*13+6+k*dx for k in offsets]
    _require(all(node[0] in columns+[169] for node in entry['nodes']))
    wrong = 0
    for cells in product(range(3),repeat=len(columns)):
        query = dict(zip(columns,cells,strict=True))
        for direction in (0,1):
            query[169] = direction
            ref = entry['root']
            while ref>=3:
                address,*edges = entry['nodes'][ref-3]
                ref = edges[query[address]]
            left,center,right = cells[:length],cells[length],cells[length+1:]
            if not direction:
                left,right = right[::-1],left[::-1]
            expected = center
            if center==1 and not any(right):
                expected = 0
            if center==0 and left[0]==1 and not any(left[1:]):
                expected = 1
            wrong += ref!=expected
    return wrong


def replay_graph(entry,board):
    # Each row is a separate plan right from the start, including duplicate prefixes.
    frame = np.repeat(board,64,axis=0)
    for step in range(12):
        action = ((np.arange(64)>>(5-step//2))&1)[:,None,None]
        values = [np.uint8(x) for x in range(3)]
        inputs = {169:action}
        for address,a,b,c in entry['nodes']:
            if address not in inputs:
                y,x = divmod(address,13)
                inputs[address] = np.roll(frame,(6-y,6-x),axis=(1,2))
            symbol = inputs[address]
            values.append(np.where(symbol==2,values[c],np.where(symbol==1,values[b],values[a])))
        frame = np.broadcast_to(values[entry['root']],frame.shape)
    return frame


def independent_truth(board,stride,length):
    # Unroll each family of signed trajectories by examining destinations and
    # origins separately in the previous frame. No cached intermediate scores.
    frame = np.repeat(board,64,axis=0)
    dy,dx = stride
    actions = np.repeat(np.array(list(product((-1,1),repeat=6))),2,axis=1)
    for signs in actions.T:
        new = frame.copy()
        for sign in (-1,1):
            image = frame[signs==sign]
            def at(k):
                return np.roll(image,(-sign*dy*k,-sign*dx*k),axis=(1,2))
            leaving = image==1
            arriving = (image==0) & (at(-length)==1)
            for k in range(1,length):
                leaving &= at(k)==0
                arriving &= at(-k)==0
            leaving &= at(length)==0
            new[signs==sign] = np.where(leaving,0,np.where(arriving,1,image))
        frame = new
    return frame


def check(record):
    scope_run.audit(record,105,'transfer')
    r = record['result']
    totals = {k:np.zeros(5,dtype=np.int64) for k in (2,3)}
    for i,w in enumerate(r['worlds']):
        stride,_,_,board,tiles = study._draw(r['seed']+i)
        for length,case in zip((2,3),w['cases'],strict=True):
            model = case['graphs'][0]
            errors = enumerate_local(model,stride,length)
            pred = replay_graph(model,board)
            true = independent_truth(board,stride,length)
            def scores(x):
                def count(t):
                    y,z = divmod(t,8)
                    return (x[:,8*y:8*y+8,8*z:8*z+8]==1).sum((1,2))
                return np.column_stack([count(t)-count(p) for t,p in tiles.T])
            forecasts,observed = scores(pred),scores(true)
            decoded = study.plans._unpack(case['scores'])
            _require(np.array_equal(decoded[0],observed) and np.array_equal(decoded[1],forecasts))
            choice = forecasts.argmax(0)
            _require(choice.tolist()==case['choices'][0])
            best = observed.max(0)
            unique = (observed==best).sum(0)==1
            optimal = observed[choice,np.arange(8)]==best
            exact = int((pred==true).all((1,2)).sum())
            _require(exact==case['exact'][0])
            totals[length] += [int(errors==0),exact,optimal.sum(),unique.sum(),(unique&optimal).sum()]
    return {k:dict(zip(('exact_rules','exact_boards','optimal','unique','unique_optimal'),
                       v.tolist(),strict=True)) for k,v in totals.items()}


if __name__=='__main__':
    path = Path(__file__).resolve().parent.parent/'results/105-transfer/summary.json'
    print(json.dumps(check(json.loads(path.read_bytes())),indent=2))
