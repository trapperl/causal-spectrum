"""Paired 32-move benchmark and independent execution replay. Linux, CPU only."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from math import ceil, comb
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import spectrum_demo as demo
from duel_worker import encode, decode, RESULTS
from duel_train import STARTS

ROOTS = dict(pilot=32640100, previous=42852000, fresh=61370400)
N = 32
LIMIT = 2_500_000_000
ARMS = ('basic','spectrum','transformer_1','transformer_2','transformer_3')


def scenario(seed):
    # Only this parent constructs the map or the sequence defining the target.
    actual = demo._layout(seed,3)
    start, witness = demo._challenge(seed,20)
    goal = demo._replay(actual,start,witness)[-1]
    inputs = []
    for bit in range(2):
        for phase in range(4):
            board = np.indices(start.shape)[1-bit]%4 == phase
            inputs.extend([board,demo._replay(actual,board,(bit,))[0]])
    return actual,start,goal,encode(inputs+[start,goal])


def execute(answer, actual, start, goal):
    word = answer['commands']
    if len(word)!=32 or set(word)-set('01'):
        raise ValueError('Invalid commands')
    path = demo._replay(actual,start,map(int,word))
    prediction = decode(answer['forecast'])
    if prediction.shape != path.shape:
        raise ValueError('Expected a complete prediction')
    return dict(commands=word, wrong=int((prediction!=path).sum()),
                distance=int((path[-1]!=goal).sum()), expanded=answer['expanded'],
                cpu_ns=answer['cpu_ns'], forecast_sha256=sha256(prediction.tobytes()).hexdigest())


def accept(reply, budget=LIMIT):
    if reply['final']['cpu_ns'] <= budget:
        return 'final'
    if reply['first']['cpu_ns'] <= budget:
        return 'first'
    return None


def worker(stack, arm):
    cmd = [sys.executable, str(Path(__file__).with_name('duel_worker.py'))]
    if arm.startswith('transformer'):
        cmd.extend(['transformer',str(STARTS[int(arm[-1])-1])])
    else:
        cmd.append(arm)
    stamp = perf_counter_ns()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    proc = stack.enter_context(subprocess.Popen(cmd,env=env,text=True,
                                               stdin=subprocess.PIPE,stdout=subprocess.PIPE))
    init = json.loads(proc.stdout.readline())
    init['cold_wall_ns'] = perf_counter_ns()-stamp
    return proc,init


def machine():
    lines = Path('/proc/cpuinfo').read_text().splitlines()
    return dict(cpu=next(l.split(':',1)[-1].strip() for l in lines if l.startswith('model name')),
                linux=platform.release(), python=platform.python_version(), numpy=np.__version__,
                threads=1,cpu_ns=LIMIT,train_starts=STARTS)


def run(split):
    rows = []
    with ExitStack() as stack:
        runners = {arm:worker(stack,arm) for arm in ARMS}
        for i in range(4 if split=='pilot' else N):
            seed = ROOTS[split]+i
            actual,start,goal,packet = scenario(seed)
            row = dict(seed=seed, public_sha256=sha256(packet.encode()).hexdigest(),arms={})
            rotation = i%len(ARMS)
            for arm in ARMS[rotation:]+ARMS[:rotation]:
                proc,_ = runners[arm]
                clock = perf_counter_ns()
                proc.stdin.write(packet+'\n')
                proc.stdin.flush()
                result = json.loads(proc.stdout.readline())
                result['wall_ns'] = perf_counter_ns()-clock
                for key in ('first','final'):
                    result[key] = execute(result[key],actual,start,goal)
                row['arms'][arm] = result
            if len({r['first']['commands'] for r in row['arms'].values()})!=1:
                raise RuntimeError('First search changed between arms')
            rows.append(row)
            print(seed, [(name,r['final']['distance'],round(r['final']['cpu_ns']/1e9,2))
                         for name,r in row['arms'].items()],flush=True)
    return dict(split=split,hardware=machine(),init={k:v[1] for k,v in runners.items()},rows=rows)


def summarize(record,budget=LIMIT):
    report,success = {},{}
    for arm in ARMS:
        replies = [r['arms'][arm] for r in record['rows']]
        accepted = [r.get(accept(r,budget)) for r in replies]
        plans = [p for p in accepted if p]
        hits = [p is not None and p['distance']==0 for p in accepted]
        success[arm] = hits
        cpu = [r['final']['cpu_ns']/1e6 for r in replies]
        wall = [r['wall_ns']/1e6 for r in replies]
        def times(x):
            return dict(total_ms=sum(x),median_ms=median(x),p95_ms=sorted(x)[ceil(.95*len(x))-1])
        report[arm] = dict(exact=sum(hits), uncut_exact=sum(r['final']['distance']==0 for r in replies),
            exact_forecasts=sum(p['wrong']==0 for p in plans), wrong_cells=sum(p['wrong'] for p in plans),
            endpoint_errors=sum(p['distance'] for p in plans),fallback=sum(accept(r,budget)=='first' for r in replies),
            missing=len(replies)-len(plans), cpu=times(cpu),wall=times(wall),
            goals_per_cpu_second=1000*sum(hits)/sum(cpu),peak_kib=max(r['peak_kib'] for r in replies),
            memory_bytes=max(r['memory_bytes'] for r in replies),calls=sum(r['calls'] for r in replies),
            candidates=sum(r['candidates'] for r in replies),
            before_repair=sum(r['work'].get('before_repair',r['final']['distance'])==0 for r in replies))
    for arm in ARMS:
        x,y = success['spectrum'],success[arm]
        left = sum(a and not b for a,b in zip(x,y))
        right = sum(b and not a for a,b in zip(x,y))
        n = left+right
        p = min(1., 2*sum(comb(n,i) for i in range(min(left,right)+1))/2**n)
        report[arm]['paired'] = dict(spectrum_only=left,other_only=right,both=sum(x)-left,
                                    neither=len(x)-sum(x)-right,p=p)
    return report


def replay(record):
    def bits(board):
        return ''.join(map(str,board.astype('u1').ravel()))
    frames = []
    for i,row in enumerate(record['rows']):
        if row['seed']!=ROOTS[record['split']]+i or set(row['arms'])!=set(ARMS):
            raise ValueError('Unexpected case or competitor')
        actual,start,goal,packet = scenario(row['seed'])
        if sha256(packet.encode()).hexdigest()!=row['public_sha256']:
            raise ValueError('Unexpected measured data')
        arms = {}
        for name,reply in row['arms'].items():
            key = accept(reply)
            arms[name] = dict(ms=reply['final']['cpu_ns']/1e6,late=key is None,fallback=key=='first')
            for kind in ('first','final'):
                plan = reply[kind]
                path = demo._replay(actual,start,map(int,plan['commands']))
                if len(path)!=32 or (goal!=path[-1]).sum()!=plan['distance']:
                    raise ValueError('Execution mismatch')
                if plan['wrong']==0 and sha256(path.tobytes()).hexdigest()!=plan['forecast_sha256']:
                    raise ValueError('Forecast mismatch')
                if kind==key:
                    arms[name].update(commands=plan['commands'],frames=[bits(b) for b in path])
        frames.append(dict(seed=row['seed'],start=bits(start),goal=bits(goal),arms=arms))
    if len(frames)!=(4 if record['split']=='pilot' else N):
        raise ValueError('Incomplete record')
    return frames


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=ROOTS)
    parser.add_argument('--score',type=Path,help='New results file, refuses to overwrite')
    parser.add_argument('--html',type=Path,help='Build from the saved decisions')
    args = parser.parse_args()
    if args.score:
        with args.score.open('x') as f:
            result = run(args.split)
            json.dump(result,f,indent=2)
            f.write('\n')
    else:
        result = json.loads((RESULTS/(args.split+'.json')).read_text())
    records = replay(result)
    print(json.dumps(summarize(result),indent=2))
    if args.html:
        import duel_replay
        duel_replay.build(records,args.html,starts=STARTS)
