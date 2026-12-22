"""Frozen gate-list benchmark. The reference runs only after each decision."""
import hashlib
import json
import multiprocessing
from collections import Counter
from fractions import Fraction
from random import Random
from time import monotonic

import numpy as np

from bqp_experiment_v5 import random_circuit, reference
from cancellation_geometry_v70 import decide


WIDTHS=(6,10,14,18)
TRIALS=12
SECONDS=4


def cases():
    for n in WIDTHS:
        for kind in ('data','flag'):
            for j in range(TRIALS):
                key=f'cg70-blind-v1/{n}/{kind}/{j}'
                seed=int.from_bytes(hashlib.sha256(key.encode()).digest(),'big')
                rng=Random(seed)
                initial=rng.randrange(1<<n)
                prep=(0,n//2,n)[j%3]
                gates=[('H',q) for q in rng.sample(range(n),prep)]
                gates+=random_circuit(n,12*n,rng)
                if kind=='flag':
                    output=n
                    gates.append(('CCX',*rng.sample(range(n),2),output))
                else:
                    output=rng.randrange(n)
                if j%2:
                    gates.append(('X',output))
                yield key,n,kind,gates,output,initial


def integer_state(gates,output,initial):
    """Direct integer amplitudes, gate by gate. No decision-engine calls."""
    n=1+max([output,initial.bit_length()-1]+[q for g in gates for q in g[1:]])
    state=np.zeros((2,)*n,dtype=np.int64)
    state.flat[initial]=1
    h=0
    for name,*wires in gates:
        low=[slice(None)]*n
        for control in wires[:-1]:
            low[n-1-control]=1
        low[n-1-wires[-1]]=0
        high=low.copy()
        high[n-1-wires[-1]]=1
        low,high=tuple(low),tuple(high)
        if name=='H':
            h+=1
            if h==125:
                state=state.astype(object)
            a=state[low].copy()
            b=state[high].copy()
            state[low]=a+b
            state[high]=a-b
        else:
            state[low],state[high]=state[high].copy(),state[low].copy()
    return state,h


def truth(gates,output,initial):
    state,h=integer_state(gates,output,initial)
    n=state.ndim
    sl=[slice(None)]*n
    sl[n-1-output]=1
    amplitudes,counts=np.unique(state[tuple(sl)],return_counts=True)
    numerator=sum(int(v)**2*int(c) for v,c in zip(amplitudes,counts))
    return Fraction(numerator,1<<h)


def worker(send,gates,output,initial):
    try:
        ans=decide(gates,output,initial)
        send.send((ans.label,ans.method,ans.lower,ans.upper))
    except Exception as exc:
        send.send(('ERROR',repr(exc),Fraction(0),Fraction(1)))
    finally:
        send.close()


def timed(gates,output,initial):
    ctx=multiprocessing.get_context('fork')
    recv,send=ctx.Pipe(duplex=False)
    process=ctx.Process(target=worker,args=(send,gates,output,initial))
    start=monotonic()
    process.start()
    send.close()
    try:
        if recv.poll(max(0,SECONDS-(monotonic()-start))):
            try:
                result=recv.recv()
            except EOFError:
                result=('ERROR','worker exited',Fraction(0),Fraction(1))
        else:
            result=('TIMEOUT','wall clock',Fraction(0),Fraction(1))
    finally:
        if process.is_alive():
            process.kill()
        process.join()
        recv.close()
    return (*result,round(monotonic()-start,4))


def run():
    totals=Counter()
    for key,n,kind,gates,output,initial in cases():
        label,method,lo,hi,seconds=timed(gates,output,initial)
        p=truth(gates,output,initial)
        if n<=10:
            assert p==reference(gates,output,initial)[0]
        actual='NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'GAP'
        valid=lo<=p<=hi
        totals['outside_interval']+=not valid
        totals['wrong_promised']+=actual!='GAP' and label in ('YES','NO','GAP') and label!=actual
        print(json.dumps(dict(key=key,data_wires=n,readout=kind,gates=len(gates),
                              truth=p,actual=actual,label=label,route=method,interval=[lo,hi],
                              interval_valid=valid,solver_seconds=seconds),default=str),flush=True)
    assert not any(totals.values()), totals


if __name__=='__main__':
    run()
