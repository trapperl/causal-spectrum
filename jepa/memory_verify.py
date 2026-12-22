"""Audit the learner's inputs, the persistent run, and all primary replays."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from .active_experiment import FAMILIES, digest, streams
from .active_policy import Controller, THRESHOLD, play
from .active_revisit import SENSORS
from .active_world import LEVELS
from .memory_bench import METHODS, checked_example, inputs, score
from .memory_policy import CAP, Predictor, choose
from .memory_store import Memory
from .memory_train import BUDGET, gauges
from .memory_world import build, load, materialize, read, training
from .model import JEPA


def check_original(active, rows, split, controller):
    old_rows = read(active,split)
    assert len(rows)==len(old_rows)==180
    for old, row in zip(old_rows,rows):
        assert all(old[k]==row[k] for k in ('seed','display','k','split'))
        assert LEVELS[row['level']]==old['sigma_a'] and row['split']==split
        if split=='test':
            expected = []
            for family in FAMILIES:
                result = play(*streams(old,family), controller)
                if result['decision'] is not None:
                    continue
                expected.append(dict(family=family,a=result['a'],b=result['b']))
                for name in SENSORS[family]:
                    last = result[name[0]]
                    kept = [h['views'] for h in row['cache'][name]['history'] if h['views']<=last]
                    assert kept==[t for sensor,t,_ in result['trace'] if sensor==name[0]]
            assert row['cases']==expected
        for name, signal in row['cache'].items():
            assert len(signal['bank'])==3
            hist = signal['history']
            for i,h in enumerate(hist):
                assert h['strength']<THRESHOLD and 0.<=h['harmonic']<=1.
                assert {k:v for k,v in h.items() if k not in ('harmonic','frequency')}==old[name][i]
            if split=='fit' and len(hist)<len(old[name]):
                assert old[name][len(hist)]['strength']>=THRESHOLD


def audit_live(folder, items, bank, schedule):
    model = Predictor.load(folder/'memory-full.json')
    with Memory(folder/'memory.sqlite') as saved:
        assert saved.last_round()==6 and saved.db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        events, opened = saved.log(),saved.pending()
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'copy.sqlite'
        with Memory(path) as db:
            db.seed(items)
            assert db.pending()==items
        available = Counter(a=3,b=3)
        for t,offer_id in enumerate(schedule['example'],1):
            offer=schedule['offers'][offer_id]
            s=offer['sensor']
            available[s]-=1
            with Memory(path) as db:
                planned=choose(db.pending(),s,offer['reading'],available[s],BUDGET-len(db.log()),model)
                actual=[e for e in events if e['round']==t]
                assert planned==[(e['id'],e['score']) for e in actual]
                assert len(planned)<=CAP and all(e['sensor']==s for e in actual)
                action=[dict(id=k,score=v,observation=bank[k][s][offer_id%3]) for k,v in planned]
                db.apply(t,s,action)
        with Memory(path) as db:
            assert db.log()==events and db.pending()==opened and len(events)<=BUDGET
            assert len(opened)+sum(r['decision'] is not None for r in events)==len(items)
    print('Verified committed decisions and all remaining histories after six restarts.')


def audit_orders(out):
    saved,report=load(out/'orders.json'),load(out/'memory.json')
    arena,schedule,bank,key=inputs(out)
    example=schedule['example']
    assert saved['orders']==[list(p) for p in permutations(range(6))]
    assert set(saved['scores'])==set(METHODS)
    for method,rows in saved['scores'].items():
        table=report['methods'][method]
        assert len(rows)==720 and all(0<=a+b<=c<=45 for a,b,c in rows)
        for i,k in enumerate(saved['columns']):
            assert sum(r[i] for r in rows)/720==table[k]
        if method.startswith('matched_'):
            assert [s[2] for s in rows]==[s[2] for s in saved['scores']['learned']]
    def reveal(k,offer):
        return bank[k][schedule['offers'][offer]['sensor']][offer%3]
    for order, expected in zip(saved['orders'],saved['scores']['learned']):
        log, counts=arena.play(order,'learned',BUDGET,reveal)
        summary=score(log,key)
        assert [summary[c] for c in saved['columns']]==expected
        if order==example:
            assert checked_example(out,bank,order,log)==report['example']['pending']
            assert [r['spent'] for r in report['example']['rounds']]==counts
            assert all(report['example'][k]==v for k,v in summary.items())
    print('Replayed 720 primary schedules and verified aggregates for',len(METHODS),'strategies.')


def verify(out,active,switches,regenerate=True):
    train,test=read(out,'fit'),read(out,'test')
    control=Controller.load(active/'controller.json')
    check_original(active,train,'fit',control)
    check_original(active,test,'test',control)
    assert {r['k'] for r in train}.isdisjoint(r['k'] for r in test)
    metadata=load(out/'training.json')
    assert digest(train)==metadata['fit_digest']
    observations=list(training(train))
    assert len(observations)==3*metadata['prefixes']
    assert [sum(y for _,q,y in observations if q==i) for i in range(3)]==metadata['passes']
    items,bank,key=materialize(test)
    assert items==load(out/'queue.json') and bank==load(out/'observations.json')
    assert key==load(out/'answer-key.json') and len(items)==225
    schedule=load(out/'offers.json')
    assert schedule['offers']==gauges()[1]
    print('Verified original prefix boundaries, all 225 pending cases and separate answer key.')
    audit_live(out,items,bank,schedule)
    audit_orders(out)
    if regenerate:
        for split, collection in [('fit',train),('test',test)]:
            n=next((i for i,r in enumerate(collection) if len(r['cases'])>1),0)
            original=read(active,split)[n]
            teacher=JEPA.load(switches/f"{original['seed']}-baseline"/'step-320.npz')
            again=build(teacher,control,original)
            archived=collection[n]
            assert again['cases']==archived['cases']
            for name,info in archived['cache'].items():
                for part,x in info.items():
                    y=again['cache'][name][part]
                    assert len(x)==len(y)
                    for u,v in zip(x,y):
                        assert u.keys()==v.keys()
                        np.testing.assert_allclose([u[k] for k in u],[v[k] for k in u],atol=1e-6)
        print('Regenerated a calibration scene and a test scene from the JEPA checkpoints.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/memory'))
    p.add_argument('--active',type=Path,default=Path('runs/active'))
    p.add_argument('--switches',type=Path,default=Path('runs/switches'))
    p.add_argument('--skip-encoder',action='store_true')
    args=p.parse_args()
    verify(args.out,args.active,args.switches,not args.skip_encoder)
