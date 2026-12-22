"""Check content isolation, frozen cutoffs, replayed links, and source features."""
import argparse
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from .active_world import clean
from .assoc_experiment import (arrays,calibrate,details,journal,labelled,load,summarize)
from .assoc_match import FIELDS, METHODS, search
from .assoc_shift import evaluate as shift_evaluation
from .assoc_world import (SPLITS, capture, describe, layouts, original_axes, sample)
from .model import JEPA
from .train import SEEDS
from .world import split_layouts


def assert_reordered(gallery,query):
    before=search(gallery,query)
    reordered={k:v[::-1] for k,v in gallery.items()}
    after=search(reordered,query)
    for m in METHODS:
        assert before['rankings'][m][0]==after['rankings'][m][0]
        np.testing.assert_allclose(before['rankings'][m][1],after['rankings'][m][1],atol=1.e-12)


def audit_store(out, memory):
    key=load(memory/'answer-key.json')
    seen=set()
    for seed in SEEDS:
        folder=out/'queue'
        old=arrays(folder/f'{seed}-store.npz')
        query=arrays(folder/f'{seed}-queries.npz')
        assert set(query)==set(FIELDS)|{'strength','count'}
        tokens,counts=np.unique(old['tokens'],return_counts=True)
        assert np.all(counts==2) and not seen.intersection(tokens)
        seen.update(tokens)
        assert set(tokens)=={k for k,v in key.items() if v['seed']==seed}
        assert_reordered(old,{k:v[0] for k,v in query.items()})
    assert seen==set(key) and len(seen)==225
    assert not set(map(tuple,layouts())).intersection(map(tuple,split_layouts()['train']))
    print('Checked 225 two-sensor records, independent layouts and anonymous query fields.')


def db_rows(path):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        return (db.execute('SELECT * FROM items ORDER BY id').fetchall(),
                db.execute('SELECT * FROM links ORDER BY teacher,query').fetchall())


def check_report(out,memory):
    report=load(out/'association.json')
    total=0
    for split in SPLITS:
        events=labelled(out/split)
        assert len(events)==(315 if split=='queue' else 320)
        total+=len(events)
        if split=='fit':
            cuts=calibrate(events)
            assert cuts==report['thresholds']
        else:
            assert details(events,cuts)==load(out/f'{split}-decisions.json')
        assert summarize(events,cuts)==report[split]
        if split=='queue':
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'repeat.sqlite'
                assert journal(events,cuts['phase'],path,load(memory/'queue.json'))==report['journal']
                assert db_rows(path)==db_rows(out/'association.sqlite')
    print('Replayed',total,'incoming panels across',len(METHODS),'rules and verified the SQLite journal.')


def reconstruct(out,memory,switches):
    # First return refers to the first saved discrete memory before shuffling.
    seed=SEEDS[0]
    model=JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    rng=np.random.default_rng(90664)
    first=None
    for d in range(4):
        for r in load(memory/'test'/f'{seed}-{d}.json'):
            for case in r['cases']:
                token=rng.bytes(12).hex()
                if case['family']!='continuous' and first is None:
                    first=d,r,case,token
    d,r,case,token=first
    ch=int(case['family']=='hidden')
    sensor='ab'[ch]
    key,rest,sa,sb,signals=clean(seed,d,'test',r['k'],r['level'])
    axes,_=original_axes(key,d)
    pair=capture(model,rest,signals[sensor+'_discrete'],sb if ch else sa,
                 np.random.default_rng(key+[ch]),case[sensor])
    stored=describe(*pair,False)
    old=arrays(out/'queue'/f'{seed}-store.npz')
    idx=np.flatnonzero(old['tokens']==token)
    i=min(idx,key=lambda i: np.linalg.norm(old['mean'][i]-stored[2]))
    for name,v in zip(FIELDS,stored):
        np.testing.assert_allclose(old[name][i],v,atol=1.e-6)

    rng=np.random.default_rng([93501,seed,SPLITS.index('queue')])
    # Consume only simulator draws needed before rendering the first return.
    n=len(idx)*len(set(old['tokens']))
    nd=sum(c['family']!='continuous' for d in range(4)
           for r in load(memory/'test'/f'{seed}-{d}.json') for c in r['cases'])
    rng.shuffle(list(range(n)))
    rng.shuffle(list(range(4*9*2-nd)))
    rng.integers(10**6,2**31)
    current=sample(model,axes[ch],r['k'],.10,rng)
    answers=arrays(out/'queue'/f'{seed}-truth.npz')
    query=arrays(out/'queue'/f'{seed}-queries.npz')
    j=np.flatnonzero((answers['kind']=='return') & (answers['target']==token)).item()
    for name,v in zip((*FIELDS,'count','strength'),current):
        np.testing.assert_allclose(query[name][j],v,atol=1.e-6)
    print('Regenerated one old key and its independent return from the frozen encoder.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/association'))
    p.add_argument('--memory',type=Path,default=Path('runs/memory'))
    p.add_argument('--switches',type=Path,default=Path('runs/switches'))
    p.add_argument('--skip-encoder',action='store_true')
    args=p.parse_args()
    audit_store(args.out,args.memory)
    check_report(args.out,args.memory)
    if not args.skip_encoder:
        reconstruct(args.out,args.memory,args.switches)
        assert shift_evaluation(args.out,args.switches)==load(args.out/'shift.json')
        print('Replayed location search and independent transfer controls.')
