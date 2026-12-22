"""Calibrate on independent sources, then identify returns and reject unlinked inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .assoc_match import FIELDS, METHODS, eligible, match, pick_threshold, search
from .assoc_world import SPLITS, TAGS
from .memory_store import Memory
from .memory_world import load, save
from .train import SEEDS

RETURN = ('return','moved','rotated')
NEGATIVE = ('novel','conflict','smooth_source','continuous')


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def retrieve(folder,seed):
    store=arrays(folder/f'{seed}-store.npz')
    queries=arrays(folder/f'{seed}-queries.npz')
    assert set(store)==set(FIELDS)|{'tokens'}
    assert set(queries)==set(FIELDS)|{'count','strength'}
    assert len(set(map(len,queries.values())))==1
    return [search(store,{k:v[i] for k,v in queries.items()}) for i in range(len(queries['count']))]


def labelled(folder):
    # Rank every observation before opening the evaluation key.
    ranked={s:retrieve(folder,s) for s in SEEDS}
    events=[]
    for s,results in ranked.items():
        labels=arrays(folder/f'{s}-truth.npz')
        assert len(labels['target'])==len(results)
        for i,r in enumerate(results):
            events.append(dict(seed=s,index=i,kind=str(labels['kind'][i]),
                               target=str(labels['target'][i]),truth=int(labels['count'][i]),
                               result=r))
    return events


def correct(event,token):
    return (event['kind'] in RETURN and token==event['target']
            and event['result']['count']==event['truth'])


def calibrate(events):
    assert all(e['kind'] not in ('moved','rotated','continuous') for e in events)
    result={}
    for method in METHODS:
        values,hits=[],[]
        for e in events:
            r=e['result']
            token,value=r['rankings'][method]
            if not eligible(r) or token is None:
                continue
            values.append(value)
            hits.append(1 if correct(e,token) else -2)
        result[method]=pick_threshold(values,hits)
    return result


def tally(rows,method,cut):
    chosen=[match(e['result'],method,cut) for e in rows]
    accepted=sum(t is not None for t in chosen)
    right=sum(correct(e,t) for e,t in zip(rows,chosen))
    return dict(n=len(rows),correct=right,false=accepted-right,withheld=len(rows)-accepted,
                first=sum(e['kind'] in RETURN and e['result']['rankings'][method][0]==e['target']
                          for e in rows),
                gate=sum(eligible(e['result']) for e in rows))


def summarize(events,cuts):
    groups={k:[e for e in events if e['kind']==k] for k in TAGS}
    groups['all_negatives']=[e for e in events if e['kind'] in NEGATIVE]
    for k in sorted({e['truth'] for e in groups['return']}):
        groups[f'count_{k}']=[e for e in groups['return'] if e['truth']==k]
    for s in SEEDS:
        groups[f'seed_{s}']=[e for e in groups['return'] if e['seed']==s]
    return {m:{name:tally(g,m,cuts[m]) for name,g in groups.items() if g} for m in METHODS}


def details(events,cuts):
    records=[]
    for e in events:
        r=e['result']
        modes={}
        for m in METHODS:
            token,score=r['rankings'][m]
            chosen=match(r,m,cuts[m])
            modes[m]=dict(score=score,first=token==e['target'] if e['kind'] in RETURN else None,
                          status='withheld' if chosen is None else 'correct' if correct(e,chosen) else 'false')
        records.append(dict(teacher=e['seed'],query=e['index'],kind=e['kind'],truth=e['truth'],
                            proposed=r['count'],evidence=r['strength'],methods=modes))
    return records


def journal(events,cut,path,items):
    """Replay first accepted associations into a fresh copy. Never overwrite the old DB."""
    if path.exists():
        raise FileExistsError(f'{path} already exists. Choose a fresh experiment folder.')
    with Memory(path) as db:
        db.seed(items)
        db.db.execute('''CREATE TABLE links(teacher INTEGER, query INTEGER, id TEXT UNIQUE
                       REFERENCES items(id), score REAL, proposal INTEGER,
                       PRIMARY KEY(teacher,query))''')
        stream=[e for e in events if e['kind'] in ('return',)+NEGATIVE]
        closed=[]
        skipped=0
        with db.db:
            for e in stream:
                r=e['result']
                candidate=match(r,'phase',cut)
                if candidate is None:
                    continue
                change=db.db.execute('UPDATE items SET decision=? WHERE id=? AND decision IS NULL',
                                     (r['count'],candidate))
                if change.rowcount==0:
                    skipped+=1
                    continue
                db.db.execute('INSERT INTO links VALUES (?,?,?,?,?)',
                              (e['seed'],e['index'],candidate,r['rankings']['phase'][1],r['count']))
                closed.append((e,candidate))
    with Memory(path) as db:
        pending=len(db.pending())
        assert len(closed)+pending==len(items)
        assert db.db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    good=sum(correct(e,k) for e,k in closed)
    return dict(inputs=len(stream),initial=len(items),correct=good,false=len(closed)-good,
                open=pending,already_closed=skipped)


def train(out):
    events=labelled(out/'fit')
    cuts=calibrate(events)
    save(out/'thresholds.json',dict(thresholds=cuts,fit=summarize(events,cuts)))
    print('Fitted association thresholds',cuts,flush=True)


def test(out,memory):
    report=load(out/'thresholds.json')
    cuts=report['thresholds']
    for split in ('queue','mixed'):
        events=labelled(out/split)
        summary=summarize(events,cuts)
        report[split]=summary
        save(out/f'{split}-decisions.json',details(events,cuts))
        if split=='queue':
            report['journal']=journal(events,cuts['phase'],out/'association.sqlite',load(memory/'queue.json'))
        print(split,'identified first / correct after gate / wrong on returns / false on negatives')
        for m,d in summary.items():
            r=d['return']
            print(m,r['first'],r['correct'],r['false'],d['all_negatives']['false'])
    print('Persistent replay',report['journal'])
    (out/'association.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/association'))
    p.add_argument('--memory',type=Path,default=Path('runs/memory'))
    p.add_argument('--phase',choices=('fit','test','both'),default='both')
    args=p.parse_args()
    if args.phase!='test':
        train(args.out)
    if args.phase!='fit':
        test(args.out,args.memory)


if __name__=='__main__':
    main()
