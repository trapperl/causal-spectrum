"""Retrospective checks on the cost of ignoring a pause and repeating anyway."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .active_experiment import FAMILIES, outcome, streams, summarize
from .active_policy import b_limit, fixed, play
from .active_world import read
from .train import SEEDS


def extend(row, result):
    """Copy this trajectory, then keep the last sensor to its affordable limit."""
    a, b = streams(row, result['family'])
    av = result['a']
    plan = fixed(av,b_limit(av)) if result['b'] else fixed(8,0)
    target = play(a,b,plan)
    assert result['early'] and target['cost'] > result['cost']
    assert target['trace'][:len(result['trace'])-1] == result['trace'][:-1]
    return dict(outcome=outcome(target,result['family'],row['k']),
                extra=target['cost']-result['cost'], family=result['family'])


def repeated(records):
    counts = Counter(r['outcome'] for r in records)
    extra = sum(r['extra'] for r in records)
    return dict(early_pauses=len(records), recovered=counts['correct'],
                false=counts['wrong'], still_unresolved=counts['unresolved'],
                extra_cost=extra, cost_per_recovery=extra/counts['correct'] if counts['correct'] else None)


def audit(folder):
    rows = read(folder,'test')
    runs = {name: json.loads((folder/'decisions'/f'{name}.json').read_text())
            for name in ('learned','static','calibrated_fixed')}
    active = runs['learned']
    assert len(active)==3*len(rows)
    extensions = [extend(rows[i//3],r) for i,r in enumerate(active) if r['early']]
    report = {'all':repeated(extensions)}
    for family in FAMILIES:
        report[family] = repeated([r for r in extensions if r['family']==family])
    solved, switches = 0, 0
    for h,c in zip(active[1::3],active[2::3]):
        assert h['family']=='hidden' and c['family']=='continuous'
        assert [t for t in h['trace'] if t[0]=='a']==[t for t in c['trace'] if t[0]=='a']
        assert bool(h['b']) == bool(c['b'])
        solved += h['outcome']=='correct'
        switches += bool(c['b'])
    assert solved <= switches
    by_seed = {}
    for seed in SEEDS:
        by_seed[str(seed)] = {}
        for name, records in runs.items():
            score = summarize([r for r in records if r['seed']==seed])
            by_seed[str(seed)][name] = {k:score[k] for k in ('n','correct','wrong','total_cost')}
    return dict(repeat_after_pause=report, paired_bound=dict(hidden_solved=solved,
                continuous_switches=switches, unavoidable_continuous_switches=solved),
                by_seed=by_seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    folder = parser.parse_args().out
    metrics = audit(folder)
    (folder/'audit.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    print(metrics['repeat_after_pause'])


if __name__=='__main__':
    main()
