"""Evaluate transfer on new response processes after removing the old sensor signal."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path
from random import Random

import numpy as np

from discovery_equiv import difference,size
from discovery_policy import output
from logic_rules import load
from reuse_bank import DEFAULT as BANK,canonical
from reuse_cold import cold
from reuse_policy import Library,check
from reuse_world import target,SEEDS

DEFAULT = BANK.parent
FAMILIES = ('pair','near','repeat','unrelated','noise')
TRIALS = 20


def identity(rule):
    minimized = canonical(rule)
    return tuple(map(tuple,minimized['next'])),tuple(minimized['out'])


def tasks(bank):
    """Construct 100 distinct, nonconstant pairs, excluding all prior rules.

    Filtering is evaluation-only. Preserve the exact exception twin of each
    pair. Include repeats and unstructured controls in separate groups.
    """
    recorded = {identity(e['rule']) for e in bank['entries']}
    invert = {(rows,tuple(1-b for b in y)) for rows,y in recorded}
    blocked = recorded|invert
    seen = set()
    for seed in SEEDS:
        i = accepted = 0
        while accepted<TRIALS:
            trial = target('pair',seed,i)
            fingerprint = identity(trial)
            if len(fingerprint[1])>1 and fingerprint not in blocked|seen:
                seen.add(fingerprint)
                yield seed,i,'pair',trial
                yield seed,i,'near',target('near',seed,i)
                accepted += 1
            i += 1
        for i in range(TRIALS):
            for family in ('repeat','unrelated','noise'):
                yield seed,i,family,None if family=='noise' else target(family,seed,i)


def draw(seed,index,w,stream):
    # Keying by the sequence makes repeated queries comparable across policies.
    code = 1
    for a in w:
        code = 3*code+a
    return Random((code<<48)+(seed<<32)+(index<<8)+stream)


def fresh(rng,seen,low,high,n):
    examples = []
    while len(examples)<n:
        w = tuple(rng.integers(3,size=int(rng.integers(low,high+1))).tolist())
        if w not in seen:
            examples.append(w)
            seen.add(w)
    return examples


def baseline(ask,budget):
    samples = []
    def observe(w):
        y = ask(w)
        samples.append((w,y))
        return y
    rule,calls = cold(observe,budget)
    assert calls==len(samples)
    return dict(rule=rule,queries=samples)


def trial(lib,seed,index,family,truth):
    @lru_cache(None)
    def clean(w):
        if truth is None:
            return draw(seed,index,w,0).randrange(2)
        return output(truth,w)
    @lru_cache(None)
    def ask(w,stream=1):
        rng = draw(seed,index,w,stream)
        return clean(w)^int(sum(rng.randrange(10)==0 for _ in range(7))>=4)
    order = np.random.default_rng([88605,seed,index]).permutation(len(lib.pool))
    methods = dict(reuse=lib.choose(ask,order),single=lib.choose(ask,order,single=True),
                   random=lib.choose(ask,order,active=False),
                   cold24=baseline(ask,24),cold512=baseline(ask,512))
    seen = {w for m in methods.values() for w,y in m['queries']}
    rng = np.random.default_rng([88606,seed,index])
    valid = [(w,ask(w)) for w in fresh(rng,seen,16,22,24)]
    for result in methods.values():
        misses = check(result['rule'],valid)
        result.update(misses=misses,accepted=misses<=1)
    # A separate audit informed by the kind of exception in the stress test.
    # Check each four-action ending on a fresh prefix, and re-read a conflict
    # twice before treating it as real. The candidate rule is never retrained.
    audit = []
    accepted = methods['reuse']['accepted']
    audited = accepted
    if accepted:
        for suffix in product(range(3),repeat=4):
            while True:
                w = tuple(rng.integers(3,size=10).tolist())+suffix
                if w not in seen:
                    break
            seen.add(w)
            guessed = output(methods['reuse']['rule'],w)
            y = [ask(w)]
            if y[0]!=guessed:
                y.extend([ask(w,2),ask(w,3)])
            audit.append((w,y))
            if sum(v!=guessed for v in y)>=2:
                audited = False
                break
    # These sequences are generated after freezing the decisions.
    test_rng = np.random.default_rng([88607,seed,index])
    test = [(w,clean(w)) for w in fresh(test_rng,seen,32,60,128)]
    counts = {}
    for name,result in methods.items():
        rule = result['rule']
        witness = difference(rule,truth) if truth is not None else None
        exact = None if truth is None else witness is None
        right = sum(output(rule,w)==y for w,y in test)
        ok = result['accepted']
        result.update(exact=exact,witness=witness,correct=right)
        counts[name] = dict(n=1,accepted=int(ok),accepted_exact=int(ok and exact is True),
            exact=int(exact is True),wrong_accept=int(ok and exact is False),
            tests=len(test),correct=right,queries=len(result['queries'])+len(valid),
            accepted_correct=right*int(ok))
    reuse = methods['reuse']
    counts['reuse'].update(audited=int(audited),
        audited_exact=int(audited and reuse['exact'] is True),
        audited_wrong=int(audited and reuse['exact'] is False),
        extra=sum(len(bits) for w,bits in audit))
    return dict(seed=seed,index=index,family=family,target=truth,
                states=None if truth is None else size(truth),methods=methods,
                validation=valid,test=test,audit=audit,audited=audited,counts=counts)


def bench(out):
    bank = load(BANK)
    lib = Library(bank)
    out.mkdir(parents=True,exist_ok=True)
    totals = {}
    for seed in SEEDS:
        with gzip.GzipFile(filename=str(out/f'traces-{seed}.jsonl.gz'),mode='wb',
                           mtime=0,compresslevel=3) as stream:
            for world,index,family,truth in tasks(bank):
                if world!=seed:
                    continue
                t = trial(lib,seed,index,family,truth)
                for name,metrics in t['counts'].items():
                    totals.setdefault(family,{}).setdefault(name,Counter()).update(metrics)
                stream.write((json.dumps(t,separators=(',',':'))+'\n').encode())
        print('completed',seed,flush=True)
    meta = dict(source=bank['n'],distinct=len(bank['entries']),features=len(lib.rules),
                candidates=len(lib.specs),pool=len(lib.pool))
    (out/'reuse.json').write_text(json.dumps(dict(meta=meta,totals=totals),
                                             indent=2,sort_keys=True)+'\n')
    for family,group in totals.items():
        for name,m in group.items():
            print(family,name,m['n'],m['exact'],m['accepted'],m['accepted_exact'],
                  m['correct'],m['queries'],m.get('audited'),m.get('audited_exact'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    bench(p.parse_args().out)
