"""Build isolated memory snapshots, opportunities, and a separate evaluation key."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_experiment import FAMILIES, streams
from .active_features import measure
from .active_policy import Controller, THRESHOLD, play
from .active_revisit import SENSORS
from .active_world import LEVELS, clean
from .memory_harmonic import harmonic, harmonic_modes
from .model import JEPA
from .stop_world import prefixes
from .train import SEEDS

NOISE = (.10, .30, .50)
FRESH = 90663
NAMES = ('a_discrete', 'a_smooth', 'b_discrete', 'b_smooth')


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(',', ':'))+'\n')


def original(teacher, rest, change, key, sigma, records, last):
    """Only reconstruct measurements the first controller requested."""
    if last == 0:
        return []
    result = []
    series = prefixes(teacher, rest, change, sigma, np.random.default_rng(key))
    for h, (views, x) in zip(records, series):
        assert h['views']==views and h['strength']<THRESHOLD
        extra = harmonic(x) if h['rank']>=2 else dict(harmonic=0.,frequency=0)
        result.append(dict(h, **extra))
        if views==last:
            break
    assert result[-1]['views']==last
    return result


def fresh(teacher, rest, change, key, channel, quality):
    rng = np.random.default_rng(key+[FRESH,channel,quality])
    _, x = next(prefixes(teacher, rest, change, NOISE[quality], rng))
    obs, state = measure(x)
    extra = (harmonic_modes(state.modes[:,:2]) if obs['rank']>=2
             else dict(harmonic=0.,frequency=0))
    return dict(obs, views=1, **extra)


def build(teacher, controller, row):
    split, seed, display, k = (row[a] for a in ('split','seed','display','k'))
    level = LEVELS.index(row['sigma_a'])
    key, rest, sa, sb, signals = clean(seed, display, split, k, level)
    assert (sa,sb)==(row['sigma_a'],row['sigma_b'])
    cutoff = dict.fromkeys(NAMES, 0)
    cases = []
    if split=='fit':
        # Simulate temporary pauses at each rejection up to the first pass.
        for name in NAMES:
            for h in row[name]:
                if h['strength']>=THRESHOLD:
                    break
                cutoff[name]=h['views']
    else:
        for family in FAMILIES:
            old = play(*streams(row, family), controller)
            if old['decision'] is None:
                for name in SENSORS[family]:
                    cutoff[name] = max(cutoff[name],old[name[0]])
                cases.append(dict(family=family, a=old['a'], b=old['b']))
    cache = {}
    for name, last in cutoff.items():
        if last==0:
            continue
        channel = int(name[0]=='b')
        history = original(teacher,rest,signals[name],key+[channel],sb if channel else sa,
                           row[name],last)
        bank = [fresh(teacher,rest,signals[name],key,channel,q) for q in range(len(NOISE))]
        cache[name] = dict(history=history,bank=bank)
    return dict(split=split,seed=seed,display=display,k=k,level=level,cases=cases,cache=cache)


def generate(job):
    active, out, switches, split, seed, display = job
    teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    controller = Controller.load(active/'controller.json')
    source = active/split/f'{seed}-{display}.json'
    result = [build(teacher,controller,r) for r in load(source)]
    save(out/split/source.name,result)
    print(split,seed,display,flush=True)


def read(out,split):
    return [r for s in SEEDS for d in range(4) for r in load(out/split/f'{s}-{d}.json')]


def training(rows):
    """Yield past traces and future pass indicators without counts or families."""
    for r in rows:
        assert r['split']=='fit'
        for core in r['cache'].values():
            hist = core['history']
            for size in range(1,len(hist)+1):
                for quality, obs in enumerate(core['bank']):
                    yield hist[:size],quality,int(obs['strength']>=THRESHOLD)


def materialize(rows):
    """Build three disjoint objects. Only items belong in the persistent store."""
    items, bank, key = [], {}, {}
    rng = np.random.default_rng(90664)
    for r in rows:
        assert r['split']=='test'
        for case in r['cases']:
            identity = rng.bytes(12).hex()
            family=case['family']
            code = dict(id=identity,a=[],b=[])
            future = {}
            for name in SENSORS[family]:
                tag = name[0]
                core = r['cache'][name]
                code[tag] = [h for h in core['history'] if h['views']<=case[tag]]
                assert code[tag][-1]['views']==case[tag]
                future[tag] = core['bank']
            items.append(code)
            bank[identity] = future
            key[identity] = dict(family=family,truth=None if family=='continuous' else r['k'],
                                 seed=r['seed'],display=r['display'],level=r['level'])
    assert len(items)==len(bank)==len(key)
    return sorted(items,key=lambda x:x['id']),bank,key


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--active',type=Path,default=Path('runs/active'))
    p.add_argument('--out',type=Path,default=Path('runs/memory'))
    p.add_argument('--switches',type=Path,default=Path('runs/switches'))
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    for split in ('fit','test'):
        (args.out/split).mkdir(parents=True, exist_ok=True)
    jobs=[(args.active,args.out,args.switches,t,s,d) for t in ('fit','test')
          for s in SEEDS for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate,jobs))


if __name__=='__main__':
    main()
