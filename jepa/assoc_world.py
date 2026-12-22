"""Rebuild observed keys once and render genuinely new, unpaired event panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_revisit import SENSORS
from .active_world import clean
from .assoc_features import ORDERS, sketch
from .count_experiment import patterns
from .count_groups import discover
from .discovery import hidden
from .memory_world import load
from .model import JEPA
from .stop_policy import evidence
from .stop_world import N
from .train import SEEDS
from .world import split_layouts, train_batch

SPLITS = ('fit','queue','mixed')
TAGS = ('return','novel','conflict','smooth_source','continuous','moved','rotated')


def layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[2048:2304]
    return (codes[:,None]//(16**np.arange(4)))%16


def visual(rng, location):
    return patterns(int(rng.integers(10**6,2**31)),location,4)[:2]


def original_axes(key, display):
    # Reconstruct the renderer, with a check against the original smooth signal.
    rng = np.random.default_rng(key)
    train_batch(rng,split_layouts()['train'],N)
    theta = rng.random(N)*2*np.pi
    return (visual(rng,display),visual(rng,(display+1)%4)),theta


def render(plane,theta):
    return np.column_stack((np.cos(theta),np.sin(theta))) @ plane


def capture(teacher,rest,change,sigma,rng,n=1):
    ref = hidden(teacher,rest)
    x,y = np.zeros_like(ref,dtype=float),np.zeros_like(change,dtype=float)
    for _ in range(n):
        v=(change+sigma*rng.standard_normal(change.shape)).astype(np.float32)
        x += hidden(teacher,rest+v)-ref
        y += v
    return x/n,y/n


def describe(x,pixels,query):
    if query:
        model=discover(x)
        strength=evidence(model,x)['strength']
        count=model.count
    else:
        strength,count=0.,0
    return (*sketch(x),*sketch(pixels),count,strength)


def sample(teacher,plane,k,sigma,rng,query=True,shift=0.):
    rest=train_batch(rng,layouts() if query else split_layouts()['train'],N)[0][:,-1]
    u=rng.random(N)
    angle = 2*np.pi*((np.floor(k*u)+.5)/k if k else u)+shift
    return describe(*capture(teacher,rest,render(plane,angle),sigma,rng),query)


def relocate(plane,position):
    before=(2+8*(position//2),2+8*(position%2))
    destination=(position+1)%4
    after=(2+8*(destination//2),2+8*(destination%2))
    return np.roll(plane.reshape(2,16,16),np.subtract(after,before),axis=(1,2)).reshape(2,256)


def original_gallery(teacher,folder,seed,rng):
    # These tokens exist on the memory side only. No new query bears a token.
    tokens=np.random.default_rng(90664)
    gallery,targets,empty = [],[],[]
    for s in SEEDS:
        for d in range(4):
            for row in load(folder/'test'/f'{s}-{d}.json'):
                pairs=[(c,tokens.bytes(12).hex()) for c in row['cases']]
                if s!=seed:
                    continue
                key,rest,sa,sb,signals=clean(seed,d,'test',row['k'],row['level'])
                axes,angle=original_axes(key,d)
                names=[c['family'] for c,_ in pairs]
                cache={}
                for j,sensor in enumerate(('a','b')):
                    assert np.allclose(render(axes[j],angle),signals[sensor+'_smooth'])
                    if ('hidden' if j else 'direct') not in names:
                        empty.append((axes[j],(d+j)%4))
                for case,token in pairs:
                    for ch,name in enumerate(SENSORS[case['family']]):
                        n=case[name[0]]
                        if (name,n) not in cache:
                            x,p=capture(teacher,rest,signals[name],sb if ch else sa,
                                        np.random.default_rng(key+[ch]),n)
                            cache[name,n]=describe(x,p,False)
                        gallery.append((token,cache[name,n]))
                        if name.endswith('discrete'):
                            targets.append((token,axes[ch],(d+ch)%4,row['k']))
    key=load(folder/'answer-key.json')
    assert {t for t,_ in gallery}=={t for t,v in key.items() if v['seed']==seed}
    return gallery,targets,empty


def paired_gallery(teacher,split,rng):
    gallery,targets,empty=[],[],[]
    sizes=(5,7,5,7) if split=='fit' else (3,4,6,8)
    for d in range(4):
        for idx,k in enumerate(sizes):
            plane,other=visual(rng,d),visual(rng,d)
            sigma=(.38,.38,.50,.50)[idx] if split=='fit' else .45
            for axes,n in ((plane,k),(plane,0),(other,0)):
                token=rng.bytes(12).hex()
                gallery.append((token, sample(teacher,axes,n,sigma,rng,False)))
                if n:
                    targets.append((token,axes,d,k))
            empty.append((other,d))
    return gallery,targets,empty


def arrays(rows,query=False):
    names=('basis','moments','mean','pixel_basis','pixel_moments','pixel_mean','count','strength')
    return {name:np.asarray(col) for name,col in zip(names,zip(*rows))
            if query or name not in ('count','strength')}


def generate(job):
    switches,memory,out,seed,split=job
    teacher=JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    rng=np.random.default_rng([93501,seed,SPLITS.index(split)])
    if split=='queue':
        gallery,targets,empty=original_gallery(teacher,memory,seed,rng)
    else:
        gallery,targets,empty=paired_gallery(teacher,split,rng)
    rng.shuffle(gallery)
    rng.shuffle(empty)
    files=out/split
    np.savez(files/f'{seed}-store.npz',tokens=[t for t,_ in gallery],
             **arrays([b for _,b in gallery]))
    print('Stored',split,seed,len(gallery),flush=True)
    queries=[]
    for i,(target,plane,d,k) in enumerate(targets):
        # A new panel shares the response mechanism, never the sample rows.
        wrong=7 if k==5 else 5 if k==7 else 4 if k!=4 else 6
        options=[('return',plane,k,0.), ('novel',visual(rng,d),k,0.),
                 ('conflict',plane,wrong,0.), ('smooth_source',empty[i][0],k,0.)]
        if split=='queue':
            options += [('continuous',plane,0,0.), ('moved',relocate(plane,d),k,0.),
                        ('rotated',plane,k,np.pi/(2*k))]
        for tag,axes,n,shift in options:
            q=sample(teacher,axes,n,.10,rng,shift=shift)
            queries.append((q,tag,target,n))
    rng.shuffle(queries)
    np.savez(files/f'{seed}-queries.npz',**arrays([v[0] for v in queries],True))
    np.savez(files/f'{seed}-truth.npz',kind=[v[1] for v in queries],
             target=[v[2] for v in queries],count=[v[3] for v in queries])
    print('Generated',split,seed,len(queries),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--switches',type=Path,default=Path('runs/switches'))
    parser.add_argument('--memory',type=Path,default=Path('runs/memory'))
    parser.add_argument('--out',type=Path,default=Path('runs/association'))
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    for split in SPLITS:
        (args.out/split).mkdir(exist_ok=True,parents=True)
    jobs=[(args.switches,args.memory,args.out,s,t) for t in SPLITS for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate,jobs))


if __name__=='__main__':
    main()
