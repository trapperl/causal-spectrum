"""Run genuinely chosen interventions on resettable, observationally matched cases."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from evidence_world import table
from probe_cases import cases
from probe_policy import Planner,train
from probe_world import calibrate,menus,moves,physical_moves
from recovery_verify import key
from sense_world import SEEDS
from source_train import previous

DEFAULT = Path(__file__).with_name('probe-results')
TRIALS = dict(output=((0,1),3),frame=((0,2),3),three=((0,1,2),3),
              anchored=((0,1,2),4))


class Rig:
    """Hidden physical simulator. A query resets, applies a sequence, then reads."""
    def __init__(self,seed):
        self.to_physical = np.argsort(key(seed)[1]).tolist()
        self.operators = physical_moves(seed).tolist()
        self.measure = table(seed).tolist()

    def response(self,current,gate,word,cause):
        state = self.to_physical[current]
        if cause!=0:
            state = 7-state
        for act in word:
            state = self.operators[act][state]
        if cause==2:
            state = 7-state
        return self.measure[state][gate] ^ int(cause==1)


def run(rig,planner,d,menu,noise,hypotheses,name,trace):
    n,h = len(menu),len(hypotheses)
    words = np.full((n,h,2,64),-1,np.int8)
    bits = np.full((n,h,2,5),-1,np.int8)
    choice = np.full((n,h),-1,np.int8)
    remaining = np.zeros_like(choice)
    for i in range(n):
        start,gate = int(d['apparent'][i]),int(d['gate'][i])
        allowed = tuple(menu[i].tolist())
        for j,cause in enumerate(hypotheses):
            def read(word,r):
                clean = rig.response(d['actual'][i],gate,word,cause)
                return [clean^int(e) for e in noise[i,r]]
            decision,path,live = planner.investigate(start,gate,allowed,hypotheses,read)
            choice[i,j] = decision
            remaining[i,j] = sum(1<<v for v in live)
            for r,(word,b) in enumerate(path):
                words[i,j,r,:len(word)] = word
                bits[i,j,r] = b
    trace.update({name+'_words':words,name+'_bits':bits,name+'_choice':choice,
                  name+'_remaining':remaining})
    # Check only after decisions have been frozen.
    counts = Counter()
    correct = choice==np.array(hypotheses)
    wrong = (choice>=0) & ~correct
    width = (words>=0).sum(3)
    answered = choice>=0
    counts.update(n=choice.size,correct=int(correct.sum()),wrong=int(wrong.sum()),
                  withheld=int((~answered).sum()),experiments=int((width>0).sum()),
                  moves=int(width.sum()),second=int((width[:,:,1]>0).sum()),
                  first=int((width[:,:,0]>0).sum()))
    for j,cause in enumerate(hypotheses):
        counts[f'correct_{cause}'] = int(correct[:,j].sum())
        counts[f'wrong_{cause}'] = int(wrong[:,j].sum())
        counts[f'open_{cause}'] = int((~answered[:,j]).sum())
        counts[f'retained_{cause}'] = int(((remaining[:,j] & (1<<cause))!=0).sum())
    for size,freq in Counter(width[:,:,0].ravel().tolist()).items():
        counts['first_length_'+str(size)] = freq
    for label,mask in [('bad_start',d['actual']!=d['apparent']),('prior_open',d['deferred']),
                       ('composed',width[:,0,0]>1)]:
        counts[label+'_trials'] = int(mask.sum()*h)
        counts[label+'_correct'] = int(correct[mask].sum())
        counts[label+'_wrong'] = int(wrong[mask].sum())
    return dict(counts)


def controls(seed,rig,planner,d,trace):
    """Two-way controls, using the same openings, first-round noise and read count."""
    rng = np.random.default_rng([88407,seed])
    n = len(d['rows'])
    counts = Counter()
    width = (trace['output_words'][:,0,0]>=0).sum(1)
    accuracy = np.zeros((n,3),np.int8)
    separates = np.zeros((n,3),bool)
    for i in range(n):
        start,gate = int(d['apparent'][i]),int(d['gate'][i])
        menu = tuple(trace['menu'][i,:3].tolist())
        length = int(width[i])
        # Random gets the planner's chosen length for free. A non-splitting
        # query yields the same forced answer to both twins, one right.
        random_word = tuple(menu[j] for j in rng.integers(3,size=length))
        words = [random_word,tuple(trace['output_words'][i,0,0,:length]),()]
        for j,word in enumerate(words):
            a,b,_ = planner.predict_word(start,gate,word)
            separates[i,j] = a!=b
            if a==b:
                accuracy[i,j] = 1
            else:
                err = int(trace['noise'][i,0].sum()>=3)
                for cause in (0,1):
                    y = rig.response(d['actual'][i],gate,word,cause)^err
                    accuracy[i,j] += int(y==(a,b)[cause])
        if length:
            assert separates[i,1]
            counts['reachable_pairs'] += 1
            if length>1:
                counts['multi_pairs'] += 1
                counts['random_multi_split'] += int(separates[i,0])
                counts['random_multi_correct'] += int(accuracy[i,0])
                counts['planned_multi_correct'] += int(accuracy[i,1])
    counts['pairs'] = n
    counts['single_step_pairs'] = int((width==1).sum())
    counts['passive_correct'] = int(accuracy[:,2].sum())
    counts['random_split'] = int(separates[:,0].sum())
    counts['random_correct'] = int(accuracy[:,0].sum())
    counts['planned_correct'] = int(accuracy[:,1].sum())
    counts['single_step_correct'] = int(np.where(width==1,accuracy[:,1],1).sum())
    counts['initial_errors'] = int((d['apparent']!=d['actual']).sum())
    counts['initial_abstentions'] = int(d['deferred'].sum())
    # With the same fixed gate and these nine reversible actions, a frame
    # inversion gives the same bit as a physical switch for every possible word.
    # Score an unmodelled frame fault under the narrower two-cause planner.
    counts['unmodelled_frame_called_switch'] = int((trace['output_choice'][:,0]==0).sum())
    trace.update(control_correct=accuracy,control_split=separates)
    return dict(counts)


def benchmark(out):
    out.mkdir(parents=True,exist_ok=True)
    worlds,totals,learned = {},{},{}
    for seed in SEEDS:
        ops = train(calibrate(seed))
        planner = Planner(ops,previous(seed)['table'])
        learned[seed] = ops
        d = cases(seed)
        n = len(d['rows'])
        rig = Rig(seed)
        anchor = np.random.default_rng([88405,seed]).integers(9,12,size=n)
        menu = np.column_stack([menus(seed,n),anchor]).astype(np.uint8)
        noise = np.random.default_rng([88406,seed]).integers(100,size=(n,2,5))<10
        trace = {k:v for k,v in d.items() if k!='reports'}
        trace.update(menu=menu,noise=noise)
        results = {}
        for name,(hypotheses,width) in TRIALS.items():
            results[name] = run(rig,planner,d,menu[:,:width],noise,hypotheses,name,trace)
        results['controls'] = controls(seed,rig,planner,d,trace)
        results['controls']['transition_matches'] = int((np.asarray(ops)==moves(seed)).sum())
        np.savez_compressed(out/f'traces-{seed}.npz',**trace)
        worlds[seed] = results
        for name,counts in results.items():
            totals.setdefault(name,Counter()).update(counts)
        print(seed,'matched openings',n,flush=True)
    for name,r in totals.items():
        print(name,dict(r))
    for name,obj in [('operators',learned),('probe',dict(totals=totals,worlds=worlds))]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    benchmark(p.parse_args().out)
