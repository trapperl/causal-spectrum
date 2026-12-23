"""Break the trusted actuator assumption and test the value of action order."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from evidence_world import table
from probe_bench import DEFAULT
from probe_world import physical_moves
from recovery_verify import key
from sense_world import SEEDS


def stress(seed,trace):
    ops = physical_moves(seed)
    sensor = table(seed)
    initial = np.argsort(key(seed)[1])[trace['actual']]
    gate = trace['gate']
    # Under a full frame reversal, an action a is physically C a C where
    # C is complement. A command to set zero now sets one. The sensor sees C.
    coupled = 7-ops[:,::-1]
    np.testing.assert_array_equal(coupled[:9],ops[:9])
    for action in range(12):
        np.testing.assert_array_equal(7-coupled[action,::-1],ops[action])
    chosen = trace['anchored_choice'][:,0]
    words = trace['anchored_words'][:,0]
    bits = trace['anchored_bits'][:,0]
    observed = 0
    for r in range(2):
        use = words[:,r,0]>=0
        world,frame = initial.copy(),7-initial
        for column in words[:,r].T:
            ix = column>=0
            if not ix.any():
                break
            world[ix] = ops[column[ix],world[ix]]
            frame[ix] = coupled[column[ix],frame[ix]]
            np.testing.assert_array_equal(7-frame,world)
        read = sensor[7-frame[use],gate[use],None] ^ trace['noise'][use,r]
        np.testing.assert_array_equal(read,bits[use,r])
        observed += read.size
    # A deterministic policy has identical observations and hence identical
    # future actions and decisions under both hidden causes. Code 2 means
    # a frame fault broadly, even though the actuator fault was unmodelled.
    counts = dict(logs=len(initial),matched_readings=observed,
                  called_world=int((chosen==0).sum()),called_output=int((chosen==1).sum()),
                  called_frame=int((chosen==2).sum()),open=int((chosen<0).sum()))
    # How many discovered two-action probes stop working in reverse?
    chosen_words = trace['output_words'][:,0,0]
    ix = (chosen_words>=0).sum(1)==2
    a,b = chosen_words[ix,:2].T
    x = initial[ix]
    g = gate[ix]
    def separates(u,v):
        left = ops[v,ops[u,x]]
        right = ops[v,ops[u,7-x]]
        return sensor[left,g] != (1-sensor[right,g])
    assert separates(a,b).all()
    counts.update(two_step=int(ix.sum()),different_actions=int((a!=b).sum()),
                  reverse_fails=int((~separates(b,a)).sum()))
    return counts


def run(out):
    totals,worlds = Counter(),{}
    for seed in SEEDS:
        with np.load(out/f'traces-{seed}.npz',allow_pickle=False) as trace:
            worlds[seed] = stress(seed,trace)
        totals.update(worlds[seed])
    print(dict(totals))
    (out/'stress.json').write_text(json.dumps(dict(totals=totals,worlds=worlds),
                                               sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
