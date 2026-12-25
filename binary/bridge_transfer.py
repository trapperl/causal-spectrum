"""Follow-up after observing failed transfer on shifted actuator timing."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

import bridge_adapt as adapt
import bridge_model as m
import bridge_sessions as sim
import bridge_train as first

MODES = ('adapt', 'restricted', 'all_local', 'other', 'pooled')
TRAIN, TEST = 9513000, 9735000


def bank_data(cp, truth, sw, seed, shape):
    # No hidden pattern ID enters any record or prediction.
    by_kind = {}
    for offset, kind in enumerate(('rig', 'lamps')):
        by_kind[kind] = [m.counts(sim.practice(cp, truth, sw, kind, seed, (shape+i) % 4,
                                               10+j)[0]) for j, i in enumerate((0, 1, 2, 3, offset, offset+2))]
    # The rig teaches two histories. The lights teach two different histories.
    bank = [by_kind[kind][i] for i, kind in enumerate(('rig', 'lamps', 'rig', 'lamps'))]
    cp['bank'] = bank
    pooled = m.combine(*bank)
    return {kind: dict(adapt=bank, pooled=[pooled]*4, all_local=by_kind[kind][:4],
                       other=by_kind[peer][:4],
                       restricted=[by_kind[kind][i] for i in (*indices, *extras)])
            for kind, peer, indices, extras in [('rig','lamps',(0,2),(4,5)),
                                               ('lamps','rig',(1,3),(4,5))]}


def block(dynamics, index, n=first.N):
    seed, test, k = TRAIN+index, TEST+index, index % 4
    cp, truth, sw = sim.train(dynamics, seed, k)
    banks = bank_data(cp, truth, sw, seed, k)
    rng = sim.stream(test, 71)
    kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], size=(n, 2))
    noise = sim.stream(test, 73).normal(size=(n, 261, 4))*sim.SENSOR
    puzzles = sim.puzzles(truth, sw, sim.stream(test, 75), n)
    rows = {}
    for kind, size, part, offset in [('rig', 260, 72, 0), ('lamps', 64, 74, 1)]:
        agent = adapt.Adaptive(cp, banks[kind])
        own, peer = (k+offset)%4, (k+1-offset)%4
        rows[kind] = {}
        for name, shape in [('own', own), ('peer', peer), ('clean', None), ('switch', own)]:
            tape = sim.wiring(sim.stream(test, part), shape, n, size)
            if name == 'switch':
                tape[:, size//2:] = sim.wiring(sim.stream(test, part+10), peer, n, size//2)
            agent.start(kind, (n,), MODES)
            values = (sim.run_rig(agent, noise, tape, kick) if kind == 'rig'
                      else sim.run_lamps(agent, truth, puzzles, tape))
            rows[kind][name] = values['hits'].tolist()
    return cp, rows


def summary(rows):
    out = {}
    for kind in ('rig', 'lamps'):
        out[kind] = {}
        for condition in ('own', 'peer', 'clean', 'switch'):
            x = np.asarray([r[kind][condition] for r in rows])
            scores = {}
            for i, method in enumerate(MODES):
                diff = x[:, 0]-x[:, i]
                paired = diff.sum(axis=1)
                scores[method] = dict(hits=int(x[:, i].sum()), better=int((diff > 0).sum()),
                                      worse=int((diff < 0).sum()), delta=int(diff.sum()),
                                      positive_blocks=int((paired > 0).sum()),
                                      negative_blocks=int((paired < 0).sum()))
            out[kind][condition] = scores
    return out


def score(root):
    tick = process_time()
    dynamics = m.Controller.load(first.ROOT/'model.json').model['rig']
    rows = []
    root.mkdir(parents=True, exist_ok=True)
    for i in range(first.BLOCKS):
        cp, result = block(dynamics, i)
        rows.append(result)
        if i == 0:
            first.write(root/'model.json', cp)
        print(i, round(process_time()-tick, 2), flush=True)
    first.write(root/'sessions.json', dict(modes=MODES, blocks=rows))
    first.write(root/'scores.json', summary(rows))
    first.write(root/'timing.json', dict(total_s=process_time()-tick))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    score(parser.parse_args().directory)
