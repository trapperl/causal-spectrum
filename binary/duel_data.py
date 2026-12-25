"""Training-only demonstrations. Force the witnessed prefix into the next beam."""
import argparse
from pathlib import Path
from time import process_time, perf_counter
import resource

import numpy as np

from duel_features import tokens
import spectrum_demo as demo
import spectrum_guided as guided
import world126

TRAIN = 53710000
VALID = 53720000


def example(seed, width):
    links = demo._layout(seed, 3)
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(links, start, witness)[-1]
    suffix = guided.endings(links, goal, 6)
    suffix = guided._rank_endings(links, start, goal, 32, suffix)
    futures = guided._Futures(links)
    screen = guided.Cuts(links, goal)
    boards = start[None].astype('u1')
    words = np.zeros(1, dtype='i8')
    history = np.zeros(1, dtype='i8')
    target = 0
    for depth, action in enumerate(witness[:26], 1):
        target = target*2 + action
        left = 32-depth
        boards = np.concatenate([world126.predict(boards, links, a) for a in (0, 1)])
        words = np.concatenate((words*2, words*2+1))
        history = np.tile(history, 2)
        live = screen.live(boards)
        words, boards, history = words[live], boards[live], history[live]
        if len(words) <= width:
            continue
        sample, complete = guided._words(left, suffix)
        if complete:
            return
        outcomes = futures.run(boards, sample)
        if guided._closest(outcomes, goal)[2] == 0:
            return
        # Labels count any prefixes that work with the teacher continuation.
        # These targets and the continuation are never features.
        rescored = boards
        for bit in witness[depth:]:
            rescored = world126.predict(rescored, links, bit)
        positive = (rescored == goal).all(axis=(1, 2))
        idx, = np.flatnonzero(words == target)
        assert positive[idx]
        yield tokens(outcomes, goal, left), positive
        score = guided._score(outcomes, goal) + (5*history)//8
        order = np.argsort(score, kind='stable')[:width]
        if idx not in order:
            order[-1] = idx
        history = score[order] - score[order[0]]
        boards, words = boards[order], words[order]


def generate(path, root, count):
    cpu, wall = process_time(), perf_counter()
    xs, ys, groups, worlds = [], [], [], []
    for i in range(count):
        seed = root+i
        for x, y in example(seed, (16,24,32,48)[i % 4]):
            xs.append(x)
            ys.append(y)
            groups.append(len(x))
            worlds.append(seed)
        if i%16 == 15:
            print(i+1, len(xs), round(process_time()-cpu, 2), flush=True)
    np.savez(path, x=np.concatenate(xs), y=np.concatenate(ys), size=groups, world=worlds)
    print(path, 'groups', len(xs), 'rows', sum(groups), 'cpu', process_time()-cpu,
          'wall', perf_counter()-wall, 'peak KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--split', choices=['train','valid'], default='train')
    p.add_argument('--count', type=int)
    args = p.parse_args()
    root, count = (TRAIN, 384) if args.split=='train' else (VALID, 48)
    args.directory.mkdir(exist_ok=True, parents=True)
    generate(args.directory/(args.split+'.npz'), root, args.count or count)
