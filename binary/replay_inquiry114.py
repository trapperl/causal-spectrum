"""Independently reconstruct 114's source observations, viable offsets and queries."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


N = 48
SITES = np.arange(N*N)
Y, X = divmod(SITES, N)
WINDOW = np.array([d for d in product(range(-6, 7), repeat=2) if d != (0, 0)])
DEST = N*((Y[:, None]+WINDOW[:, 0]) % N) + (X[:, None]+WINDOW[:, 1]) % N


def source(seed, side):
    rng = np.random.default_rng([seed, 108001])
    centers = 8*np.array(list(product(range(6), repeat=2))) + rng.integers(8, size=(36, 2))
    dist = np.abs(np.stack([Y, X], axis=1)[:, None]-centers)
    nearest = (np.minimum(dist, N-dist)**2).sum(2).argmin(1)
    field = rng.permutation(np.array([0, 1, 2]*12, 'u1'))[nearest]
    if side:
        field[field == 2] = 0
        y, x = np.random.default_rng([seed, 114001]).integers(N, size=2)
        field[((Y-y) % N < side) & ((X-x) % N < side)] = 2
    return field


def scenes(seed, bit, links):
    """Route by flat destination address and accept only unopposed moves."""
    rng = np.random.default_rng([seed, 114002+bit])
    draws = rng.integers(100, size=(8, N*N))
    x = np.select([draws < 34, draws >= 96], [1, 2]).astype('u1')
    y = x.copy()
    for before, after in zip(x, y, strict=True):
        grains = np.flatnonzero(before == 1)
        targets = DEST[grains, links[grains]]
        moved = (before[targets] == 0) & (np.bincount(targets)[targets] == 1)
        after[grains[moved]] = 0
        after[targets[moved]] = 1
    return x, y


def infer(x, y):
    """Intersect explicit Boolean sets, separately for movers and stayers."""
    moving = np.ones(DEST.shape, bool)
    staying = np.ones_like(moving)
    for before, after in zip(x, y, strict=True):
        arrivals = (before == 0) & (after == 1)
        left = (before == 1) & (after == 0)
        stayed = (before == 1) & (after == 1)
        moving[left] &= arrivals[DEST[left]]
        staying[stayed] &= ~arrivals[DEST[stayed]]
    viable = moving & staying

    def certified(mask):
        return np.flatnonzero(mask[mask.sum(1) == 1].any(0))

    initial, passive = certified(moving), certified(viable)
    occupied = (x == 1).any(0)
    choices = np.flatnonzero(~viable[:, passive].any(1) & occupied)
    widths = viable.sum(1)
    site = int(max(choices, key=widths.__getitem__)) if len(choices) else None
    decision = dict(initial=WINDOW[initial].tolist(), passive=WINDOW[passive].tolist(),
                    choices=len(choices), site=site, width=int(widths[site]) if site is not None else 0)
    essential = site is not None and bool(moving[site, passive].any())
    common = np.flatnonzero(viable[choices].all(0)) if len(choices) else []
    decision['pooled'] = WINDOW[common[0]].tolist() if len(common) == 1 else None
    return decision, viable, essential


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def audit(record):
    result = record['result']
    worlds = result['worlds']
    if (record['study'] != 114 or result['pilot'] or result['seed'] != 21400000
            or len(worlds) != 96 or digest(result) != record['sha256']
            or digest(worlds) != result['digest']):
        raise ValueError('Expected the full 114 record')
    counts = Counter()
    silent = Counter()
    expected_random = 0.
    no_hits = 1.
    for i, w in enumerate(worlds):
        seed, side = result['seed']+i, (1, 2, 4, 0)[i % 4]
        if w['side'] != side or len(w['actions']) != 2:
            raise ValueError(f'Wrong source profile for world {i}')
        field = source(seed, side)
        rng = np.random.default_rng([seed, 112001])
        for bit, saved in enumerate(w['actions']):
            truth = rng.choice(len(WINDOW), 3, replace=False)
            links = truth[field]
            x, y = scenes(seed, bit, links)
            decision, viable, essential = infer(x, y)
            site = decision['site']
            answer = None if site is None else WINDOW[links[site]].tolist()
            random_site = random_answer = None
            if site is not None:
                candidates = np.flatnonzero((x == 1).any(0) & (viable.sum(1) > 1))
                random_site = int(np.random.default_rng([seed, 114004+bit]).choice(candidates))
                random_answer = WINDOW[links[random_site]].tolist()
            decision.update(input=sha256(x.tobytes()+y.tobytes()).hexdigest(),
                            truth=WINDOW[truth].tolist(), answer=answer,
                            random_site=random_site, random_answer=random_answer)
            for k, v in decision.items():
                if saved[k] != v:
                    raise ValueError(f'World {i}, command {bit}, mismatch in {k}')
            if not viable[SITES, links].all():
                raise ValueError('Eliminated a true direction')
            missing = [d for d in decision['truth'] if d not in decision['passive']]
            if site is not None and answer not in missing:
                raise ValueError('Query selected a known direction')
            if missing:
                unseen = np.isin(links, [d for d in truth if WINDOW[d].tolist() in missing])
                if site is not None:
                    chance = float(unseen[candidates].mean())
                    expected_random += chance
                    no_hits *= 1-chance
                elif not (x[:, unseen] == 1).any():
                    silent['never_occupied'] += 1
                elif not ((x[:, unseen] == 1) & (y[:, unseen] == 0)).any():
                    silent['occupied_no_departure'] += 1
                else:
                    silent['confounded_departure'] += 1
            counts.update(actions=1, initial_missing=3-len(decision['initial']),
                          passive_missing=len(missing), alarms=int(site is not None),
                          new_answers=int(answer in missing), stay_essential=int(essential),
                          random_new=int(random_answer in missing),
                          missed_alarms=int(bool(missing) and site is None),
                          active_missing=len(missing)-int(answer in missing))
    return dict(counts=counts, silent=silent, expected_random=expected_random,
                probability_zero_random=no_hits)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/114-inquiry/summary.json'
    print(json.dumps(audit(json.loads(path.read_bytes())), sort_keys=True))
