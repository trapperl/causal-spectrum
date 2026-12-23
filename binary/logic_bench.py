"""Train on single transitions, restart, then test novel states and action orders."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from logic_controls import fit_controls
from logic_replay import replay
from logic_rules import fit, load, predict, save
from logic_world import ACTIONS, DISTRACTORS, SEEDS, WIDTH, split, step, supports

ROOT = Path(__file__).resolve().parent
SIZES = (8, 16, 32, 64, 128)
FULL = 'exact_128'


def sensors(seed, action, train):
    states = split(seed)[0 if train else 1]
    rng = np.random.default_rng([87410, seed, action, int(train)])
    nuisance = rng.integers(2, size=(len(states), DISTRACTORS), dtype=np.uint8)
    return np.column_stack((states, nuisance))


def arbitrary(seed, action, state):
    """Second world with arbitrary three-input tables, all inputs essential."""
    rng = np.random.default_rng([87411, seed, action])
    columns = []
    for _ in range(WIDTH):
        sources = rng.choice(WIDTH, size=3, replace=False)
        while True:
            table = rng.integers(2, size=8, dtype=np.uint8)
            if all((table != table[np.arange(8) ^ mask]).any() for mask in (1, 2, 4)):
                break
        a, b, c = state[:, sources].T
        columns.append(table[4*a + 2*b + c])
    return np.stack(columns, axis=1)


def fingerprint(bank):
    # Serialization check on all 4,096 inputs per action. No outcomes supplied.
    width = bank[0]['inputs']
    probes = ((np.arange(1 << width)[:, None] >> np.arange(width)) & 1).astype(np.uint8)
    return sha256(b''.join(predict(m, probes).tobytes() for m in bank)).hexdigest()


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for seed in SEEDS:
        banks, flips = defaultdict(list), 0
        for a in range(ACTIONS):
            rng = np.random.default_rng([87412, seed, a])
            x = sensors(seed, a, True)
            state = x[:, :WIDTH]
            y = step(seed, state, a)
            for n in SIZES:
                banks[f'exact_{n}'].append(fit(x[:n], y[:n]))
            disorder = rng.permutation(y)
            flips_here = rng.integers(20, size=y.shape) == 0
            flips += int(flips_here.sum())
            corrupted = y ^ flips_here
            banks['shuffled'].append(fit(x, disorder, mode='robust'))
            banks['noisy_exact'].append(fit(x, corrupted))
            banks['noisy_robust'].append(fit(x, corrupted, mode='robust'))
            banks['arbitrary'].append(fit(x, arbitrary(seed, a, state)))
            banks['width_two'].append(fit(x, y, width=2))
        checks = {}
        for name, bank in banks.items():
            file = out/f'{seed}-{name}.json'
            save(file, bank)
            checks[name] = sha256(file.read_bytes()).hexdigest()
        manifest[str(seed)] = dict(files=checks, corrupted_bits=flips,
                                   full_fingerprint=fingerprint(banks[FULL]))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def read_banks(out, seed, manifest):
    banks = {}
    for name, checksum in manifest['files'].items():
        file = out/f'{seed}-{name}.json'
        assert sha256(file.read_bytes()).hexdigest() == checksum
        banks[name] = load(file)
    assert fingerprint(banks[FULL]) == manifest['full_fingerprint']
    return banks


def score(start, pred, truth):
    assert pred.shape == start.shape == truth.shape
    known = pred >= 0
    same = pred == truth
    changed = start != truth
    return Counter(states=len(start), exact=int(same.all(1).sum()),
                   wrong=int((known & ~same).any(1).sum()),
                   withheld=int((~known.all(1) & ~(known & ~same).any(1)).sum()),
                   bits=truth.size, right_bits=int(same.sum()),
                   wrong_bits=int((known & ~same).sum()), unknown_bits=int((~known).sum()),
                   changed_bits=int(changed.sum()), changed_right=int((changed & same).sum()))


def single(seed, banks):
    scores, dependencies = defaultdict(Counter), Counter()
    for a in range(ACTIONS):
        x = sensors(seed, a, True)
        train_y = step(seed, x[:, :WIDTH], a)
        q = sensors(seed, a, False)
        start = q[:, :WIDTH]
        controls = fit_controls(x, train_y)
        predictions = {name: run(q) for name, run in controls.items()}
        predictions.update({name: predict(bank[a], q) for name, bank in banks.items()})
        flipped = q.copy()
        flipped[:, WIDTH:] ^= 1
        flip_pred = predict(banks[FULL][a], flipped)
        dependencies['distractor_changes'] += int((flip_pred != predictions[FULL]).any(1).sum())
        truth = step(seed, start, a)
        targets = arbitrary(seed, a, start)
        for name, p in predictions.items():
            scores[name].update(score(start, p, targets if name == 'arbitrary' else truth))
        for i, expected in enumerate(supports(seed, a)):
            group = banks[FULL][a]['rules'][i]
            dependencies['rules'] += 1
            dependencies[f'width_{len(expected)}'] += 1
            dependencies['exact_supports'] += int(len(group) == 1 and tuple(group[0][0]) == expected)
            dependencies['ambiguous'] += int(len(group) != 1)
            dependencies['unseen_cells'] += sum(row[1].count(-1) for row in group)
            dependencies['cells'] += sum(len(row[1]) for row in group)
    return scores, dependencies


def paths(seed, length):
    if length <= 4:
        return np.array(list(product(range(ACTIONS), repeat=length)), dtype=np.uint8)
    rng = np.random.default_rng([87413, seed, length])
    ids = rng.choice(ACTIONS ** length, size=64, replace=False)
    return ((ids[:, None] >> (2*np.arange(length))) & 3).astype(np.uint8)


def simulate(seed, start, actions):
    truth = start.copy()
    for commands in actions.T:
        for action in range(ACTIONS):
            sel = commands == action
            if sel.any():
                truth[sel] = step(seed, truth[sel], action)
        # The ground truth stays wholly outside the training half at every step.
        assert (np.bitwise_xor.reduce(truth, axis=1) != seed % 2).all()
    return truth


def fresh(model, start, commands, noise):
    with TemporaryDirectory() as tmp:
        q, dest = Path(tmp)/'q.npz', Path(tmp)/'result.npy'
        np.savez(q, start=start, actions=commands, distractors=noise)
        subprocess.run([sys.executable, str(ROOT/'logic_replay.py'), str(model), str(q), str(dest)],
                       check=True)
        return np.load(dest, allow_pickle=False)


def sequences(seed, out, bank):
    rows, contrast = {}, Counter()
    for length in (2, 4, 8, 16):
        actions = paths(seed, length)
        test = split(seed)[1]
        start = np.tile(test, (len(actions), 1))
        commands = np.repeat(actions, len(test), axis=0)
        rng = np.random.default_rng([87414, seed, length])
        noise = rng.integers(2, size=(length, len(start), DISTRACTORS), dtype=np.uint8)
        pred = replay(bank, start, commands, noise)
        if length == 16:
            model = out/f'{seed}-{FULL}.json'
            # Persist only the eight predicted bits between independent interpreters.
            memory = fresh(model, start, commands[:, :8], noise[:8])
            resumed = fresh(model, memory, commands[:, 8:], noise[8:])
            erased = fresh(model, np.zeros_like(memory), commands[:, 8:], noise[8:])
            other = fresh(model, np.roll(memory, 1, axis=0), commands[:, 8:], noise[8:])
            assert np.array_equal(resumed, pred)
        truth = simulate(seed, start, commands)
        rows[str(length)] = score(start, pred, truth)
        if length == 16:
            rows['resumed'] = score(start, resumed, truth)
            rows['erased'] = score(start, erased, truth)
            rows['rotated_memory'] = score(start, other, truth)
        if length == 2:
            p = pred.reshape(ACTIONS, ACTIONS, len(test), WIDTH)
            y = truth.reshape(p.shape)
            for a, b in combinations(range(ACTIONS), 2):
                differs = (y[a,b] != y[b,a]).any(1)
                both = (p[a,b] == y[a,b]).all(1) & (p[b,a] == y[b,a]).all(1)
                contrast['pairs'] += len(test)
                contrast['different'] += int(differs.sum())
                contrast['both_right_when_different'] += int((both & differs).sum())
    return rows, contrast


def limits():
    # Two worlds (OR and XOR) agree everywhere except the unobserved 11 cell.
    x = np.array(list(product((0, 1), repeat=6)), dtype=np.uint8)
    missing = x[:, :2].all(1)
    target = x[:, 0] ^ x[:, 1]
    alternative = x[:, 0] | x[:, 1]
    assert (target[~missing] == alternative[~missing]).all()
    assert (target[missing] != alternative[missing]).all()
    rule = fit(x[~missing], target[~missing, None])
    withheld = predict(rule, x[missing])
    parity4 = np.bitwise_xor.reduce(x[:, :4], axis=1)[:, None]
    too_wide = predict(fit(x, parity4), x)
    return dict(unseen_rows=len(withheld), unseen_abstained=int((withheld == -1).sum()),
                beyond_limit_rows=len(x), beyond_limit_abstained=int((too_wide == -1).sum()))


def test(out):
    manifest = json.loads((out/'manifest.json').read_text())
    totals, seq = defaultdict(Counter), defaultdict(Counter)
    dep, order, samples = Counter(), Counter(), []
    for seed in SEEDS:
        meta = manifest[str(seed)]
        banks = read_banks(out, seed, meta)
        scores, counts = single(seed, banks)
        runs, pairs = sequences(seed, out, banks[FULL])
        for name, data in scores.items():
            totals[name].update(data)
        for name, data in runs.items():
            seq[name].update(data)
        dep.update(counts)
        order.update(pairs)
        samples.append(dict(seed=seed, one_step=scores, sequences=runs, order=pairs,
                            discovery=counts, training_flips=meta['corrupted_bits'],
                            bytes=(out/f'{seed}-{FULL}.json').stat().st_size,
                            prediction_hash=meta['full_fingerprint']))
    report = dict(discovery=dep, one_step=totals, sequences=seq, order=order,
                  limits=limits(), seeds=samples)
    (out/'logic.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    for name, row in totals.items():
        print(name, row['exact'], row['wrong'], row['withheld'], 'of', row['states'])
    print('Recovered dependencies', dep)
    print('Sequence exact', {name: v['exact'] for name, v in seq.items()})
    print('Order', order, 'boundary conditions', report['limits'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('train','test'))
    parser.add_argument('--out', type=Path, default=Path('runs/logic'))
    args = parser.parse_args()
    (train if args.stage == 'train' else test)(args.out)
