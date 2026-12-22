"""Forecast before observing each outcome, then update confidence in the learned maps."""
import argparse
import json
from pathlib import Path

import numpy as np

from .discovery import hidden
from .model import JEPA
from .motion_learn import Operators
from .motion_train import ALL, names, oracle, signal
from .motion_world import move
from .train import SEEDS
from .world import split_layouts, train_batch

POLICIES = ('freeze', 'last', 'all', 'recent')
KINDS = ('stable', 'one_exception', 'switch', 'unknown')
WARM, STEPS, N = 6, 6, 64
MINIMUM, MARGIN = .35, .10


def proposal(evidence):
    """Abstain when no operator fits well enough or two fit almost equally well."""
    if evidence.shape[-1] < 2:
        return np.full(len(evidence), -1, dtype=int)
    top = np.partition(evidence, -2, axis=1)[:, -2:]
    accept = (top[:, 1] >= MINIMUM) & (top[:, 1] - top[:, 0] >= MARGIN)
    return np.where(accept, evidence.argmax(1), -1)


def predict(scores, policy):
    """Time-major rows. No scoring key or motion ID is available here."""
    if policy not in POLICIES:
        raise ValueError(policy)
    state = scores[:WARM].mean(0)
    guesses = []
    for i, observed in enumerate(scores[WARM:]):
        guesses.append(proposal(state))
        if policy == 'last':
            state = observed
        elif policy == 'recent':
            state = .5 * state + .5 * observed
        elif policy == 'all':
            state = state + (observed - state) / (WARM + i + 1)
    return np.array(guesses)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def render(data, ids):
    output = np.empty_like(data)
    for idx, code in enumerate(ALL):
        rows = ids == idx
        output[rows] = move(data[rows], *code)
    rows = ids < 0
    output[rows] = np.roll(data[rows].reshape(-1, 16, 16), 1, axis=2).reshape(-1, 256)
    return output


def traces(seed, teacher, sigma):
    # Matched histories, actions, backgrounds and draws across the four scenarios.
    rng = np.random.default_rng([94881, seed])
    a = rng.integers(0, len(ALL), size=N)
    b = (a + rng.integers(1, len(ALL), size=N)) % len(ALL)
    total = (WARM + STEPS) * N
    x = signal(rng, total)
    noise = rng.standard_normal((2, total, 256), dtype=np.float32) * sigma
    rest = [train_batch(rng, split_layouts()['test'], total)[0][:, -1] for _ in range(2)]

    def view(c, i):
        pixels = c + noise[i]
        return dict(pixels=pixels, hidden=hidden(teacher, rest[i] + pixels) - hidden(teacher, rest[i]))

    before = view(x, 0)
    for kind in KINDS:
        actual = np.tile(a, (WARM + STEPS, 1))
        if kind == 'one_exception':
            actual[WARM] = b
        if kind == 'switch':
            actual[WARM:] = b
        if kind == 'unknown':
            actual[WARM:] = -1
        yield kind, before, view(render(x, actual.ravel()), 1), actual[WARM:]


def evaluate(switches, out):
    totals = {}
    for seed in SEEDS:
        teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
        banks = {}
        for name in ('pixels', 'hidden'):
            bank = Operators.load(out/f'{seed}-{name}.npz')
            ids = names(bank.operators, oracle(teacher, bank, name))
            assert sorted(ids.tolist()) == list(range(len(ALL)))
            banks[name] = bank, ids
        for sigma in (.10, .25):
            for kind, before, after, actual in traces(seed, teacher, sigma):
                for name, (model, ids) in banks.items():
                    left, right = [unit(v[name] @ model.projection) for v in (before, after)]
                    similarity = ((left @ model.operators) * right).sum(-1).T
                    scores = similarity.reshape(WARM + STEPS, N, -1)
                    for policy in POLICIES:
                        chosen = predict(scores, policy)
                        # Only the evaluator translates anonymous predictions into names.
                        accepted = chosen >= 0
                        correct = accepted & (ids[chosen] == actual)
                        tally = np.stack([correct, accepted & ~correct, ~accepted]).sum(axis=-1)
                        key = (name, str(sigma), kind, policy)
                        totals[key] = totals.get(key, 0) + tally
    report = {}
    for (name, noise, kind, policy), counts in totals.items():
        group = report.setdefault(name, {}).setdefault(noise, {}).setdefault(kind, {})
        assert np.all(counts.sum(0) == N*len(SEEDS))
        group[policy] = dict(zip(('right', 'wrong', 'withheld'), counts.tolist()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/motion'))
    args = parser.parse_args()
    report = evaluate(args.switches, args.out)
    (args.out/'update.json').write_text(json.dumps(report, indent=2)+'\n')
    for name, levels in report.items():
        for sigma, scenarios in levels.items():
            for kind, policies in scenarios.items():
                print(name, sigma, kind, policies['recent'])
