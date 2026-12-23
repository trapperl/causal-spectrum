"""Audit saved checkpoints and measure how far a local rule's influence travels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from logic_bench import FULL, arbitrary, paths, read_banks
from logic_world import ACTIONS, SEEDS, WIDTH, DISTRACTORS, step


def bits(width):
    return ((np.arange(2**width)[:, None] >> np.arange(width)) & 1).astype(np.uint8)


def independent(model, x):
    """Separate evaluator for unambiguous saved response tables."""
    out = []
    for choices in model['rules']:
        ((keys, table),) = choices
        assert -1 not in table
        powers = 1 << np.arange(len(keys))[::-1]
        values = np.asarray(table, dtype=np.uint8)[x[:, keys] @ powers]
        out.append(values)
    return np.column_stack(out)


def dependencies(bank, seed, length):
    """A bit matters if toggling just that bit ever changes the final response."""
    x = bits(WIDTH)
    ix = np.arange(len(x))
    encode = 1 << np.arange(WIDTH)
    inputs = np.column_stack([x, np.zeros((len(x), DISTRACTORS), dtype=np.uint8)])
    transitions = [independent(m, inputs) @ encode for m in bank]
    hist = Counter()
    for path in paths(seed, length):
        pos = ix
        for move in path:
            pos = transitions[move][pos]
        y = x[pos]
        affected = np.stack([(y != y[ix ^ (1 << j)]).any(0) for j in range(WIDTH)])
        hist.update(affected.sum(0).tolist())
    return hist


def verify(out):
    manifest = json.loads((out/'manifest.json').read_text())
    hist = {n: Counter() for n in (1,2,4,8,16)}
    x = bits(WIDTH + DISTRACTORS)
    totals = Counter()
    for seed in SEEDS:
        models = read_banks(out, seed, manifest[str(seed)])
        for a in range(ACTIONS):
            for name in (FULL, 'exact_32', 'noisy_robust', 'arbitrary'):
                truth_fn = arbitrary if name == 'arbitrary' else step
                # The simulator uses different argument ordering for the two worlds.
                truth = (truth_fn(seed, a, x[:, :WIDTH]) if name == 'arbitrary'
                         else truth_fn(seed, x[:, :WIDTH], a))
                pred = independent(models[name][a], x)
                np.testing.assert_array_equal(pred, truth)
                totals[name] += len(pred)
        for length in hist:
            hist[length].update(dependencies(models[FULL], seed, length))
    return dict(exhaustive_inputs=dict(totals), output_dependencies=hist)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/logic'))
    args = parser.parse_args()
    result = verify(args.out)
    print(result)
    (args.out/'audit.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
