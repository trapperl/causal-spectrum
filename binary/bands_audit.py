"""Post-score 106 diagnostic. Replay stored graphs, changing only a tied self-address."""
import json
from pathlib import Path

import numpy as np

import extend_inputs as grid
import lag_core
import scope_bands as bands
import scope_run


def alternative(x, y, route):
    # Current state is already known within each group. Only revisit groups
    # which selected the center, and only change an exact maximum-score tie.
    adjusted = route.copy()
    rows = np.arange(len(x))//bands.SIDE % bands.SIDE
    changes = []
    for bit, state, row in np.argwhere(route[:, :2] == grid.MIDDLE).tolist():
        keep = (x[:, grid.CMD] == bit) & (x[:, grid.MIDDLE] == state) & (rows == row)
        target = y[keep]
        scores = [lag_core._quality(col.astype('i8'), target, 3, 3)
                  for col in x[keep, :grid.CMD].T]
        tied = np.flatnonzero(np.asarray(scores) == max(scores)).tolist()
        if tied[0] != grid.MIDDLE:
            raise ValueError('Saved route differs from reconstructed maximum')
        if len(tied) > 1:
            adjusted[bit, state, row] = tied[1]
            changes.append(dict(command=bit, state=state, row=row, top=tied,
                                selected=tied[1], score=max(scores), examples=int(keep.sum()),
                                outcomes=np.bincount(target, minlength=3).tolist(),
                                other_inputs=np.bincount(x[keep, tied[1]], minlength=3).tolist()))
    return adjusted, changes


def audit(record):
    scope_run.audit(record, 106, 'bands')
    result = record['result']
    if result['pilot']:
        raise ValueError('Expected the scored record')
    exact = dict(local=0, alternative=0)
    changes = []
    for i, w in enumerate(result['worlds']):
        seed = result['seed']+i
        layout = bands._layout(seed)
        x, y = bands._train(seed, layout)
        route = np.asarray(w['route'], 'u1')
        updated, edits = alternative(x, y, route)
        entry = w['graphs']['local']
        graph = entry['root'], np.asarray(entry['nodes'], '<u2')
        start = np.repeat(grid._scenes(seed, 106004, 1), 2, axis=0)
        bits = np.random.default_rng([seed, 106005]).integers(2, size=bands.STEPS, dtype='u1')
        cmds = np.column_stack([bits, 1-bits])
        paths = bands._lock(dict(local=(graph, route), alternative=(graph, updated)), start, cmds)
        test = bands._score(start, cmds, layout, paths)
        scores = test['scores']
        if (grid._hash(x, y, start, cmds) != w['inputs'] or w['truth'] != test['truth']
                or scores['local'] != w['scores']['local']):
            raise ValueError('Original forecast failed to replay')
        for name in exact:
            exact[name] += scores[name]['errors'].count(0)
        if edits:
            changes.append(dict(seed=seed, edits=edits,
                                errors={name: scores[name]['errors'] for name in exact},
                                alternative_path=scores['alternative']['path']))
    return dict(worlds=len(result['worlds']), exact_paths=exact, changes=changes)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/106-bands/summary.json'
    print(json.dumps(audit(json.loads(path.read_bytes())), sort_keys=True))
