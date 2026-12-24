"""129. Paired results per independent world, including adverse differences."""
import numpy as np

from experiment129 import POLICIES, TOTAL, CELLS
from world129 import GRAINS


FINAL = ('familiar', 'transfer')
PRIMARY = ('variance', 'count', 'random')
BATCH, BATCHES = 16, 1024
BOUNDS = dict(errors=TOTAL, last=CELLS, path=1, motion=1, links=1, new_links=GRAINS,
              command=1, same_index=1)
COUNTS = ('errors', 'last', 'path', 'new_links', 'command', 'same_index')


def summarize(rows, worlds):
    if worlds < 2 or not rows:
        raise ValueError('Insufficient worlds')
    for row in rows:
        if set(row) != set(POLICIES) or any(set(d) != set(BOUNDS) for d in row.values()):
            raise ValueError('Missing policy or metric')
    data = {p: {k: np.concatenate([r[p][k] for r in rows]).astype(float)
                for k in BOUNDS} for p in POLICIES}
    means, counts = {}, {}
    for p, measures in data.items():
        for k, x in measures.items():
            if (x.shape != (worlds,) or not ((x >= 0) & (x <= BOUNDS[k])).all()
                    or (k in COUNTS and (x != np.floor(x)).any())):
                raise ValueError('Invalid per-world score')
        if (measures['new_links'] != GRAINS).any():
            raise ValueError('Unbalanced evidence')
        if ((measures['last'] > measures['errors']).any()
                or not np.array_equal(measures['errors'] == 0, measures['path'])):
            raise ValueError('Inconsistent path counts')
        means[p] = {k: float(x.mean()) for k, x in measures.items()}
        counts[p] = {k: int(measures[k].sum()) for k in COUNTS}
    paired = {}
    for p in POLICIES[1:]:
        # A positive gain means the learned choice avoided errors.
        diff = data[p]['errors']-data['learned']['errors']
        se = float(diff.std(ddof=1)/np.sqrt(worlds))
        gain = float(diff.mean())
        paired[p] = dict(avoided_errors=gain, se=se, supported=gain > 2*se,
                         adverse=gain < -2*se, wins=int((diff > 0).sum()),
                         ties=int((diff == 0).sum()), losses=int((diff < 0).sum()),
                         relative=gain/means[p]['errors'] if means[p]['errors'] else None)
    return dict(worlds=worlds, means=means, totals=counts, paired=paired)


def decision(results):
    if set(results) != set(FINAL) or any(r['worlds'] != BATCH*BATCHES for r in results.values()):
        raise ValueError('Missing held-out worlds')
    supported = {s: {p: results[s]['paired'][p]['supported'] for p in POLICIES[1:]}
                 for s in FINAL}
    return dict(passed=all(r[p] for r in supported.values() for p in PRIMARY),
                beats_fixed_axes=all(r['horizontal'] and r['vertical'] for r in supported.values()),
                comparisons=supported, beats_variance=all(r['variance'] for r in supported.values()),
                one_percent_over_variance=all(
                    (results[s]['paired']['variance']['relative'] or 0.) >= .01 for s in FINAL))
