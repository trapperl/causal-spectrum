"""131. Paired 16-step errors and diagnostics for one frozen set of models."""
import numpy as np

from study130 import paired
from world129 import GRAINS, HORIZON, N


ARMS = ('hybrid', 'variance', 'learned', 'parity', 'table', 'table_board_neural',
        'neural_board_table', 'vertical_parity', 'vertical_forest')
PRIMARY = ('variance', 'learned', 'parity', 'table')
FINAL = ('familiar', 'transfer')
BATCH, BATCHES = 32, 512
LINKS = 2*N*N
BOUNDS = dict(errors=HORIZON*N*N, first=N*N, last=N*N, link_errors=LINKS,
              new_links=GRAINS, command=1, same_board=1, same_129=1, global_pair=1)


def _combine(rows, worlds):
    if worlds < 2 or not rows:
        raise ValueError('Insufficient worlds')
    for row in rows:
        if set(row) != set(BOUNDS) or row['global_pair'].ndim != 1 or not len(row['global_pair']):
            raise ValueError('Missing or extra measurements')
        n = len(row['global_pair'])
        for name, limit in BOUNDS.items():
            x = row[name]
            shape = (n,) if name in ('global_pair', 'same_129') else (n, len(ARMS))
            if (x.shape != shape or x.dtype.kind not in 'biu'
                    or (x < 0).any() or (x > limit).any()):
                raise ValueError('Invalid per-world '+name)
    # Convert unsigned counts before subtracting. Validate before grouping.
    data = {k: np.concatenate([r[k] for r in rows]).astype(np.int64) for k in BOUNDS}
    if len(data['errors']) != worlds or (data['new_links'] != GRAINS).any():
        raise ValueError('Incomplete study or unbalanced evidence')
    if (data['first']+data['last'] > data['errors']).any():
        raise ValueError('Inconsistent forecast counts')
    cmd, same = data['command'], data['same_board']
    if (not cmd[:, -2:].all() or not same[:, 0].all()
            or (same & (cmd != cmd[:, :1])).any()
            or (data['same_129'] & (cmd[:, 1] != cmd[:, 2])).any()):
        raise ValueError('Inconsistent board or command')
    return data


def _summarize(data):
    errors = data['errors']
    n = len(errors)
    fields = {k: v for k, v in data.items() if v.ndim == 2}
    fields.update(path=errors == 0, first_miss=data['first'] > 0, exact_map=data['link_errors'] == 0)
    totals = {a: {k: int(v[:, i].sum()) for k, v in fields.items()} for i, a in enumerate(ARMS)}
    means = {a: dict({k: v/n for k, v in row.items()}, links=1-row['link_errors']/(n*LINKS))
             for a, row in totals.items()}
    result = dict(worlds=n, totals=totals, means=means, same_129=int(data['same_129'].sum()))
    if n >= 2:
        def comparison(control, target='hybrid'):
            p = paired(errors[:, ARMS.index(control)]-errors[:, ARMS.index(target)])
            denom = totals[control]['errors']
            p['relative'] = p['total']/denom if denom else None
            return p
        result['paired'] = {a: comparison(a) for a in ARMS[1:]}
        result['vertical_only'] = comparison('vertical_parity', 'vertical_forest')
        # Cross the two forest designers with both decoders. Positive interaction
        # means neural placement helps more when completion is also neural.
        hh, tt, th, ht = (errors[:, ARMS.index(a)] for a in
                          ('hybrid', 'table', 'table_board_neural', 'neural_board_table'))
        result['crossed'] = dict(
            placement_with_table=comparison('table', 'neural_board_table'),
            completion_on_table=comparison('table', 'table_board_neural'),
            interaction=paired((th-hh)-(tt-ht)))
    return result


def summarize(rows, worlds):
    """Use the hidden relation for post-score diagnostics only. A singleton has no SE."""
    data = _combine(rows, worlds)
    result = _summarize(data)
    groups = {}
    for name, flag in (('global', 1), ('regional', 0)):
        keep = data['global_pair'] == flag
        if keep.any():
            groups[name] = _summarize({k: v[keep] for k, v in data.items()})
    result['groups'] = groups
    return result


def decision(results):
    """All eight comparisons must clear two paired SE. Effect size is secondary."""
    if set(results) != set(FINAL) or any(r['worlds'] != BATCH*BATCHES for r in results.values()):
        raise ValueError('Missing held-out worlds')
    checks = {s: {a: results[s]['paired'][a]['supported'] for a in PRIMARY} for s in FINAL}
    return dict(passed=all(all(row.values()) for row in checks.values()), comparisons=checks,
                one_percent=all((r['paired'][a]['relative'] or 0.) >= .01
                                for r in results.values() for a in PRIMARY),
                vertical_only=all(r['vertical_only']['supported'] for r in results.values()))
