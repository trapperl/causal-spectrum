"""137. Paired costs. Keep quotas within each independent block for inference."""
from hashlib import sha256

import numpy as np

import allocate137 as a
import study130

ARMS = a.RULES+('random', 'oracle')
CONTROLS = ARMS[1:-1]
SCALE = 4  # quarter errors represent the exact random expectation at each quota


def costs(errors, use):
    """[quota, arm] totals for a cohort, in quarter errors. Oracle is scorer only."""
    if (errors.shape != (a.N, 2) or errors.dtype.kind != 'i' or errors.min() < 0
            or errors.max() > 9216 or use.shape != (len(a.QUOTAS), len(a.RULES), a.N)
            or use.dtype != bool or (use.sum(-1) != np.array(a.QUOTAS)[:, None]).any()
            or (use[:-1] & ~use[1:]).any()):
        raise ValueError('Invalid counts or spending')
    four, five = errors.T
    paired = np.where(use, five, four).sum(-1)*SCALE
    random, oracle = [], []
    ranked = np.sort(four-five)[::-1]
    for q in a.QUOTAS:
        r, rem = divmod(SCALE*q, a.N)
        if rem:
            raise ValueError('Inexact scale')
        random.append((SCALE-r)*four.sum()+r*five.sum())
        oracle.append(SCALE*(four.sum()-ranked[:q].sum()))
    out = np.column_stack((paired, random, oracle))
    if (out < out[:, -1:]).any():
        raise ValueError('Infeasible improvement over the oracle')
    return out


def compare(blocks, worlds):
    """Each row sums all costs belonging to one block. Dependence stays inside it."""
    if (blocks.ndim != 2 or blocks.shape[1] != len(ARMS) or blocks.dtype != np.int64
            or not isinstance(worlds, int) or worlds < 1 or (blocks < 0).any()):
        raise ValueError('Expected integer blocks')
    unit = SCALE*worlds
    means = dict(zip(ARMS, (blocks.mean(axis=0)/unit).tolist(), strict=True))
    contrasts = {}
    for i, name in enumerate(CONTROLS, 1):
        diff = blocks[:, i]-blocks[:, 0]
        stats = study130.paired(diff)
        baseline = int(blocks[:, i].sum())
        s = stats['total']
        contrasts[name] = dict(saved=stats['gain']/unit, se=stats['se']/unit,
                               fraction=s/baseline if baseline else None,
                               total=s, squares=stats['squares'], clear=stats['supported'],
                               adverse=stats['adverse'], one_percent=baseline > 0 and 100*s >= baseline)
    return dict(blocks=len(blocks), unit=unit, mean=means, versus=contrasts)


def stream(rows):
    y = np.concatenate([r['errors'] for r in rows])
    cube = np.stack([costs(r['errors'], r['use']) for r in rows])
    use = np.stack([r['use'] for r in rows])
    ties = np.stack([r['ties'] for r in rows]).sum(0)
    overlap = (use & use[:, :, :1]).sum((0, 3))
    codes = np.concatenate([r['codes'] for r in rows])
    total = np.bincount(codes, minlength=len(a.FAMILIES))
    cases = {name: int(total[j]) for j, name in enumerate(a.FAMILIES)}
    record = dict(digest=sha256(b''.join(r['digest'] for r in rows)).hexdigest(),
                  worlds=len(y), families=cases, none=int(y[:, 0].sum()), all=int(y[:, 1].sum()),
                  helped=int((y[:, 1] < y[:, 0]).sum()), harmed=int((y[:, 1] > y[:, 0]).sum()),
                  quotas={}, pooled=compare(cube.sum(1), a.N*len(a.QUOTAS)))
    for j, q in enumerate(a.QUOTAS):
        active = use[:, j].transpose(1, 0, 2).reshape(len(a.RULES), -1)
        exact = np.where(active, y[:, 1], y[:, 0]) == 0
        counts = (active[:, :, None] & (codes[:, None] == np.arange(len(a.FAMILIES)))).sum(1)
        record['quotas'][str(q)] = dict(
            **compare(cube[:, j], a.N),
            cutoff_ties=ties[j].tolist(), overlap=overlap[j].tolist(),
            perfect=exact.sum(1).tolist(), by_family=counts.tolist())
    return record, cube


def summarize(streams, pilot):
    splits = a.PILOT if pilot else a.FINAL
    if set(streams) != set(splits) or any(len(streams[s]) != a.GROUPS[s] for s in splits):
        raise ValueError('Incomplete experiment')
    output, cubes = {}, {}
    for name in splits:
        output[name], cubes[name] = stream(streams[name])
    together = ('stress',) if pilot else a.FAMILIES
    mixed = 'practice' if pilot else 'mixed'
    cube = sum(cubes[name] for name in together)
    n = len(together)*a.N
    pooled = compare(cube.sum(1), n*len(a.QUOTAS))
    by_quota = {str(q): compare(cube[:, i], n) for i, q in enumerate(a.QUOTAS)}
    # All comparisons must clear both bounds on both kinds of cohort.
    checks = {group: {k: c['clear'] and c['one_percent'] for k, c in row['versus'].items()}
              for group, row in [('within', pooled), ('mixed', output[mixed]['pooled'])]}
    decision = None if pilot else dict(checks=checks, passed=all(all(x.values()) for x in checks.values()))
    return dict(streams=output, within=pooled, within_quotas=by_quota, decision=decision)
