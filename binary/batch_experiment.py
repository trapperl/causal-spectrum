"""027–033 shared paired-block scoring. Each study is independently restartable."""
from collections import Counter
from importlib import import_module
from time import perf_counter

import numpy as np

from glide_experiment import blank, fingerprint, fixture, _merge, _paired


STUDIES = tuple(f'{j:03d}' for j in range(27, 35))
MODULES = dict.fromkeys(('027', '029', '030'), 'batch_math')
MODULES.update(dict.fromkeys(('028', '032', '033'), 'batch_arm'))
MODULES['031'] = 'batch_host'
MODULES['034'] = 'batch_direction'


def _module(study):
    if study not in MODULES:
        raise ValueError('Unknown batch study')
    return import_module(MODULES[study])


def groups(study):
    return _module(study).GROUPS[study]


def columns(study):
    return [g+'/'+a for g, arms in groups(study).items() for a in arms]


def contrasts(study):
    pairs = {g: [(arms[0], a) for a in arms[1:]] for g, arms in groups(study).items()}
    if study == '031':
        for row in pairs.values():
            row.extend([('spectral', 'plain'), ('plain', 'linear'), ('nonneural', 'linear'),
                        ('attached', 'spectral'), ('attached', 'wrong')])
    return pairs


def comparisons(study):
    return 625+_module(study).comparisons(study)


class Ranker:
    """Quantize both operands on the host and accumulate squared errors exactly."""
    def __init__(self, torch=None, verify=False):
        self.torch, self.verify = torch, verify
        self.seconds = 0.
        self.count = 0

    def __call__(self, pred, target):
        t = perf_counter()
        a, b = np.asarray(pred), np.asarray(target)
        if (a.ndim != 3 or b.shape != (len(a), a.shape[2]) or not a.size
                or a.shape[2] > 65536):
            raise ValueError('Expected nonempty [tasks, candidates, readings] with matching targets')
        def quantize(x):
            if x.dtype.kind not in 'iuf' or not np.isfinite(x).all() or x.min() < -1000 or x.max() > 1000:
                raise ValueError('Outside exact ranking bounds')
            return np.ascontiguousarray(np.rint(x.astype(float)*4096), dtype=np.int64)
        x, y = quantize(a), quantize(b)
        # (2*1000*4096)^2 * 65536 < 2**63, even in the worst case.
        if self.torch is not None:
            gpu = self.torch
            delta = gpu.from_numpy(x).to('cuda') - gpu.from_numpy(y).to('cuda')[:, None]
            scores = (delta*delta).sum(dim=2).cpu().numpy()
        if self.torch is None or self.verify:
            reference = np.square(x-y[:, None]).sum(2)
            if self.torch is not None:
                np.testing.assert_array_equal(reference, scores, strict=True)
            else:
                scores = reference
        self.seconds += perf_counter()-t
        self.count += scores.size
        return scores


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    module = _module(study)
    if type(n) is not int or n < 16 or n % 16:
        raise ValueError('Expected a positive multiple of 16')
    guard()
    start = perf_counter()
    core = fixture(base, n, torch, verify)
    tick = perf_counter()
    rank = Ranker(torch, verify)
    totals, model = module.run(study, base, n, rank, guard, trace=trace)
    stop = perf_counter()
    guard()
    count = core['count']+rank.count
    if (rank.count <= 0 or count != comparisons(study)*n
            or totals.keys() != groups(study).keys()
            or any(set(totals[g]) != set(arms) for g, arms in groups(study).items())):
        raise ValueError('Incomplete block')
    scores = []
    for g, arms in groups(study).items():
        for a in arms:
            v, size = (totals[g][a][k] for k in ('correct', 'n'))
            if type(v) is not int or type(size) is not int or size < 1 or not 0 <= v <= size:
                raise ValueError('Invalid counts')
            scores.append(v)
    times = dict(fit=stop-tick-rank.seconds, planning=rank.seconds, other=tick-start)
    return dict(study=study, base=base, per_condition=n, comparisons=count,
                model=model, scores=scores, totals=totals, core=core), times


def accumulate(progress, record):
    study = progress.setdefault('study', record['study'])
    totals = record['totals']
    if (record['study'] != study or record['scores'] !=
            [totals[g][m]['correct'] for g, methods in groups(study).items() for m in methods]):
        raise ValueError('Block scores disagree')
    for g, pairs in contrasts(study).items():
        for left, right in pairs:
            a, b = totals[g][left], totals[g][right]
            key = f'{g}/{left}-{right}'
            stat = progress['paired'].setdefault(key, Counter())
            if a['n'] != b['n'] or (stat and stat['n'] != stat['blocks']*a['n']):
                raise ValueError('Unmatched block counts')
            delta = a['correct'] - b['correct']
            stat.update(blocks=1, gain=delta, squares=delta**2, n=a['n'],
                        wins=int(delta > 0), ties=int(delta == 0))
    _merge(progress['totals'], totals)
    progress['completed'] += 1
    progress['scores'].append(record['scores'])
    progress['signatures'].append(fingerprint(record['core']))


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                block_digests=progress['signatures'],
                score_columns=columns(progress['study']) if progress['completed'] else [],
                block_scores=progress['scores'], totals=progress['totals'],
                rates={g: {m: round(t['correct']/t['n'], 8) for m, t in arms.items()}
                       for g, arms in progress['totals'].items()},
                paired={name: _paired(row) for name, row in progress['paired'].items()})
