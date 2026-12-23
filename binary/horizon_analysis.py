"""Paired effects of resolution, history length and time in an imagined future."""
from math import sqrt
from statistics import mean, stdev

import numpy as np


def _estimate(values):
    return dict(mean=mean(values), se=stdev(values)/sqrt(len(values)))


def contrasts(rows, n, decode):
    """Use block means so repeated angles and paired trajectories stay together."""
    if len(rows) < 2 or len({r['study'] for r in rows}) != 1:
        raise ValueError('Need independent blocks from one study')
    steps = {'068': 8, '069': 32}[rows[0]['study']]
    first = 4 if steps == 8 else 24
    variants = ('compact', 'current', 'fine', 'rules')
    late = {k: [] for k in variants}
    early = {k: [] for k in variants}
    survival = {k: {str(t): 0 for t in range(8, steps+1, 8)} for k in variants}
    for row in rows:
        truth = decode(row['observed'], n, steps)
        for name in variants:
            errors = np.abs(decode(row['predictions'][name], n, steps)-truth)
            late[name].append(float(errors[:, first:].mean()))
            early[name].append(float(errors[:, 4:8].mean()))
            lost = errors.reshape(n//2, 2, steps, 2).max(axis=(1, 3)) > 100
            for t in range(8, steps+1, 8):
                survival[name][str(t)] += int((~lost[:, :t].any(axis=1)).sum())

    def difference(a, b):
        return [x-y for x, y in zip(a, b, strict=True)]

    one = difference(late['current'], late['compact'])
    four = difference(late['rules'], late['fine'])
    result = dict(resolution_gain_one=_estimate(one), resolution_gain_four=_estimate(four),
                  history_gain_eight=_estimate(difference(late['current'], late['rules'])),
                  history_gain_32=_estimate(difference(late['compact'], late['fine'])),
                  interaction=_estimate(difference(four, one)),
                  whole_path_through=survival)
    if steps == 32:
        result['growth'] = {k: _estimate(difference(late[k], early[k])) for k in variants}
    return result
