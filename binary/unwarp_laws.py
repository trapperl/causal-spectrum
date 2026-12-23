"""Exploratory question after 036. Can an observed quartic be written as a
quadratic in two simpler coordinates? Check existing equations directly,
then test the original search on a fresh, matched stress panel.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from batch_experiment import Ranker
from glide_verify import _read
from trio_math import _warps, certified, _propose, _warp_pairs, _poly
from trio_polynomial import lift, expansion


def reduce_degree(weights):
    """Allow either coordinate to shift by a multiple of the other squared.

    The candidate shift comes from the ratio between a cubic term and
    the corresponding square. Check all twelve coefficients exactly.
    """
    if len(weights) != 12 or not any(weights):
        return None
    answers = []
    for axis in ('y', 'x'):
        # Reverse the powers within each degree to test x <-> y.
        w = list(weights) if axis == 'y' else [weights[i] for i in
                                             (2, 1, 0, 6, 5, 4, 3, 11, 10, 9, 8, 7)]
        a, b, c = w[:3]
        if not c:
            continue
        shift = Fraction(w[4], 2*c)
        if shift and [a, b, c, b*shift, 2*c*shift, 0, 0, c*shift**2, 0, 0, 0, 0] == w:
            answers.append((axis, shift))
    return answers[0] if len(answers) == 1 else None


def audit(summary):
    cfg = summary['identity']['settings']
    if (cfg['study'] != '036' or summary['status'] != 'complete'
            or len(summary['proofs']) != cfg['blocks']):
        raise ValueError('Expected a complete 036 result')
    trials, unique, counts = 0, set(), Counter()
    matches = set()
    for i, rows in enumerate(summary['proofs']):
        if len(rows) != cfg['machines']:
            raise ValueError('Missing evidence')
        raw = [list(map(int, row.split())) for row in rows]
        # Determine direction and shift from each proposal before looking up the map.
        decoded = [reduce_degree(row[1:13]) for row in raw]
        maps = _warps(cfg['base']+i*cfg['stride'], len(rows)).tolist()
        for row, answer, motion in zip(raw, decoded, maps):
            unique.add(tuple(motion))
            trials += 1
            if answer == ('y', Fraction(motion[4], 2)):
                counts['shift_correct'] += 1
            if not certified(motion, row[0], row[1:13]):
                continue
            counts['certified'] += 1
            if answer is not None:
                counts['simplified'] += 1
            if answer == ('y', Fraction(motion[4], 2)):
                counts['certified_and_correct'] += 1
                matches.add(tuple(motion))
    if counts['certified'] != summary['totals']['proved']['quartic']['correct']:
        raise ValueError('Different number of certified proposals')
    return dict(trials=trials, distinct_maps=len(unique), distinct_correct=len(matches),
                **{k: counts[k] for k in ('shift_correct', 'certified', 'simplified',
                                          'certified_and_correct')})


def stress(base=5500300, n=128):
    """One fresh set of paired maps. Keep the basis, grid and budget frozen."""
    initial = _warps(base, n)
    conditions = [('original', None, .0001, 0.), ('larger_shear', 3, .0001, 0.),
                  ('noisy_selection', None, .0001, .001), ('noisy_fit', None, .001, 0.)]
    results = {}
    for name, size, fitting, selection in conditions:
        maps = initial.copy()
        if size is not None:
            maps[:, 4] = size*np.sign(maps[:, 4])
        train = _warp_pairs(base, 36002, maps, 128, fitting)
        valid = _warp_pairs(base, 36003, maps, 64, selection)
        rates, coeffs, _ = _propose([_poly(x) for x in (*train, *valid)], Ranker(), 12)
        found, correct = 0, 0
        for m, rate, w in zip(maps.tolist(), rates.tolist(), coeffs.tolist()):
            passed = certified(m, rate, w)
            a = expansion(lift(12, 0, 0, 12, m[4]), w)
            b = expansion(lift(*m), w)
            if passed != (bool(a) and {key: rate*v for key, v in a.items()} ==
                          {key: 144*v for key, v in b.items()}):
                raise ValueError('Exact checks disagree')
            found += passed
            correct += reduce_degree(w) == ('y', Fraction(m[4], 2))
        results[name] = dict(certified=found, shift_correct=correct)
    return dict(base=base, systems=n, comparisons=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path(__file__).resolve().parents[1]/
                        'results/036-quartic-laws/summary.json')
    print(json.dumps(dict(main=audit(_read(parser.parse_args().summary)), stress=stress()), indent=2))
