"""160. Independent artificial baseline and exact 159 replay gates."""

from copy import deepcopy
import json
from pathlib import Path

import distill158_roles as old
import distill158_score as scoring
from distill158_deploy import require
import distill159_inputs as inputs
import distill159_roles as prior

REF = {'T': 'mean', 'D': 'direct_mean', 'U': 'U'}
FIELDS = ('pair_totals', 'joint_total', 'total')
REV159 = 'd6f25cfb879e3fc7a3c739682799a2348f63dc4a'


def reference(scores):
    result = {}
    for arm, key in REF.items():
        record = scores['arms'][key]
        require(len(record['pair_totals']) == 6 and sum(record['pair_totals']) == record['total'],
                'bad reference totals')
        result[arm] = {k: record[k] for k in FIELDS}
    return result


def published():
    directory = Path(__file__).resolve().parents[1] / 'results/159-grouping'
    replay, main = (json.loads((directory / p).read_bytes()) for p in ('replay.json', 'summary.json'))
    require(all(x['revision'] == REV159 and x['synthetic'] is False for x in (replay, main))
            and replay['gate']['exact_match'] and main['replay_verified']
            and replay['fold'] == 3 and [r['fold'] for r in main['rotations']] == [0, 1, 2],
            'wrong 159 revision or stages')
    refs = {}
    for r, n in zip([*main['rotations'], replay], (2573, 2573, 2572, 2572), strict=True):
        require(r['scores']['originals'] == n and r['forecasts_frozen'], 'reference coverage')
        refs[r['fold']] = reference(r['scores'])
    refs['pooled'] = reference(main['pooled'])
    require([refs[3][a]['total'] for a in REF] ==
            [21894080578508, 22105623801803, 22045802706648], 'wrong replay reference')
    for a in REF:
        for k in (*range(6), 'total', 'joint_total'):
            def field(f):
                r = refs[f][a]
                return r['pair_totals'][k] if isinstance(k, int) else r[k]
            require(sum(field(f) for f in (0, 1, 2)) == field('pooled'), 'wrong pooled reference')
    return refs


def artificial(stream, manifest, fold=3):
    """Original 159 reader, 158 rational clustering and original 158 loss."""
    require(manifest.synthetic, 'artificial inputs only')
    addr, soft, actual, _ = inputs.training(stream, manifest, fold)
    support, t, raw = prior._evidence(addr, soft, actual)
    d = {u: prior._pooled(r) for u, r in raw.items()}
    groups = {'U': tuple((u,) for u in sorted(raw))}
    for name, rows in [('T', t), ('D', d)]:
        initial, _ = old._exact(rows, support)
        groups[name] = old._cluster(initial, rows, support, 'mean')
    _, test = inputs.evaluation(stream, manifest, fold)
    held = inputs.truth(stream, manifest, fold)
    arms = {}
    for arm, key in REF.items():
        route, rows = prior._deploy(groups[arm], raw, addr, actual)
        answers = [rows[route[u]] for u in test]
        per_source = [[0]*scoring.WIDTH for _ in manifest.folds[fold]]
        arms[key], _ = scoring._arm(answers, held, scoring.ARMS.index('fixed'), per_source, None)
    return reference(dict(arms=arms))


def verify(scores, expected, stage):
    for arm in REF:
        for k in FIELDS:
            require(scores['arms'][arm][k] == expected[arm][k],
                    f'159 mismatch at {stage} in {arm} {k}')
    return dict(exact_match=True, fields_per_arm=8, arms=list(REF), stage=stage)


def checks():
    target = published()[3]
    sample = dict(arms=deepcopy(target))
    verify(sample, target, 3)
    for arm in REF:
        for key in (*range(6), 'total', 'joint_total'):
            bad = deepcopy(sample)
            row = bad['arms'][arm]
            if isinstance(key, int):
                row['pair_totals'][key] += 1
            else:
                row[key] += 1
            try:
                verify(bad, target, 3)
            except ValueError:
                continue
            raise AssertionError('gate accepted a corrupted metric')
