"""Exploratory after scoring. Rebuild only the frozen forest policy and locate misses."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import run130
import study130 as s


def batch(e, table):
    # No access to the class or to future commands at the point of choice.
    k, x = s.calibration(e)
    prior, _ = s.model.infer(k, x, table)
    b, q, _ = s.solver.design(~k, s.model.utility(prior))
    extra, obs = s.observe(q, s.m.step_np(q, e.labels, b), b)
    prob, _ = s.model.infer(k | extra, x | obs, table)
    links = prob >= s.model.Q//2
    if not np.array_equal(links & (k | extra), e.labels & (k | extra)):
        raise ValueError('False reading')
    # Scorer-only grouping and step-by-step replay.
    d = e.labels[..., 0] ^ e.labels[..., 1]
    constant = d.all((1, 2)) | ~d.any((1, 2))
    actual = guess = e.start
    first = np.zeros(len(b), int)
    errors = np.zeros_like(first)
    for step, cmd in enumerate(e.commands.T, 1):
        actual = s.m.step_np(actual, e.labels, cmd)
        guess = s.m.forecast_np(guess, links, cmd)
        misses = (actual != guess).sum((1, 2))
        errors += misses
        first[(first == 0) & (misses > 0)] = step
    wrong = (links != e.labels).sum((1, 2, 3))
    return constant, dict(errors=errors, last=misses, link_errors=wrong, path=first == 0,
                          map_exact=wrong == 0, first=first, vertical=b)


def main(out):
    score = json.loads((out/'summary.json').read_bytes())['result']
    table = run130.load(out/run130.WEIGHTS)
    if sha256(table.tobytes()).hexdigest() != score['table_sha256']:
        raise ValueError('Wrong fitted model')
    groups = {}
    for split in s.FINAL:
        total = Counter()
        for i in range(s.TEST_BATCHES):
            constant, rows = batch(s.episode(split, i), table)
            labels = {'global': constant, 'smooth': ~constant}
            if split == 'transfer':
                labels = {'voronoi': np.ones_like(constant)}
            for key, selected in labels.items():
                row = groups.setdefault(key, Counter())
                row['worlds'] += int(selected.sum())
                for metric, data in rows.items():
                    if metric == 'first':
                        row.update({'first_'+str(t): int(v) for t, v in enumerate(
                            np.bincount(data[selected], minlength=17)) if t})
                    else:
                        n = int(data[selected].sum())
                        row[metric] += n
                        total[metric] += n
        recorded = score['test'][split]
        for k in ('errors', 'last', 'link_errors', 'path'):
            if total[k] != recorded['totals']['forest'][k]:
                raise ValueError('Scores differ')
        if total['vertical'] != recorded['geometry']['forest']['vertical']:
            raise ValueError('Different commands')
    return dict(table=score['table_sha256'], exploration='Post-score, same forest policy', groups=groups)


if __name__ == '__main__':
    destination = Path(__file__).resolve().parents[1]/'results/130-forest'
    print(json.dumps(main(destination), indent=2))
