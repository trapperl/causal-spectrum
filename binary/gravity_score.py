"""Evaluate the stored model and export the first paired runs for an offline viewer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

import gravity_check as test


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False)+'\n')


def paired(log, last):
    return log[:last[0]+1, 0].round(8).tolist()


def example(arm, s, log, last, frozen):
    changes = arm != 'normal'
    hit = int(s.hit[0])
    title = {'reverse': 'Full reversal', 'partial': 'Weaker reversal', 'normal': 'No change'}[arm]
    site = 'tip' if s.site[0] else 'elbow'
    return dict(label=title, notes=f'Both receive the same test taps. A shove hits the {site} at '
                f'{hit/50:.2f} s if the run is still active. Each recording stops on a missed hold.',
                change=int(s.change[0]) if changes else None, back=int(s.back[0]) if changes else None,
                end=test.END, hit=hit, adaptive=paired(log, last), frozen=frozen)


def score(out, n=test.N, seed=test.SEED):
    start = process_time()
    out.mkdir(exist_ok=True, parents=True)
    raw = test.MODEL.read_bytes()
    rows, runs = {}, []
    for arm in test.ARMS:
        s, log, causes, last, reason = test.run(json.loads(raw), arm, n, seed)
        measures = test.measures(arm, s, log, causes, last, reason)
        rows[arm] = {k: v.tolist() for k, v in measures.items()}
        if arm in ('reverse', 'normal', 'partial'):
            runs.append(example(arm, s, log, last, []))
        if arm in ('frozen', 'normal_frozen', 'partial_frozen'):
            runs[-1]['frozen'] = paired(log, last)
            save(out/'replay.json', dict(runs=runs))
        print(arm, 'held', int(sum(reason == 0)), 'retained', int(measures['retained'].sum()),
              'CPU s', round(process_time()-start, 2), flush=True)
    schedule = {k: getattr(s, k).tolist() for k in ('change', 'back', 'hit', 'reverse', 'weaker')}
    save(out/'scores.json', dict(seed=seed, n=n, sha256=sha256(raw).hexdigest(),
                                 schedule=schedule, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=test.BASE/'gravity')
    score(parser.parse_args().out)
