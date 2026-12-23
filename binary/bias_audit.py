"""Exploratory follow-up on short sequences after inspecting the long tests."""
import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from bias_policy import READ, KEEP, REVERSE
from bias_source import DEFAULT, NEAR
from discovery_policy import output
from logic_rules import load
from reuse_world import target


WORDS = [w for size in range(5) for w in product(range(3), repeat=size)]


def screen(rule, model, votes):
    """Flag a deterministic commitment contradicted by two new majorities."""
    ending = tuple(reversed(model['ending']))
    conflicts = []
    for w, pair in zip(WORDS, votes, strict=True):
        matches = ending and len(w) >= len(ending) and w[-len(ending):] == ending
        action = model['action'] if matches else KEEP
        if action == READ:
            continue  # No deterministic commitment here.
        guess = output(rule, w) ^ (action == REVERSE)
        if pair[0] != guess and pair[1] != guess:
            conflicts.append(''.join('ABC'[a] for a in w))
    return conflicts


def run(out):
    records = {(f, r['seed'], r['index']): r['rule']
               for f, p in [('near', NEAR), ('pair', DEFAULT)] for r in load(p)
               if r['misses'] <= 1}
    totals, flagged = {}, []
    with gzip.open(out/'exceptions.jsonl.gz') as traces:
        for t in map(json.loads, traces):
            f, s, i = t['family'], t['seed'], t['index']
            rule = records.pop((f, s, i))
            truth = target(f, s, i)
            labels = np.array([output(truth, w) for w in WORDS])
            rng = np.random.default_rng([88704, s, i])
            errors = (rng.random((len(WORDS), 2, 21)) < .2).sum(axis=2) >= 11
            votes = labels[:, None] ^ errors
            for budget, result in t['results'].items():
                hits = screen(rule, result['model'], votes)
                correct = result['counts']['exact']
                key = f+'_'+budget
                totals.setdefault(key, Counter()).update(
                    tested=1, exact=correct, flagged3=int(any(len(w) <= 3 for w in hits)),
                    flagged4=int(bool(hits)), false_flags=correct*int(bool(hits)))
                if hits:
                    flagged.append(dict(group=key, seed=s, index=i, first=hits[0]))
    if records:
        raise ValueError('Missing exception trials')
    report = dict(settings=dict(max_length=4, words=len(WORDS), panels=2,
                  readings_per_panel=21, flip_percent=20, exploratory=True),
                  totals=totals, flagged=flagged)
    (out/'short.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
