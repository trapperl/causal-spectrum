"""Independently decode selector evidence and validate paired game scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb, gcd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'results/spectrum'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_laws(path):
    observed = distinct = shared = mixed = 0
    with path.open(encoding='ascii') as lines:
        def read():
            return tuple(map(int, next(lines).split()))

        check(read() == (1, 13), 'Unexpected format or projections')
        for _ in range(13):
            rows, classes = read()
            laws = [read() for _ in range(classes)]
            check(len(set(laws)) == classes, 'Duplicate equivalence classes')
            check(all(len(v) == 4 and min(v) >= 0 and gcd(*v) == 1 for v in laws),
                  'Invalid primitive distribution')
            observed += rows
            distinct += classes
            n = 0
            counts = [0] * 4
            peers = Counter()
            for _ in range(rows):
                delta, slot, scale = read()
                check(delta > 0 and 0 <= slot <= n and scale > 0, 'Invalid membership')
                if not slot:
                    n += 1
                    slot = n
                law = laws[slot - 1]
                peers[law] += 1
                counts = [v + x * scale for v, x in zip(counts, law, strict=True)]
            check(n == classes, 'Unreferenced distribution')
            check(counts == [5611245, 25423, 167646, 3052], 'Inconsistent continuation counts')
            shared += sum(c for c in peers.values() if c > 1)
            mixed += sum(c for v, c in peers.items() if c > 1 and v[0] and sum(v[1:]))
        check(not lines.read().strip(), 'Trailing data')
    print(observed, 'contexts,', distinct, 'classes,', shared, 'shared,', mixed, 'mixed and shared')


def signs(differences):
    wins = sum(v > 0 for v in differences)
    losses = sum(v < 0 for v in differences)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return wins, losses, len(differences) - n, min(1, 2 * tail / (1 << n))


def score(row, outcomes):
    check(set(outcomes) <= {-1, 0, 1}, 'Unexpected outcome')
    wins = outcomes.count(1)
    draws = outcomes.count(0)
    losses = outcomes.count(-1)
    check([row[k] for k in ('wins', 'draws', 'losses', 'points')] ==
          [wins, draws, losses, wins + draws/2], 'Inconsistent score')


def check_suite(name, data):
    original = name == 'original'
    ledger = json.loads((BASE / 'echo' / ('games-practice.json' if original else 'fresh-games.json')).read_text())
    games = ledger['games'] if original else ledger['spectrum']
    records, human = data['records'], data['forecasts']
    reference = [g['side'] * g['winner'] for g in games if g['opponent'] in ('watch', 'greedy')]
    check(records['tree']['outcomes'] == reference, 'Archived tree results changed')
    for row in records.values():
        results = row['outcomes']
        check(len(results) == 512, 'Wrong game count')
        score(row, results)
        score(row['against']['watch'], results[:256])
        score(row['against']['greedy'], results[256:])
    sessions = human['perGame']
    check(len(sessions) == len({g['id'] for g in sessions}) == 256, 'Wrong human-game count')
    for selector, row in human['rows'].items():
        check(sum(g[selector] for g in sessions) == row['correct'] and
              sum(g['n'] for g in sessions) == row['n'], 'Wrong move count')
    for rival in ('tree', 'local'):
        diff = [a - b for a, b in zip(records['grouped']['outcomes'], records[rival]['outcomes'], strict=True)]
        blocks = [sum(diff[i] for i in [k, k+1, k+256, k+257])/2 for k in range(0, 256, 2)]
        saved = data['paired'][rival]
        wins, losses, ties, p = signs(blocks)
        check(saved['diff'] == blocks and abs(saved['p'] - p) < 1e-12 and
              (wins, losses, ties) == (saved['wins'], saved['losses'], saved['ties']),
              'Paired opening comparison failed')
        print(name, 'grouped vs', rival, 'openings', wins, losses, ties, p,
              'human games', *signs([g['grouped'] - g[rival] for g in sessions]))


def main(out):
    report = json.loads((out / 'choice-scores.json').read_text())
    for key, path in [('choice', out/'choice.txt'), ('echo', BASE/'echo/model.json'),
                      ('opponent', BASE/'board/model.json')]:
        check(sha256(path.read_bytes()).hexdigest() == report[key+'Hash'], 'Checkpoint digest mismatch')
    verify_laws(out/'choice.txt')
    for name in ('original', 'fresh'):
        check_suite(name, report[name])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', type=Path, default=BASE/'rail')
    main(parser.parse_args().out)
