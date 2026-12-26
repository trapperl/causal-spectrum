"""Reporting only. Recompute paired signs, clock errors and the clean-opening check."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import comb
import json
from pathlib import Path


BASELINE = Path(__file__).resolve().parents[1] / "results/spectrum/board"


def read(path, stem):
    return json.loads((path / (stem + '.json')).read_bytes())


def signs(differences):
    d = list(differences)
    wins, losses = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return dict(better=wins, worse=losses, ties=len(d)-n,
                p=min(1, 2*tail / (1 << n)))


def games(root, scores, original):
    old = {r['id']: r for r in original['perGame']}
    pairs = {}
    for a, b in [('watch', 'boardOnly'), ('watch', 'missing'), ('watch', 'shuffled'),
                 ('watch', 'textOnly'), ('practice', 'watch'),
                 ('watch', 'old-watch'), ('practice', 'old-practice')]:
        diff = [row[a] - (old[row['id']][b[4:]] if b.startswith('old-') else row[b])
                for row in scores['perGame']]
        pairs[a+' vs '+b] = dict(extra=sum(diff), **signs(diff))
    clean = {i for i, x in enumerate(scores['starts']['selected'])
             if x['id'] not in scores['starts']['selfOverlap']}
    def totals(path, stage, opponents):
        counts = Counter()
        for g in read(path, 'games-'+stage)['games']:
            if g['opponent'] in opponents and g['k'] in clean:
                counts[g['k']] += 1 + g['winner'] * g['side']
        assert set(counts) == clean
        return counts
    both = ['watch', 'greedy']
    rows = {k: totals(root, k, both) for k in ['watch', 'practice']}
    rows['original'] = totals(BASELINE, 'practice', both)
    rows['direct'] = totals(root, 'practice', ['practice'])
    comparisons = {k: signs(rows['practice'][i]-rows[k][i] for i in clean)
                   for k in ['watch', 'original']}
    comparisons['direct'] = signs(rows['direct'][i]-2 for i in clean)
    return dict(byGame=pairs, clean=dict(n=len(clean), scores={k:sum(v.values())/2 for k,v in rows.items()},
                                         comparisons=comparisons))


def timing(path):
    file = path/'clock.tsv'
    header, *lines = file.read_text().splitlines()
    labels = header.split()[3:]
    counts, delayed, errors = Counter(), Counter(), {k:Counter() for k in labels}
    correct = Counter()
    replay = [header]
    for line in lines:
        game, ply, y, *values = map(int, line.split())
        assert ply >= 2 and y in (0, 1)
        counts[game] += 1
        delayed[game] += y
        if game < 12:
            replay.append(line)
        for k, v in zip(labels, values, strict=True):
            assert 0 <= v <= 65536
            errors[k][game] += (v-y*65536)**2
            correct[k] += (v >= 32768) == y
    assert len(counts) == 256 and counts.total() == 16615
    (path/'replay.tsv').write_text('\n'.join(replay)+'\n')
    return dict(rows=counts.total(), positives=delayed.total(), correct=correct,
                sha256=sha256(file.read_bytes()).hexdigest(),
                brier={k: e.total() / (counts.total() * 65536**2) for k,e in errors.items()},
                jointAdvantage={k: signs(e[i]-errors['joint'][i] for i in counts)
                                for k,e in errors.items() if k != 'joint'},
                columns=['index','n','positive',*labels],
                squaredErrorUnitsByGame=[[i,counts[i],delayed[i],*[errors[k][i] for k in labels]]
                                         for i in sorted(counts)])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('results', type=Path)
    root = parser.parse_args().results
    out = games(root, read(root, 'scores'), read(BASELINE, 'scores'))
    out['timing'] = timing(root)
    (root/'analysis.json').write_text(json.dumps(out, separators=(',', ':'))+'\n')
    del out['timing']['squaredErrorUnitsByGame']
    print(json.dumps(out, indent=2))
