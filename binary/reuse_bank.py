"""Freeze accepted corrections from previous discovery runs for later reuse."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from discovery_equiv import _tables
from sense_world import SEEDS

DEFAULT = Path(__file__).with_name('reuse-results') / 'bank.json'


def canonical(rule):
    """Merge states with identical future behavior, preserving action order."""
    edges, bits = _tables(rule)
    # Breadth-first traversal in action order gives each reachable state a
    # shortest access sequence. Ignore state names and unreachable states.
    reachable = [0]
    seen = {0}
    for u in reachable:
        for v in edges[u]:
            if v not in seen:
                seen.add(v)
                reachable.append(v)

    classes = {u: bits[u] for u in reachable}
    count = len(set(classes.values()))
    while True:
        refined, names, representatives = {}, {}, []
        for u in reachable:
            signature = classes[u], tuple(classes[v] for v in edges[u])
            if signature not in names:
                # The first member of a class in the traversal also has its
                # shortest, lexicographically first access sequence.
                names[signature] = len(names)
                representatives.append(u)
            refined[u] = names[signature]
        classes = refined
        if len(names) == count:
            break
        count = len(names)
    return {'next': [[classes[v] for v in edges[u]] for u in representatives],
            'out': [bits[u] for u in representatives]}


def build(source):
    """One entry per behavior, ranked by distinct worlds, then frequency."""
    counts = {}
    for seed in SEEDS:
        path = Path(source) / f'traces-{seed}.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                model = json.loads(line)['model']
                if model['status'] == 'new':
                    rule = canonical(model['rule'])
                    key = json.dumps(rule, separators=(',', ':'), sort_keys=True)
                    counts.setdefault(key, Counter())[seed] += 1
    entries = []
    for key in sorted(counts, key=lambda k: (-len(counts[k]), -sum(counts[k].values()), k)):
        freq = counts[key]
        entries.append(dict(rule=json.loads(key), count=sum(freq.values()), worlds=sorted(freq)))
    return dict(n=sum(e['count'] for e in entries), entries=entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    bank = build(args.source)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(bank, separators=(',', ':'), sort_keys=True)+'\n')
    print('Accepted', bank['n'], 'rules with', len(bank['entries']), 'distinct behaviors.')
