"""Independent post-score local equivalence check for the 16 saved 107 both8 graphs.

Enumerate both commands and every ternary assignment to seven cells. If an
extra question occurs, expand all three possible answers consistently. Only
the direction vectors from the record reach the reference rule. No training
code, project evaluator, trajectory generator or simulator is called.
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def _check(ok):
    if not ok:
        raise ValueError('Invalid 107 traffic record')


def _digest(data):
    raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return sha256(raw.encode()).hexdigest()


def _reference(query, a, b):
    """a and b are signed linear offsets for this action in a 13 by 13 window."""
    center = query[84]
    if center == 0:
        # An empty site accepts exactly one proposal.
        arrives_a = query[84-a] == 1
        arrives_b = query[84-b] == 2
        if arrives_a == arrives_b:
            return 0
        return 1 if arrives_a else 2
    # A grain remains if its destination is occupied or if the other
    # material is proposing to move to the very same destination.
    step, competitor = (a, b) if center == 1 else (b, a)
    blocked = query[84+step] != 0 or query[84+step-competitor] == 3-center
    return center if blocked else 0


def _matches(nodes, ref, query, expected):
    if ref < 3:
        return ref == expected
    address, *children = nodes[ref-3]
    if address in query:
        return _matches(nodes, children[query[address]], query, expected)
    for symbol, child in enumerate(children):
        query[address] = symbol
        ok = _matches(nodes, child, query, expected)
        del query[address]
        if not ok:
            return False
    return True


def check_world(world):
    (ay, ax), (by, bx) = world['vectors']
    _check(max(map(abs, (ay, ax, by, bx))) <= 3 and ay*bx != ax*by)
    a, b = 13*ay+ax, 13*by+bx
    # The six neighbors are the two sources, the two destinations and
    # the other potential source for each of the two destinations.
    cols = [84+d for d in (0, a, -a, b, -b, a-b, b-a)]
    _check(len(set(cols)) == 7 and 0 <= min(cols) <= max(cols) < 169)
    model = world['models']['both8']
    nodes = model['nodes']
    _check(0 <= model['root'] < 3+len(nodes) and model['nbytes'] == 2+8*len(nodes))
    for i, (address, *edges) in enumerate(nodes):
        _check(0 <= address <= 169 and len(edges) == 3 and 0 <= min(edges) <= max(edges) < i+3)
    extra = {node[0] for node in nodes} - set(cols) - {169}
    misses = 0
    for cells in product(range(3), repeat=7):
        query = dict(zip(cols, cells, strict=True))
        for bit, sign in enumerate((-1, 1)):
            query[169] = bit
            expected = _reference(query, sign*a, sign*b)
            if not _matches(nodes, model['root'], query, expected):
                misses += 1
    return misses, len(extra)


def audit(row):
    r = row['result']
    _check(row['study'] == 107 and row['module'] == 'traffic' and not r['pilot']
           and r['seed'] == 20700000 and len(r['worlds']) == 16
           and row['sha256'] == _digest(r) and r['digest'] == _digest(r['worlds']))
    errors, extra = zip(*(check_world(w) for w in r['worlds']), strict=True)
    return dict(model='both8', cases_per_graph=2*3**7, total_cases=len(errors)*2*3**7,
                graphs=len(errors), exact_graphs=errors.count(0),
                graphs_reading_extra_inputs=sum(n>0 for n in extra),
                failed_cases_per_graph=list(errors))


if __name__ == '__main__':
    path = Path(__file__).resolve().parent.parent/'results/107-traffic/summary.json'
    result = audit(json.loads(path.read_bytes()))
    print(json.dumps(result, sort_keys=True))
    if result['exact_graphs'] != result['graphs']:
        raise SystemExit(1)
