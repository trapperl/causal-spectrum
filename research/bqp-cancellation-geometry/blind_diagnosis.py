"""Post-scoring diagnosis only. This does not change any frozen prediction."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from blind_scaling import dataset, dense, fingerprint, WIDTH
from proof_audit import audit, check
from invariant_spaces import Plan


def main():
    raw = open('blind_predictions.json', 'rb').read()
    assert sha256(raw).hexdigest() == open('blind_predictions.sha256').read().split()[0]
    counts = Counter()
    for row, (n, i, depth, g, o) in zip(json.loads(raw), dataset()):
        assert fingerprint(g, o) == row['instance']
        if row['pred'] != 'UNRESOLVED':
            continue
        p = dense(g, n, o)
        if F(1, 3) < p < F(2, 3):
            continue
        plan = Plan(g, o, width=WIDTH, limit=None)
        report, proof = audit(plan)
        assert report == check(g, o, proof, width=WIDTH, limit=None)
        counts[report['verdict']] += 1
        counts['exact extrema'] += report['tight']
        counts['originally capped'] += row['unexpanded'] > 0
        print('wires', n, 'case', i, 'actual', p, 'uncapped', report['inner'],
              report['verdict'])
    print(dict(counts))


if __name__ == '__main__':
    main()
