"""Freeze the original transfer proposals before observing any new context."""
import argparse
import json
from pathlib import Path

import numpy as np

from discovery_policy import output
from logic_rules import load
from reuse_bench import BANK, draw, fresh, tasks
from reuse_policy import Library, check
from reuse_world import target


DEFAULT = Path(__file__).with_name('bias-results') / 'memories.json'
NEAR = DEFAULT.with_name('near.json')
OUTPUTS = {'pair': DEFAULT, 'near': NEAR}


def _proposal(library, seed, index, family='pair'):
    """Replay the active arm of reuse_bench.trial with its original noise."""
    truth = target(family, seed, index)

    def ask(word):
        rng = draw(seed, index, word, 1)
        flipped = sum(rng.randrange(10) == 0 for _ in range(7)) >= 4
        return output(truth, word) ^ int(flipped)

    order = np.random.default_rng([88605, seed, index]).permutation(len(library.pool))
    candidate = library.choose(ask, order, budget=24)
    # The omitted baseline probes excluded no validation draws for these
    # 100 pairs and their exception twins, verified against the original traces.
    seen = {word for word, _ in candidate['queries']}
    rng = np.random.default_rng([88606, seed, index])
    validation = [(w, ask(w)) for w in fresh(rng, seen, 16, 22, 24)]
    rule = candidate['rule']
    return dict(seed=seed, index=index, spec=list(candidate['spec']),
                misses=check(rule, validation), rule=rule)


def build(family='pair'):
    """Keep every proposal in task order, including rejected ones."""
    if family not in OUTPUTS:
        raise ValueError('Expected pair or near')
    bank = load(BANK)
    library = Library(bank)
    return [_proposal(library, seed, index, family)
            for seed, index, kind, _ in tasks(bank) if kind == family]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=OUTPUTS, default='pair')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    records = build(args.family)
    out = args.out or OUTPUTS[args.family]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, separators=(',', ':')) + '\n')
    print(f'Wrote {len(records)} proposals to {out}')
