"""A fresh process receives only learned tables, start states and upcoming actions."""
from pathlib import Path
import sys

import numpy as np

from logic_rules import advance, load


def replay(bank, start, actions, distractors):
    state = start
    for t, commands in enumerate(actions.T):
        state = advance(bank, state, commands, distractors[t])
    return state


def main():
    model, queries, dest = map(Path, sys.argv[1:])
    bank = load(model)
    with np.load(queries, allow_pickle=False) as q:
        assert set(q.files) == {'start', 'actions', 'distractors'}
        result = replay(bank, q['start'], q['actions'], q['distractors'])
    np.save(dest, result, allow_pickle=False)


if __name__ == '__main__':
    main()
