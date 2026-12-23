"""Audit active experiments independently of the planner in physical coordinates.

A graph vertex packs two possible physical states as 8*changed + stationary.
The two sensor faults act on the same stationary system but differ in where
the reversal occurs. Search all reachable vertices and check every chosen
experiment against the shortest separating distance for the live hypotheses.
"""
import argparse
from pathlib import Path

import numpy as np

from evidence_world import table
from logic_rules import load
from probe_cases import cases
from probe_world import menus, physical_moves
from recovery_verify import key
from sense_world import SEEDS


MODES = {'output': (0, 1), 'frame': (0, 2), 'three': (0, 1, 2), 'anchored': (0, 1, 2)}
PAIRS = np.triu_indices(3, 1)
UNREACHABLE = 64


def graph(seed):
    """Edges for each physical action and readings for each gate, vertex and cause."""
    changed, fixed = np.divmod(np.arange(64), 8)
    moves = physical_moves(seed)
    edges = 8*moves[:, changed] + moves[:, fixed]
    response = table(seed).T
    readings = np.stack([response[:, changed], 1-response[:, fixed], response[:, 7-fixed]],
                        axis=2)
    return edges, readings


def distances(edges, readings, menu, gate, start):
    """Breadth-first distances to all 64 state pairs, then to each disagreement."""
    rows = np.arange(len(menu))
    dist = np.full((len(menu), 64), UNREACHABLE, np.int16)
    dist[rows, start] = 0
    i, vertex = rows, start
    for depth in range(1, 64):
        children = edges[menu[i], vertex[:, None]]
        r, j = np.nonzero(dist[i[:, None], children] == UNREACHABLE)
        if not len(r):
            break
        dist[i[r], children[r, j]] = depth
        i, vertex = np.nonzero(dist == depth)
    a, b = PAIRS
    different = readings[:, :, a] != readings[:, :, b]
    return np.where(different[gate], dist[:, :, None], UNREACHABLE).min(axis=1)


def check_mode(trace, mode, causes, menu, edges, readings, distance, start, actual, gate, noise):
    n, h = len(gate), len(causes)
    words, bits, choice = (trace[mode+'_'+field] for field in ('words', 'bits', 'choice'))
    assert words.shape == (n, h, 2, 64) and words.dtype.kind == 'i'
    assert bits.shape == (n, h, 2, 5) and bits.dtype.kind == 'i'
    assert choice.shape == (n, h) and choice.dtype.kind == 'i'
    # All copies have the same opening. The second plan can depend only
    # on the first readings. It cannot depend on the hidden cause.
    for j in range(h):
        for k in range(j):
            np.testing.assert_array_equal(words[:, j, 0], words[:, k, 0])
            same = (bits[:, j, 0] == bits[:, k, 0]).all(axis=1)
            np.testing.assert_array_equal(words[same, j, 1], words[same, k, 1])
    truth = np.broadcast_to(causes, (n, h))
    live = np.zeros((n, h, 3), bool)
    live[:, :, list(causes)] = True
    experiments = moves = 0
    for t in range(2):
        a, b = PAIRS
        eligible = live[:, :, a] & live[:, :, b]
        shortest = np.where(eligible, distance[:, None], UNREACHABLE).min(axis=2)
        use = shortest != UNREACHABLE
        # The logged gate never separates these hypotheses without an action.
        assert np.all(shortest > 0)
        lengths = np.where(use, shortest, 0)
        word = words[:, :, t]
        np.testing.assert_array_equal(word != -1, np.arange(64) < lengths[:, :, None])
        experiments += int(use.sum())
        moves += int(lengths.sum())

        # Reset both the planner's hypothetical system and the physical one.
        planned = np.broadcast_to(start[:, None], (n, h)).copy()
        physical = np.broadcast_to(actual[:, None], (n, h)).copy()
        for step in range(int(lengths.max())):
            i, j = np.nonzero(lengths > step)
            action = word[i, j, step]
            assert np.all((menu[i] == action[:, None]).any(axis=1))
            planned[i, j] = edges[action, planned[i, j]]
            physical[i, j] = edges[action, physical[i, j]]

        i, j = np.nonzero(use)
        predicted = readings[gate[i], planned[i, j]]
        remaining = live[i, j]
        for bit in (0, 1):
            assert np.all(((predicted == bit) & remaining).any(axis=1))

        observed = readings[gate[i], physical[i, j], truth[i, j]]
        draws = observed[:, None] ^ noise[i, t]
        expected = np.full((n, h, 5), -1, np.int8)
        expected[i, j] = draws
        np.testing.assert_array_equal(bits[:, :, t], expected)
        majority = draws.sum(axis=1) >= 3
        live[i, j] &= predicted == majority[:, None]

    assert np.all(live.any(axis=2))
    np.testing.assert_array_equal(trace[mode+'_remaining'], live @ [1, 2, 4])
    selected = np.where(live.sum(axis=2) == 1, live.argmax(axis=2), -1)
    np.testing.assert_array_equal(choice, selected)
    return dict(n=n*h, correct=int((selected == truth).sum()),
                wrong=int(((selected >= 0) & (selected != truth)).sum()),
                withheld=int((selected < 0).sum()), experiments=experiments, moves=moves)


def verify_seed(seed, trace):
    d = cases(seed)
    for field in ('rows', 'actual', 'apparent', 'gate', 'pair', 'deferred'):
        np.testing.assert_array_equal(trace[field], d[field], err_msg=field)
    n = len(d['gate'])
    extra = np.random.default_rng([88405, seed]).integers(9, 12, size=n)
    menu = np.column_stack([menus(seed, n), extra])
    noise = np.random.default_rng([88406, seed]).integers(100, size=(n, 2, 5)) < 10
    np.testing.assert_array_equal(trace['menu'], menu)
    np.testing.assert_array_equal(trace['noise'], noise)

    inverse = np.argsort(key(seed)[1])
    apparent = inverse[d['apparent']]
    current = inverse[d['actual']]
    start, actual = 8*apparent + (7-apparent), 8*current + (7-current)
    edges, readings = graph(seed)
    paths = {k: distances(edges, readings, menu[:, :k], d['gate'], start) for k in (3, 4)}
    # With reversible actions only, input reversal commutes with every word.
    assert np.all(paths[3][:, 1] == UNREACHABLE)
    result = {}
    for mode, causes in MODES.items():
        k = 4 if mode == 'anchored' else 3
        result[mode] = check_mode(trace, mode, causes, menu[:, :k], edges, readings,
                                  paths[k], start, actual, d['gate'], noise)
    return result


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O to enable all verification checks')
    totals = {mode: {} for mode in MODES}
    for seed in SEEDS:
        with np.load(out / f'traces-{seed}.npz', allow_pickle=False) as trace:
            results = verify_seed(seed, trace)
        for mode, counts in results.items():
            for field, value in counts.items():
                totals[mode][field] = totals[mode].get(field, 0) + value
    saved = load(out / 'probe.json')['totals']
    for mode, counts in totals.items():
        for field, value in counts.items():
            assert saved[mode][field] == value, (mode, field, value, saved[mode][field])
        print('Verified', mode, counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('probe-results'))
    verify(parser.parse_args().out)
