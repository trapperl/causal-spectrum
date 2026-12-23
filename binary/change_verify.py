"""Independently replay change attribution in the simulator's physical coordinates.

Use physical wiring, enumerated one-switch paths and a separate segment optimizer.
It does not call the learner, its change decoder, or its metric functions.
"""
import argparse
from pathlib import Path

import numpy as np

from defer_world import stream
from evidence_world import table
from logic_rules import load
from recovery_verify import key
from sense_world import SEEDS
from source_world import groups, sample

TICKS = np.arange(16)


def support(seed, first, reports, unit):
    """Recompute signed votes against the provisional physical state."""
    device, sensor, bit = np.moveaxis(reports, -1, 0)
    response = table(seed)
    expected = response[first[:, None, None], sensor]
    assert np.all(expected != response[7 - first[:, None, None], sensor])
    votes = np.where(bit == expected, 1, -1)
    if unit == 'device':
        return votes.sum(axis=2)
    assert unit == 'group'
    labels = np.asarray(groups(seed))
    source = labels[device]
    return sum(np.sign(np.where(source == j, votes, 0).sum(axis=2))
               for j in np.unique(labels))


def opening(seed, saved=None):
    data = stream(seed, 'train', 4, 61) if saved is None else stream(seed)
    state = data['factors'] @ [4, 2, 1]
    initial = data['initial'][:, None, :, :]
    raw = support(seed, state, initial, 'device')[:, 0]
    strength = support(seed, state, initial, 'group')[:, 0]
    rows = np.flatnonzero(abs(strength) < 2)
    truth = state[rows]
    first = np.where(raw[rows] > 0, truth, 7 - truth)
    if saved is None:
        return first, truth
    _, lookup = key(seed)
    pair = np.sort(np.column_stack([lookup[truth], lookup[7 - truth]]), axis=1)
    margin = strength[rows] * np.where(pair[:, 1] == lookup[truth], 1, -1)
    for name, value in [('rows', rows), ('pair', pair), ('truth', lookup[truth]),
                        ('first', lookup[first]), ('margin', margin)]:
        np.testing.assert_array_equal(saved[name], value, err_msg=name)
    return first, truth


def replay(seed, states, split):
    """Reproduce all device orders, sensor choices and noise from the sampler."""
    reports = []
    for t, state in enumerate(states.T):
        factors = (state[:, None] >> [2, 1, 0]) & 1
        draws = sample(seed, factors, (split << 64) | (88301 << 32) | t)
        devices = draws['order'][:, :3]
        sensor = np.take_along_axis(draws['sensor'], devices, axis=1)
        bits = np.take_along_axis(draws['bits'], devices, axis=1)
        reports.append(np.stack([devices, sensor, bits], axis=2))
    return np.stack(reports, axis=1)


def path_scores(votes):
    """Compare the best of each class, breaking within-class ties at earliest k."""
    n = len(votes)
    scores = np.zeros((n, 4), dtype=int)
    times = np.zeros_like(scores)
    for code in range(4):
        sign = 1 if code < 2 else -1
        if code % 2:
            paths = [sign * np.where(TICKS < k, 1, -1) for k in range(2, 15)]
            values = np.stack([(votes * path).sum(axis=1) for path in paths], axis=1)
            scores[:, code] = values.max(axis=1)
            times[:, code] = 2 + values.argmax(axis=1)
        else:
            scores[:, code] = (votes * sign).sum(axis=1)
    return scores, times


def enumerate_paths(votes, policy):
    scores, times = path_scores(votes)
    scores[:, 1::2] -= policy['penalty']
    n = len(votes)
    best = scores.argmax(axis=1)
    ordered = np.sort(scores, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    estimate = times[np.arange(n), best]
    answer = gap > policy['threshold']
    return np.where(answer, best, -1), np.where(answer, estimate, -1), gap, best


def segments(votes, penalty):
    """Minimize twice the weight of contradicted votes plus the cost of switches.

    This differs from the negative signed score by a path-independent constant.
    Enumerate all starts of the last constant segment. Earliest ties favor the
    longest final segment. An overall tie favors the provisional state.
    """
    n, ticks = votes.shape
    costs = np.zeros((ticks + 1, 2, n), dtype=int)
    paths = np.zeros_like(costs)
    rows = np.arange(n)
    for end in range(1, ticks + 1):
        for state in (0, 1):
            discord = np.maximum(votes[:, :end] * (1 if state else -1), 0)
            suffix = np.cumsum(discord[:, ::-1], axis=1)[:, ::-1]
            trials = costs[:end, 1 - state] + 2 * suffix.T
            trials[1:] += penalty
            start = trials.argmin(axis=0)
            costs[end, state] = trials[start, rows]
            block = (1 << end) - (1 << start) if state else 0
            paths[end, state] = paths[start, 1 - state, rows] | block
    packed = paths[-1, costs[-1].argmin(axis=0), rows]
    return (packed[:, None] & (1 << np.arange(ticks))) != 0


def masked_views(seed, first, reports):
    """Discard the third device's *whole* source before pooling the others."""
    device, sensor, bit = np.moveaxis(reports, -1, 0)
    source = np.asarray(groups(seed))[device]
    match = table(seed)[first[:, None, None], sensor] == bit
    visible = np.zeros(match.shape[:2], dtype=int)
    for j in np.unique(source):
        net = np.where(source == j, np.where(match, 1, -1), 0).sum(axis=2)
        visible += np.where(source[:, :, 2] == j, 0, np.sign(net))
    return visible, ~match[:, :, 2]


def verify_training(policy, masked):
    """Reconstruct training trajectories and check every candidate vote rule."""
    book = set()
    targets = []
    records = {'group': [], 'device': []}
    views = []
    for seed in SEEDS:
        first, truth = opening(seed)
        rng = np.random.default_rng([88302, seed, 71])
        k = rng.integers(2, 15, size=len(first))
        changed = rng.integers(2, size=len(first))
        states = np.where((TICKS >= k[:, None]) & (changed[:, None] == 1),
                          7 - truth[:, None], truth[:, None])
        book.update(map(tuple, states != first[:, None]))
        targets.append(2 * (first != truth) + changed)
        reports = replay(seed, states, 71)
        views.append(masked_views(seed, first, reports))
        for unit in records:
            records[unit].append(support(seed, first, reports, unit))
    target = np.concatenate(targets)
    assert len(target) == policy['n']
    assert len(book) == len(policy['book']) == 28
    assert set(map(tuple, policy['book'])) == book

    fits = {}
    for unit, rows in records.items():
        scores, _ = path_scores(np.concatenate(rows))
        trials = []
        for penalty in range(13):
            ranked = scores - [0, penalty, 0, penalty]
            error = ranked.argmax(axis=1) != target
            values = np.sort(ranked, axis=1)
            gap = values[:, -1] - values[:, -2]
            for threshold in range(13):
                withheld = int((gap <= threshold).sum())
                errors = int((error & (gap > threshold)).sum())
                trials.append((100 * errors + 5 * withheld, errors,
                               withheld, penalty, threshold))
        fits[unit] = min(trials)
        fields = ('cost', 'errors', 'withheld', 'penalty', 'threshold')
        assert policy['fits'][unit] == dict(zip(fields, fits[unit], strict=True))
    unit = min(fits, key=lambda name: fits[name][:2])
    assert policy['unit'] == unit
    assert (policy['penalty'], policy['threshold']) == fits[unit][-2:]
    votes, hidden = (np.concatenate(parts) for parts in zip(*views))
    misses = [int(np.count_nonzero(segments(votes, p) != hidden)) for p in range(13)]
    assert masked == dict(n=len(hidden), targets=hidden.size, misses=misses,
                          penalty=misses.index(min(misses)))
    print('Verified', hidden.size, 'masked targets and selected penalty', masked['penalty'])
    print('Verified training on', len(target), 'trajectories and', len(book), 'prototypes.')


def twins(seed, first, k, saved, policy):
    # Both histories have the same last two states and exactly the same noise.
    stable = np.broadcast_to(7 - first[:, None], (len(first), len(TICKS)))
    changed = np.where(TICKS < k[:, None], first[:, None], stable)
    votes = []
    for states in (stable, changed):
        reports = replay(seed, states, 74)
        votes.append(support(seed, first, reports, policy['unit']))
    np.testing.assert_array_equal(votes[1], np.where(TICKS < k[:, None], -votes[0], votes[0]))
    np.testing.assert_array_equal(saved['twin_support'], np.stack(votes))
    expected = np.empty((2, len(first), 4), dtype=int)
    for j, prefix in enumerate((0, 1, 2, 16)):
        observed = (TICKS < prefix) | (TICKS >= 14)
        for i in (0, 1):
            decoded, _, _, _ = enumerate_paths(votes[i] * observed, policy)
            # With only the tail observed, either past explains the same evidence.
            expected[i, :, j] = decoded if prefix else -1
    np.testing.assert_array_equal(saved['twin_choice'], expected)
    return expected


def path_counts(actual, proposed):
    n_true, n_guess = (np.count_nonzero(np.diff(x, axis=1), axis=1)
                       for x in (actual, proposed))
    initial = proposed[:, 0] == actual[:, 0]
    changes = (n_true > 0) == (n_guess > 0)
    count = np.count_nonzero
    result = dict(n=len(actual), both=count(initial & changes),
                wrong_guess_correct=count(initial), changed_correct=count(changes),
                final_correct=count(actual[:, -1] == proposed[:, -1]),
                count_correct=count(n_true == n_guess),
                initial_and_count=count(initial & (n_true == n_guess)),
                stable=count(n_true == 0),
                false_change=count((n_true == 0) & (n_guess > 0)),
                missed_change=count((n_true > 0) & (n_guess == 0)))
    if actual.shape == proposed.shape:
        result['exact_path'] = count(np.all(actual == proposed, axis=1))
    return result


def verify_masked(seed, first, truth, states, reports, penalty, out):
    rng = np.random.default_rng([88304, seed])
    a = rng.integers(3, 7, size=len(first))
    b = rng.integers(10, 14, size=len(first))
    middle = (TICKS >= a[:, None]) & (TICKS < b[:, None])
    returning = np.where(middle, 7 - truth[:, None], truth[:, None])
    returned = returning != first[:, None]
    natural = states != first[:, None]
    votes = support(seed, first, reports, 'group')
    later = support(seed, first, replay(seed, returning, 75), 'group')
    guess = segments(votes, penalty)
    back = segments(later, penalty)
    flat = np.broadcast_to(truth[:, None], states.shape)
    stable = flat != first[:, None]
    same = support(seed, first, replay(seed, flat, 75), 'group')
    np.testing.assert_array_equal(same, np.where(middle, -later, later))
    stayed = segments(same, penalty)

    def window_counts(true, readings):
        votes = np.add.reduceat(readings, [0, 5, 11], axis=1)
        return path_counts(true, votes < 0)

    with np.load(out / f'masked-{seed}.npz', allow_pickle=False) as trace:
        for name, values in [('guess', guess), ('returned', returned),
                             ('returned_support', later), ('back', back),
                             ('stable_support', same), ('stayed', stayed)]:
            np.testing.assert_array_equal(trace[name], values, err_msg=name)
    return dict(main=path_counts(natural, guess), returned=path_counts(returned, back),
                stationary=path_counts(stable, stayed),
                bins_returned=window_counts(returned, later),
                bins_stationary=window_counts(stable, same),
                no_penalty=path_counts(natural, segments(votes, 0)))


def check(seed, saved, policy, masked, out):
    first, truth = opening(seed, saved)
    n = len(first)
    rng = np.random.default_rng([88302, seed, 73])
    k = rng.integers(3, 14, size=n)
    changed = rng.integers(2, size=n)
    gold = 2 * (first != truth) + changed
    states = np.where((TICKS >= k[:, None]) & (changed[:, None] == 1),
                      7 - truth[:, None], truth[:, None])
    reports = replay(seed, states, 73)
    results = verify_masked(seed, first, truth, states, reports, masked['policy']['penalty'], out)
    assert results == masked['worlds'][str(seed)]
    votes = support(seed, first, reports, policy['unit'])
    choice, estimate, gap, forced = enumerate_paths(votes, policy)
    _, lookup = key(seed)
    current = np.where((choice == 1) | (choice == 2), 7 - first, first)
    answer = np.where(choice < 0, -1, lookup[current].astype(int))
    # A global reversal on a static world must produce the identical input.
    faulty = replay(seed, np.broadcast_to(truth[:, None], states.shape), 73)
    faulty[:, :, :, 2] ^= (states != truth[:, None])[:, :, None]
    np.testing.assert_array_equal(faulty, reports)
    for name, value in [('k', k), ('gold', gold), ('reports', reports),
                        ('support', votes), ('choice', choice), ('estimate', estimate),
                        ('gap', gap), ('forced', forced), ('answer', answer)]:
        np.testing.assert_array_equal(saved[name], value, err_msg=name)
    return gold, choice, forced, twins(seed, first, k, saved, policy)


def metrics(gold, choice):
    """Count classifications directly, using physical agreement before and after."""
    histories = [(True, True), (True, False), (False, False), (False, True)]
    counts = dict(n=len(gold), correct=0, wrong=0, withheld=0,
                  past_correct=0, change_correct=0, present_correct=0,
                  matrix=[[0] * 5 for _ in range(4)])
    for actual, predicted in zip(gold.tolist(), choice.tolist(), strict=True):
        counts['matrix'][actual][predicted] += 1  # -1 indexes the withheld column
        if predicted == -1:
            counts['withheld'] += 1
            continue
        old, new = histories[actual]
        before, after = histories[predicted]
        counts['correct' if predicted == actual else 'wrong'] += 1
        counts['past_correct'] += old == before
        counts['present_correct'] += new == after
        counts['change_correct'] += (old != new) == (before != after)
    return counts


def verify(out):
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    policy = load(out / 'policy.json')
    masked = load(out / 'masked.json')
    verify_training(policy, masked['policy'])
    summary = load(out / 'change.json')
    results = []
    for seed in SEEDS:
        with np.load(out / f'traces-{seed}.npz', allow_pickle=False) as saved:
            results.append(check(seed, saved, policy, masked, out))
    for name in masked['totals']:
        fields = masked['worlds'][str(SEEDS[0])][name]
        totals = {k: sum(masked['worlds'][str(seed)][name][k] for seed in SEEDS)
                  for k in fields}
        assert totals == masked['totals'][name]
    print('Verified segment optima and masked counts on natural and two-switch histories.')
    gold, choice, forced, paired = zip(*results)
    gold, choice = np.concatenate(gold), np.concatenate(choice)
    totals = summary['totals']
    assert metrics(gold, choice) == totals['main']
    assert metrics(gold, np.concatenate(forced)) == totals['forced']
    flip = gold % 2 == 1
    assert metrics(gold[flip] - 1, choice[flip]) == totals['fault_instead']
    twins_all = np.concatenate(paired, axis=1)
    assert np.all(twins_all[:, :, 0] == -1)
    targets = np.repeat([2, 1], len(gold))
    for j, level in enumerate(('recent', 'one', 'two', 'full')):
        assert metrics(targets, twins_all[:, :, j].ravel()) == totals['twins_' + level]
    both = (twins_all[0, :, 3] == 2) & (twins_all[1, :, 3] == 1)
    assert both.sum() == summary['audit']['both_twins_correct']
    print('Verified', len(gold), 'natural histories and', twins_all.shape[1],
          'matched pairs at four observation levels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('change-results'))
    verify(parser.parse_args().out)
