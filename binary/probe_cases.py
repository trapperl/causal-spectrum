"""Replay observationally identical changes and device reversals for active tests."""
from pathlib import Path

import numpy as np

from change_policy import current, evidence, predict
from change_world import observe, pending, trajectory
from defer_policy import context
from logic_rules import load


def cases(seed):
    """One shared log per pair. Only the simulator may use actual and rows.

    The apparent code is the best pre-probe estimate, including when the
    earlier policy withheld its answer. Select by the simulated event after
    replaying the full batch, preserving noise, errors and abstentions.
    """
    d = pending(seed)
    pair, first = d['pair'], d['first']
    reports, _, k, gold = trajectory(d, seed, 73)
    policy = load(Path(__file__).with_name('change-results') / 'policy.json')
    ctx = context(seed, policy['unit'])
    decoded = predict(evidence(ctx, pair, first, reports), policy)
    apparent = current(first, pair, decoded['forced']).astype(np.uint8)

    # Twin simulation. The state stays fixed and every output flips at k.
    switched = gold % 2 == 1
    initial_right = d['truth'] == pair[:, 1]
    stationary = np.broadcast_to(initial_right[:, None], reports.shape[:2])
    fault = observe(seed, pair, stationary, 73)
    reverse = switched[:, None] & (np.arange(reports.shape[1]) >= k[:, None])
    fault[:, :, :, 2] ^= reverse[:, :, None]
    np.testing.assert_array_equal(fault, reports)

    shared = reports[switched]
    gate = shared[:, -1, 0, 1].copy()
    candidates = pair[switched]
    left, right = ctx['table'][candidates, gate[:, None]].T
    if (left == right).any():
        raise ValueError('The selected sensor must separate the candidate states')
    actual = np.where(initial_right, pair[:, 0], pair[:, 1])[switched]
    return dict(rows=d['rows'][switched], pair=candidates, actual=actual,
                apparent=apparent[switched], gate=gate, reports=shared,
                deferred=decoded['choice'][switched] < 0)
