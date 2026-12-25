"""138. Ask whether a reading's value for its partner improves allocation."""
from hashlib import sha256

import numpy as np

import allocate137 as a
import trees136
import value138

RULES = ('augmented', 'direct_fit', 'learned', 'disagreement', 'direct', 'joint')
EXTRA = ('direct_risk', 'partner_gain', 'joint_risk')
DIVISOR = 16  # maximum feature is 144 * 4096 / 16 = 36,864


def prepare(k, x, proxies, table, old, reference=False):
    """Everything up to and including feature construction uses public inputs."""
    pre = a.decide136.candidates(k, x, table, reference)
    before = a.decide136.public(k, x, pre)
    baseline, learned = a.study136.ask(old, before, reference)
    if reference:
        cmd, board, four, scores, use, _ = a.plan(k, x, proxies, table, old, True)
        if not np.array_equal(four, pre[0][:, 2]) or not np.array_equal(baseline, use[-1, 0]):
            raise ValueError('Changed 137 baseline')
        disagreement = scores[a.RULES.index('disagreement')]
    else:
        cmd, board = a.adapt134.plan(k, x, table, 'adaptive', proxies)
        raw = a.table130.lookup(k, x, table)[..., :2]
        disagreement = a.decide136.total(~k * np.abs(pre[2]-raw))
    direct, joint = value138.scores(k, x, table, cmd, board, reference)
    extra = np.stack([direct, joint-direct, joint])//DIVISOR
    features = {**before, **dict(zip(EXTRA, extra, strict=True))}
    return (cmd, board, pre[0][:, 2], a.decide136.matrix(features),
            np.stack([learned, disagreement, direct, joint]))


def rank(features, controls, models, reference=False):
    """Stable, nested allocations. The first fit adds just the direct score."""
    predict = trees136.reference if reference else trees136.predict
    direct_fit = predict(models['direct_fit'], features[:, :-2])
    augmented = predict(models['augmented'], features)
    scores = np.vstack([augmented, direct_fit, controls])
    return scores, a.allocate(scores, reference)[0]


def evaluate(episode, proxies, table, old, models=None, reference=False):
    """Training and testing share one question and the same two potential outcomes."""
    k, x = a.study130.calibration(episode)
    cmd, board, four, features, controls = prepare(k, x, proxies, table, old, reference)
    if models is not None:
        scores, use = rank(features, controls, models, reference)

    # All rankings are locked before the fifth reply. No family input.
    reply = a.motion.step_np(board, episode.labels, cmd)
    added, obs = a.study130.observe(board, reply, cmd)
    if (not np.array_equal(added, a.motion.observed_np(board, cmd)) or (added & k).any()
            or not np.array_equal(obs, added & episode.labels)):
        raise ValueError('Inconsistent fifth observation')
    five = a.decide136.candidates(k | added, x | obs, table, reference)[0][:, 2]
    maps = np.stack([four, five], axis=1)
    measure = a.spread133.measure_reference if reference else a.spread133.measure
    result = measure(episode, maps)
    h = sha256()
    a.bridge131._hash(h, episode.labels, episode.boards[:, :4], episode.bits[:, :4],
                      episode.start, episode.commands, *proxies, k, x, cmd, board,
                      features, controls, reply, maps, result['curve'])
    if models is None:
        return dict(features=features, errors=result['errors'], digest=h.digest())
    a.bridge131._hash(h, scores, use)
    if reference:
        idx = np.arange(a.N), use[1, 0].astype(int)
        replay = a.bridge131.score(episode, maps[idx][:, None])
        np.testing.assert_array_equal(replay['errors'][:, 0], result['errors'][idx])
    return dict(errors=result['errors'], use=use, digest=h.digest())
