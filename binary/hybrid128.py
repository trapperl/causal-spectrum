"""128. Combine frozen 126 probabilities with certifiable observations from 127.

Choice and completion have only public inputs. The evaluator supplies one
response per policy, then scores immutable maps after all predictions.
"""
from hashlib import sha256

import numpy as np

import algebra128 as algebra
import panel128
import world126 as world


SEEDS = dict(smoke=15800128, smoke_region=15800129, familiar=22800000, regional=22800001)
FINAL = ('familiar', 'regional')
MODELS = ('large', 'small', 'transformer')
BATCH = 64
BATCHES = 64
# A 126 menu policy for each model, plus two freely designed panels.
QUESTIONS = (*MODELS, 'count', 'weighted')
INPUTS = {'large': 'large', 'small': 'small', 'transformer': 'transformer',
          'menu_projected': 'large', 'menu_canonical': 'large',
          'geometry': 'count', 'count_large': 'count',
          'hybrid': 'weighted', 'same_small': 'weighted', 'same_transformer': 'weighted',
          'same_neighbors': 'weighted', 'same_raw': 'weighted', 'same_projected': 'weighted'}


def episode(split, index, batch=BATCH):
    """126's generator with separate roots. Split identity stays in the evaluator."""
    rng = np.random.default_rng([SEEDS[split], index])
    labels = world._hidden(rng, batch, split in ('smoke_region', 'regional'))
    context = np.zeros((batch, world.N, world.N, 12), 'u1')
    for j, x in enumerate(world._panels(rng, batch, 4).swapaxes(0, 1)):
        context[..., 2*j] = x
        context[..., 2*j+1] = world.step(x, labels, j//2)
    panels = world._panels(rng, batch, 8)
    start = world._panels(rng, batch, 1)[:, 0]
    cmds = rng.integers(2, size=(batch, world.STEPS), dtype='u1')
    return world.Episode(context, panels, labels, start, cmds)


def signature():
    h = sha256()
    for name in ('smoke', 'smoke_region'):
        e = episode(name, 0)
        for a in (e.context, e.panels, e.labels, e.start, e.commands):
            h.update(a.tobytes())
    return h.hexdigest()


def fixed(solutions):
    return np.stack([s.fixed for s in solutions])


def canonical(context, known):
    """Re-express certified base observations with the global identity pairing.

    Retain only origins with a proven command-0 direction. Apply graph 110
    with that direction on both axes. Never query the actual environment.
    """
    x = known[..., 0]
    links = np.repeat((x > 0)[..., None], 2, axis=-1)
    result = np.empty_like(context)
    for j, b in algebra.PANELS:
        board = context[..., j] * (x >= 0)
        result[..., j] = board
        result[..., j+1] = world.predict(board, links, b)
    return result


def base_scores(p):
    """Score the common field once. Leave mask choice neutral conditional on it."""
    return np.stack((p, np.full_like(p, .5)), axis=-1)


def neighbors(known):
    """Untrained smoother on proven base bits. Two votes per side, one per corner."""
    x = known[..., 0]
    counts = np.stack([x == 1, x >= 0], axis=-1).astype(float)
    votes = np.zeros_like(counts)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                votes += (2 if dy*dx == 0 else 1)*np.roll(counts, (dy, dx), (1, 2))
    return base_scores((votes[..., 0]+1)/(votes[..., 1]+2))


def probability(predict, model, context):
    p = np.asarray(predict(model, context))
    if p.shape != (*context.shape[:3], 2) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Invalid frozen model output')
    return p


def common(predict, model, encoded):
    # In the re-expressed transcript both channels estimate the same field.
    return probability(predict, model, encoded).mean(axis=-1, dtype=float)


def questions(context, panels, prior, predict):
    """Commit every action from pre-reply information only."""
    plans = {}
    for name in MODELS:
        p = probability(predict, name, context)
        index = world.choose(context, panels, p)['active']
        plans[name] = index//4, panels[np.arange(len(panels)), index]
    known = fixed(prior)
    p = common(predict, 'large', canonical(context, known))
    uncertainty = np.rint(65535*4*p*(1-p)).astype(np.int64)
    # Integer scores below 2**53 even in a full sum. Losing one unknown
    # costs more than the maximum total variance bonus on all 36 grains.
    eligible = known < 0
    plans['count'] = panel128.design(eligible)[:2]
    plans['weighted'] = panel128.design(eligible*((1 << 22)+uncertainty[..., None]))[:2]
    return plans


def reveal(e, command, board):
    """Evaluator only. One fresh response per world, in the 126 channels."""
    if (command.shape != (len(e.context),) or not np.isin(command, (0, 1)).all()
            or board.shape != e.start.shape or board.dtype != np.uint8
            or (board > 1).any() or (board.sum((1, 2)) != world.GRAINS).any()):
        raise ValueError('Expected one command and one 36-grain board per world')
    data = e.context.copy()
    for b in (0, 1):
        rows = command == b
        data[rows, :, :, 8+2*b] = board[rows]
        data[rows, :, :, 9+2*b] = world.step(board[rows], e.labels[rows], b)
    return data


def project(solutions, p):
    return np.stack([s.decode(row) for s, row in zip(solutions, p, strict=True)])


def complete(name, context, solutions, predict):
    """Decode a single reply. No other arm's answer is available here."""
    if name in MODELS:
        p = probability(predict, name, context)
        out = {name: (p >= .5).astype('u1')}
        if name == 'large':
            out['menu_projected'] = project(solutions, p)
            c = canonical(context, fixed(solutions))
            out['menu_canonical'] = project(solutions, base_scores(common(predict, name, c)))
        return out
    known = fixed(solutions)
    c = canonical(context, known)
    local = project(solutions, neighbors(known))
    large = project(solutions, base_scores(common(predict, 'large', c)))
    if name == 'count':
        return dict(geometry=local, count_large=large)
    if name != 'weighted':
        raise ValueError('Unknown question')
    p = probability(predict, 'large', context)
    return dict(hybrid=large, same_neighbors=local, same_raw=(p >= .5).astype('u1'),
                same_projected=project(solutions, p),
                same_small=project(solutions, base_scores(common(predict, 'small', c))),
                same_transformer=project(solutions, base_scores(common(predict, 'transformer', c))))


def replay(context, links):
    ok = np.ones(len(links), bool)
    for j, b in algebra.PANELS:
        pred = world.predict(context[..., j], links, b)
        ok &= (pred == context[..., j+1]).all((1, 2))
    return ok


def audit(e, prior, solutions, question=None):
    """Scorer only. Reject a false certificate or an unreadable designed board."""
    x = fixed(solutions)
    known = x >= 0
    before = fixed(prior)
    if (known & (x != e.labels)).any() or ((before >= 0) & (x != before)).any():
        raise ValueError('False or lost certificate')
    if question is not None:
        command, board = question
        reading = np.where(command[:, None, None], known[..., 1], known[..., 0])
        if (board & ~reading).any():
            raise ValueError('Designed grain was not identified')
    masks = np.array([s.n_masks for s in solutions])
    free = np.array([s.free for s in solutions])
    return dict(known_links=known.sum((1, 2, 3)), new_links=(known & (before < 0)).sum((1, 2, 3)),
                masks=masks, unique_mask=(masks == 1).astype(int), free=free,
                log2_maps=free+np.log2(masks), certified_map=known.all((1, 2, 3)).astype(int))


def evaluate(e, predict):
    """Freeze all boards before any response and all maps before scoring."""
    prior = [algebra.solve(c) for c in e.context]
    plans = questions(e.context, e.panels, prior, predict)
    predictions, contexts, states = {}, {}, {}
    for q in QUESTIONS:
        data = contexts[q] = reveal(e, *plans[q])
        solutions = states[q] = [algebra.solve(c) for c in data]
        predictions.update(complete(q, data, solutions, predict))
    if set(predictions) != set(INPUTS):
        raise ValueError('Incomplete comparison')
    proof = {'prior': audit(e, prior, prior)}
    for q in QUESTIONS:
        proof[q] = audit(e, prior, states[q], plans[q] if q in ('count', 'weighted') else None)
    metrics = {}
    for name, q in INPUTS.items():
        links = predictions[name]
        ok = replay(contexts[q], links)
        if name not in (*MODELS, 'same_raw') and not ok.all():
            raise ValueError('Projected map contradicts a measurement')
        row = world.score(e, links)
        del row['brier']  # hard completions are not calibrated marginals
        metrics[name] = dict(row, **world.planning(e, links), replay=ok.astype(int),
                             exact_map=(links == e.labels).all((1, 2, 3)).astype(int))
    return metrics, proof
