"""129. Answers to alternative questions are available only to the training teacher."""
from dataclasses import dataclass

import numpy as np

import menu129 as menu
import motion129 as physics
import network129 as net
import world129 as world


torch = net.torch
QUESTIONS = 32
MICRO = 4  # four whole worlds, 128 candidates, per ranking backward pass
DECODE_CHUNK = 64
POLICIES = ('learned', 'variance', 'count', 'random', 'horizontal', 'vertical')
CELLS = world.N**2
TOTAL = world.HORIZON*CELLS


@dataclass(frozen=True)
class Evidence:
    known: object
    positive: object

    def features(self):
        return torch.cat((self.known, self.positive), dim=-1).float()


def observe(board, reply, bit):
    return Evidence(physics.observed(board, bit), physics.read(board, reply, bit))


def calibrate(e, device, train_decoder=False):
    """Simulate four public panels. Only the decoder's fit can use a random fifth."""
    n = 5 if train_decoder else 4
    board = torch.as_tensor(e.boards[:, :n], device=device)
    bit = torch.as_tensor(e.bits[:, :n], device=device)
    labels = torch.as_tensor(e.labels, device=device)
    if train_decoder:
        board = board.clone()
        board[::2, 4] = False  # the other half get one extra random reply
    reply = physics.step(board, labels[:, None], bit)
    ev = observe(board, reply, bit)
    if not torch.equal(ev.positive, ev.known & labels[:, None]):
        raise ValueError('Incorrect calibration reading')
    return Evidence(ev.known.any(1), ev.positive.any(1)), labels


def _predict(decoder, x):
    """BF16 on GPU, FP32 on CPU. Frozen for every ranking and test arm."""
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = torch.cat([decoder(a) for a in x.split(DECODE_CHUNK)])
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError('Nonfinite decoder output')
    return logits


def propose(decoder, prior, split, index):
    """Only the public evidence and an independent source of menu randomness."""
    x = prior.features()
    p = _predict(decoder, x).sigmoid()
    p = torch.where(prior.known, prior.positive.float(), p)
    boards, bits, controls = menu.make(prior.known, p, split, index)
    if boards.shape != (len(x), QUESTIONS, world.N, world.N):
        raise ValueError('Incomplete candidate set')
    # Verify the hypotheses of the 127 forest test before any observation.
    rows = torch.where(bits.bool()[..., None, None], boards.transpose(-1, -2), boards)
    even = rows[..., ::2].sum(dim=-1)
    if not (((even == 0) | (even == 6)) & (rows.sum(dim=-1) == 6)).all().item():
        raise ValueError('Invalid 144-grain question')
    placed = physics.observed(boards, bits)
    if (placed & prior.known[:, None]).any().item():
        raise ValueError('Question repeats a known link')
    common = torch.cat((x, p), dim=-1)[:, None].expand(-1, QUESTIONS, -1, -1, -1)
    features = torch.cat((common, placed.float()), dim=-1)
    return features, boards, bits, controls


def complete(decoder, prior, boards, replies, bits):
    """No cross-question evidence pooling. Clamp every certified observation."""
    extra = observe(boards, replies, bits)
    known = prior.known[:, None] | extra.known
    positive = prior.positive[:, None] | extra.positive
    x = Evidence(known, positive).features().flatten(0, 1)
    logits = _predict(decoder, x).reshape(known.shape)
    return torch.where(known, positive, logits >= 0), known


def answer(decoder, prior, truth, boards, bits):
    """Environment provides the requested replies, then audits the readings."""
    replies = physics.step(boards, truth[:, None], bits)
    maps, known = complete(decoder, prior, boards, replies, bits)
    if not torch.equal(maps & known, truth[:, None] & known):
        raise ValueError('Incorrect, lost or conflicting observation')
    return maps, known


def rollouts(start, commands, truth, maps):
    """Integer totals [world, question, future] after self-feeding sixteen steps."""
    x = start[:, None]
    y = x
    totals = 0
    for i in range(world.HORIZON):
        b = commands[:, None, :, i]
        x = physics.step(x, truth[:, None, None], b)
        y = physics.forecast(y, maps[:, :, None], b)
        last = (x ^ y).sum((-1, -2), dtype=torch.int32)
        totals = totals + last
        if i == 0:
            actual = x ^ start[:, None]
            predicted = y ^ start[:, None]
            hit = (actual & predicted).sum((-1, -2), dtype=torch.int32)
            union = (actual | predicted).sum((-1, -2), dtype=torch.int32)
    return dict(errors=totals, last=last, first_hit=hit, first_union=union)


def targets(errors):
    """Rank by lower mean total error on four shared training futures."""
    value = -errors.float().mean(dim=-1)
    centered = value-value.mean(1, keepdim=True)
    scale = centered.square().mean(1, keepdim=True).sqrt().clamp_min(1.)
    return centered/scale


def teach(decoder, split, index, batch, device):
    """All 32 replies are training labels. Never run this on test or validation."""
    if split not in ('ranker', 'smoke'):
        raise ValueError('Counterfactual supervision is training only')
    e = world.episode(split, index, batch)
    prior, truth = calibrate(e, device)
    features, boards, bits, _ = propose(decoder, prior, split, index)
    maps, _ = answer(decoder, prior, truth, boards, bits)
    start, commands = (torch.as_tensor(a, device=device) for a in world.futures(split, index, batch))
    outcomes = rollouts(start, commands, truth, maps)
    return features, targets(outcomes['errors'])


def select(ranker, features, controls):
    """Every arm commits before the evaluator exposes any new observation."""
    with torch.no_grad(), torch.autocast(features.device.type, dtype=torch.bfloat16,
                                        enabled=features.is_cuda):
        values = torch.cat([ranker(x) for x in features.split(MICRO)])
    if not torch.isfinite(values).all().item():
        raise FloatingPointError('Nonfinite ranker output')
    fixed = torch.ones_like(controls['count'])
    arms = dict(controls, learned=values.argmax(1), horizontal=fixed, vertical=fixed+menu.PER_AXIS)
    return torch.stack([arms[k] for k in POLICIES], dim=1)


def evaluate(decoder, ranker, split, index, batch, device):
    """Each policy gets exactly one of 32 answers and a common unseen future."""
    e = world.episode(split, index, batch)
    prior, truth = calibrate(e, device)
    features, boards, bits, controls = propose(decoder, prior, split, index)
    choices = select(ranker, features, controls)
    row = torch.arange(batch, device=device)[:, None]
    maps, known = answer(decoder, prior, truth, boards[row, choices], bits[row, choices])
    start = torch.as_tensor(e.start, device=device)[:, None]
    commands = torch.as_tensor(e.commands, device=device)[:, None]
    data = {k: v.squeeze(-1) for k, v in rollouts(start, commands, truth, maps).items()}
    metrics = dict(errors=data['errors'], last=data['last'], path=data['errors'] == 0,
                   motion=data['first_hit'].double()/data['first_union'].clamp_min(1),
                   links=(maps == truth[:, None]).double().mean((-1, -2, -3)),
                   new_links=(known & ~prior.known[:, None]).sum((-1, -2, -3)),
                   command=bits[row, choices], same_index=choices == choices[:, :1])
    packed = torch.stack([x.double() for x in metrics.values()], dim=0).cpu().numpy()
    return {arm: {k: packed[j, :, i] for j, k in enumerate(metrics)}
            for i, arm in enumerate(POLICIES)}


def parity(device='cuda'):
    """Check full batched rollouts, including multiple hidden futures, against NumPy."""
    import reference129
    e = world.episode('smoke', 71, 3)
    start, commands = world.futures('smoke', 71, 3)
    maps = np.stack((e.labels, ~e.labels, np.roll(e.labels, 1, axis=2)), axis=1)
    args = (start, commands, e.labels, maps)
    ref = reference129.rollouts(*args)
    for where in dict.fromkeys(('cpu', device)):
        result = rollouts(*(torch.as_tensor(a, device=where) for a in args))
        for k, v in ref.items():
            np.testing.assert_array_equal(result[k].cpu().numpy(), v)
    return dict(worlds=3, candidates=3, futures=4, mismatches=0)
