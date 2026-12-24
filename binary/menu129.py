"""129. A common bank of one-shot questions computed before any reply.

Each board has six grains per line of the selected axis. The six coordinates
share a parity, so its landing paths have no marked vertices or cycles.
Each command has only two calibration boards. At least 12 directions per
line are therefore unknown, with at least six on one parity. Every legal
menu choice will measure 144 new links. The count policy ties at slot zero.
"""
import numpy as np

from network126 import torch
from world129 import N, SEEDS


JITTER = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128)
PER_AXIS = 4+len(JITTER)
COUNT = 2*PER_AXIS
BONUS = 1 << 22  # exceeds the sum of utilities possible on any 144-grain board


def _inputs(known, prior):
    if (known.ndim != 4 or known.shape[1:] != (N, N, 2) or not len(known)
            or known.shape != prior.shape):
        raise ValueError('Expected a batch of two directions per site')


def _draws(split, index, batch):
    seed = SEEDS[split]
    noise = np.random.default_rng([seed, index, 4]).integers(
        4096, size=(batch, 2, len(JITTER), N, N), dtype=np.int16)
    random = np.random.default_rng([seed, index, 5]).integers(COUNT, size=batch, dtype=np.int64)
    return noise, random


def make_np(known, prior, split, index):
    """CPU reference. Stable sorting keeps lower coordinates on a tie."""
    _inputs(known, prior)
    if (known.dtype != np.bool_ or prior.dtype != np.float32
            or not ((prior >= 0) & (prior <= 1)).all()):
        raise ValueError('Expected Boolean evidence and float32 probabilities')
    batch = len(known)
    noise, random = _draws(split, index, batch)
    q = np.rint(prior*4096).astype(np.int32)
    eligible = (~known).transpose(0, 3, 1, 2)
    v = (q*(4096-q)//1024).transpose(0, 3, 1, 2)*eligible
    jitter = np.array(JITTER, 'i4')[None, None, :, None, None]
    # Construct the second command in column order, then transpose back.
    panels = []
    for bit in (0, 1):
        a, b = v[:, bit], v[:, 1-bit]
        base = np.stack([np.zeros_like(a), a, b, a+b], axis=1)
        noisy = a[:, None]+(noise[:, bit]*jitter[:, 0])//32
        weights = (BONUS+np.concatenate([base, noisy], axis=1))*eligible[:, bit, None]
        if bit:
            weights = weights.swapaxes(-1, -2)
        values = weights.reshape(batch, PER_AXIS, N, N//2, 2)
        take = np.argsort(-values, axis=-2, stable=True)[..., :6, :]
        mask = np.zeros_like(values, bool)
        np.put_along_axis(mask, take, True, axis=-2)
        best_parity = (values*mask).sum(-2).argmax(-1)
        mask &= (np.arange(2) == best_parity[..., None, None])
        x = mask.reshape(batch, PER_AXIS, N, N)
        panels.append(x.swapaxes(-1, -2) if bit else x)
    boards = np.concatenate(panels, axis=1)
    bits = np.zeros((batch, COUNT), np.int64)
    bits[:, PER_AXIS:] = 1
    placement = boards.reshape(batch, 2, PER_AXIS, N, N)
    count = (placement & eligible[:, :, None]).sum((-1, -2)).reshape(batch, COUNT)
    bonus = (placement*v[:, :, None]).sum((-1, -2)).reshape(batch, COUNT)
    return boards, bits, dict(count=count.argmax(1), variance=(BONUS*count+bonus).argmax(1),
                              random=random)


def make(known, prior, split, index):
    """Compute all 32 questions in parallel with exact integer utilities."""
    _inputs(known, prior)
    if known.dtype != torch.bool or prior.dtype != torch.float32 or known.device != prior.device:
        raise ValueError('Expected Boolean evidence and float32 probabilities on one device')
    batch, device = len(known), known.device
    noise, random = _draws(split, index, batch)
    q = torch.round(prior.detach()*4096).to(torch.int32)
    eligible = (~known).permute(0, 3, 1, 2)
    v = (q*(4096-q)//1024).permute(0, 3, 1, 2)*eligible
    other = v.flip(1)
    base = torch.stack([torch.zeros_like(v), v, other, v+other], dim=2)
    jitter = torch.tensor(JITTER, dtype=torch.int32, device=device).view(1, 1, -1, 1, 1)
    noisy = v[:, :, None]+(torch.as_tensor(noise, device=device)*jitter)//32
    weights = (BONUS+torch.cat([base, noisy], dim=2))*eligible[:, :, None]
    lines = torch.stack([weights[:, 0], weights[:, 1].transpose(-1, -2)], dim=1)
    values = lines.reshape(batch, 2, PER_AXIS, N, N//2, 2).transpose(-1, -2)

    # The key fits int32. Coordinate penalties break ties only within a
    # parity. Compare parities on original sums, selecting even on a tie.
    key = values*32 - torch.arange(N//2, device=device, dtype=torch.int32)
    threshold = key.topk(6, dim=-1, sorted=True).values[..., -1:]
    mask = key >= threshold
    sums = (mask*values).sum(dim=-1)
    odd = sums[..., 1] > sums[..., 0]
    keep = torch.stack([~odd, odd], dim=-1)
    x = (mask & keep[..., None]).transpose(-1, -2).reshape(batch, 2, PER_AXIS, N, N)
    placement = torch.stack([x[:, 0], x[:, 1].transpose(-1, -2)], dim=1)
    count = (placement & eligible[:, :, None]).sum(dim=(-1, -2)).reshape(batch, COUNT)
    bonus = (placement*v[:, :, None]).sum(dim=(-1, -2)).reshape(batch, COUNT)
    choices = dict(count=count.argmax(1), variance=(BONUS*count+bonus).argmax(1),
                   random=torch.as_tensor(random, device=device))
    bits = (torch.arange(COUNT, device=device)//PER_AXIS).expand(batch, COUNT).contiguous()
    return placement.reshape(batch, COUNT, N, N), bits, choices


def parity(device='cuda'):
    """Exercise ties, endpoint probabilities and irregular evidence patterns."""
    rng = np.random.default_rng(129034)
    shape = (8, N, N, 2)
    known = rng.random(shape) < .45
    prior = rng.random(shape, dtype=np.float32)
    known[0], known[1] = True, False
    prior[1], prior[2], prior[3] = .5, 1., 0.
    prior[4] = (rng.integers(4096, size=shape[1:])+.5)/4096
    ref_x, ref_b, ref_choices = make_np(known, prior, 'smoke', 33)
    for target in dict.fromkeys(('cpu', device)):
        x, b, choices = make(torch.as_tensor(known, device=target),
                             torch.as_tensor(prior, device=target), 'smoke', 33)
        np.testing.assert_array_equal(x.cpu().numpy(), ref_x)
        np.testing.assert_array_equal(b.cpu().numpy(), ref_b)
        for name, expected in ref_choices.items():
            np.testing.assert_array_equal(choices[name].cpu().numpy(), expected)
    return dict(worlds=shape[0], boards=shape[0]*COUNT, exact=True)
