"""Generate the three paired 151 arms from one frozen picture memory."""

import numpy as np


MODES = ("original", "map", "misaligned")
BAND = 4


def _tiles(pages, end):
    """Sum ink in complete 4x4 blocks above the next band."""
    n, height, width = pages.shape
    if not 0 < end <= height or end % BAND or width % BAND:
        raise ValueError("invalid band boundary")
    return pages[:, :end].reshape(n, end//BAND, BAND, width//BAND, BAND).sum(
        axis=(2, 4), dtype=np.int64)


def _nearest(pages, end, start, counts, prototypes, styles, shift=False):
    """Three other populated styles of the same animal, closest first.

    Prototypes are raw tile ink totals for each style. Divide only after
    summing absolute integer differences so rational ties survive ranking.
    """
    tiles = _tiles(pages, end)
    if shift:
        tiles = np.roll(tiles, 3, axis=2)
    out = np.empty((len(start), 3), np.int64)
    kinds = start//styles
    if np.any(counts[start] <= 0):
        raise ValueError("empty starting style")
    for kind in np.unique(kinds):
        rows = np.flatnonzero(kinds == kind)
        ids = np.arange(kind*styles, (kind+1)*styles)
        ids = ids[counts[ids] > 0]
        if len(ids) < 4:
            raise ValueError("need four populated styles in each requested animal")
        size = counts[ids]
        expected = prototypes[ids, :end//BAND]
        diff = tiles[rows, None]*size[None, :, None, None] - expected[None]
        distance = np.abs(diff).sum(axis=(2, 3), dtype=np.int64)/size
        distance[start[rows, None] == ids[None]] = np.inf
        # ids are ascending, so a stable sort resolves ties by style id.
        out[rows] = ids[np.argsort(distance, axis=1, kind="stable")[:, :3]]
    if np.any(out == start[:, None]) or np.any(counts[out] <= 0):
        raise RuntimeError("invalid neighbor selection")
    return out


def _diagnostics(images, selections):
    """Compare the selected sets, disregarding changes of rank within a set."""
    report = dict(local_replay=True, zero_mix_replay=True, first_band_match=True)
    for j, name in enumerate(MODES[1:]):
        chosen = selections[:, j]
        changed = images[j+1] != images[0]
        new = ~(chosen[1:, :, :, None] == chosen[:-1, :, None, :]).any(-1)
        report[name] = dict(changed_drawings=int(changed.any(axis=(1, 2)).sum()),
                            changed_dots=int(changed.sum()),
                            selections=int(chosen.shape[0]*chosen.shape[1]),
                            transitions=int(new.shape[0]*new.shape[1]),
                            changed_selections=int(new.any(-1).sum()),
                            replaced_styles=int(new.sum()))
    return report


def draw(memory, kinds, seed=151001, firm=1.4):
    """Return uint8 (arm, draw, y, x) and diagnostics without style identities.

    The private fourth path selects styles as usual but assigns them zero
    weight. It and the original replay must match Memory.draw bit for bit.
    """
    import torch
    from binary.picture_memory import NEAR

    dev, size = memory.device, memory.size
    kinds = torch.as_tensor(kinds, dtype=torch.long, device=dev)
    if (kinds.ndim != 1 or not len(kinds) or size < 8 or size % BAND
            or bool(((kinds < 0) | (kinds >= memory.kinds)).any())):
        raise ValueError("invalid animal requests or page size")
    n = len(kinds)
    counts = memory.often.detach().cpu().numpy().astype(np.int64)
    totals = memory.ink[0].reshape(-1, size, size).detach().cpu().numpy()
    prototypes = _tiles(totals, size)

    # Repeat the reference RNG calls exactly, including one vector per dot.
    reference = memory.draw(kinds, seed=seed, firm=firm)
    g = torch.Generator(device=dev).manual_seed(seed)
    often = memory.often.reshape(memory.kinds, memory.styles)[kinds].float()
    unit = kinds*memory.styles + torch.multinomial(often, 1, generator=g)[:, 0]
    start = unit.cpu().numpy()
    pad = torch.zeros((4, n, size+3, size+6), device=dev, dtype=torch.int32)
    pages = pad[:, :, 3:, 3:-3]
    places = torch.arange(size*size, device=dev).reshape(size, size)
    mixing = torch.tensor([.25, .25, 0.], device=dev)[:, None]
    history, neighbors = [], None
    for r in range(size):
        if r and r % BAND == 0:
            past = pages[1:, :, :r].cpu().numpy()
            chosen = np.stack([_nearest(batch, r, start, counts, prototypes, memory.styles,
                                        shift=(i == 1)) for i, batch in enumerate(past)])
            history.append(chosen)
            neighbors = torch.as_tensor(chosen, device=dev, dtype=torch.long)
        for c in range(size):
            code = sum(pad[:, :, r+3+dy, c+3+dx] << bit
                       for bit, (dy, dx) in enumerate(NEAR))
            p = memory.chance(unit, places[r, c], code)
            if neighbors is not None:
                # Query every style with the same prefix within this arm.
                other = memory.chance(neighbors, places[r, c], code[1:, :, None])
                p[1:] = (1-mixing)*p[1:] + mixing*other.mean(dim=2)
            p = torch.sigmoid(torch.logit(p)*firm)
            pages[:, :, r, c] = torch.rand(n, generator=g, device=dev) < p
    if not torch.equal(pages[0], reference) or not torch.equal(pages[3], reference):
        raise RuntimeError("151 original or zero-mix replay mismatch")
    images = pages[:3].to(dtype=torch.uint8).cpu().numpy()
    if np.any(images[1:, :, :BAND] != images[:1, :, :BAND]):
        raise RuntimeError("151 first band mismatch")
    return images, _diagnostics(images, np.stack(history))
