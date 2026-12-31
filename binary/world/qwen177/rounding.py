"""177 comparison only. Three bits per weight plus one BF16 scale per 128."""

GROUP = 128
_TILE = 8 * 1024 * 1024


def _encode(src, dst):
    # Interleave 16 independent 24-bit words per group. Each word stores
    # eight unsigned codes, least significant first. Shifts wrap in uint8.
    x = src.reshape(-1, 8, 16)
    a, b, c, d, e, f, g, h = (x[:, i] for i in range(8))
    out = dst.reshape(-1, 3, 16)
    out[:, 0] = a | (b << 3) | (c << 6)
    out[:, 1] = (c >> 2) | (d << 1) | (e << 4) | (f << 7)
    out[:, 2] = (f >> 1) | (g << 2) | (h << 5)


def _decode(src, dst):
    x = src.reshape(-1, 3, 16)
    a, b, c = (x[:, i] for i in range(3))
    out = dst.reshape(-1, 8, 16)
    out[:, 0] = a & 7
    out[:, 1] = (a >> 3) & 7
    out[:, 2] = (a >> 6) | ((b & 1) << 2)
    out[:, 3] = (b >> 1) & 7
    out[:, 4] = (b >> 4) & 7
    out[:, 5] = (b >> 7) | ((c & 3) << 1)
    out[:, 6] = (c >> 2) & 7
    out[:, 7] = c >> 5


def _tiles(rows, cols):
    step = max(1, _TILE // cols)
    for start in range(0, rows, step):
        yield slice(start, start + step)


def pack(weight):
    """Round an unpruned matrix to the nearest of seven symmetric levels."""
    import torch

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or
            not weight.numel() or weight.shape[1] % GROUP):
        raise ValueError("expected a nonempty BF16 matrix of width divisible by 128")
    rows, cols = weight.shape
    data = torch.empty((rows, cols * 3 // 8), dtype=torch.uint8, device=weight.device)
    scales = weight.new_empty((rows, cols // GROUP))
    with torch.no_grad():
        for s in _tiles(rows, cols):
            x = weight[s].reshape(-1, GROUP).float()
            scale = scales[s].view(-1, 1)
            scale.copy_(x.abs().amax(dim=1, keepdim=True).div_(3))
            scale.clamp_min_(torch.finfo(weight.dtype).tiny)
            # Use the same rounded scale at encode and decode time.
            x.div_(scale).round_().clamp_(-3, 3).add_(3)
            _encode(x.to(torch.uint8), data[s])
            del x
    if not torch.isfinite(scales).all().item():
        raise ValueError("nonfinite weight in rounding control")
    return data, scales


def unpack(pair):
    """Expand just one packed matrix on its current device, with tiled scratch."""
    import torch

    data, scales = pair
    if (scales.ndim != 2 or not scales.numel() or scales.dtype != torch.bfloat16 or
            data.dtype != torch.uint8 or data.device != scales.device or
            data.shape != (scales.shape[0], scales.shape[1] * 48)):
        raise ValueError("invalid 3-bit matrix")
    rows, groups = scales.shape
    out = scales.new_empty((rows, groups * GROUP))
    for s in _tiles(rows, out.shape[1]):
        _decode(data[s], out[s])
        out[s].view(-1, GROUP).sub_(3).mul_(scales[s].reshape(-1, 1))
    return out
