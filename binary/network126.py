"""126. Two toroidal networks and a pre-norm Transformer on identical cells.

Inputs are float NHWC observations. Outputs are two unnormalized logits per
cell. Only the Transformer has positions. Neither family uses dropout.
"""
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None  # Keep the resource estimates available on NumPy-only hosts.


NAMES = ('small', 'transformer', 'large')
# Width, depth, attention heads (zero selects fixed, parameter-free transport).
_SIZES = dict(small=(384, 6, 0), transformer=(768, 14, 12), large=(896, 16, 0))
_SIDE, _INPUTS, _OUTPUTS = 12, 12, 2
_SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1),
           (-1, -1), (-1, 1), (1, -1), (1, 1))
_Module = nn.Module if torch is not None else object


def parameters(name):
    """Independent count including biases, all affine norms, and positions."""
    w, depth, heads = _SIZES[name]
    common = 17*w+2  # 12->w, final normalization, w->2
    if heads:
        return common+144*w+depth*(12*w*w+13*w)
    return common+depth*(8*w*w+7*w)


def _transport(x):
    """Roll eight narrow groups, keep six parts local and pool the last two.

    All splits are views. The mean is shared only within a board. Its expansion
    uses zero strides until the final concatenation for the dense projection.
    """
    part = x.shape[-1]//16
    *mobile, local, global_group = x.split((part,)*8+(6*part, 2*part), dim=-1)
    moved = [torch.roll(group, delta, dims=(1, 2))
             for group, delta in zip(mobile, _SHIFTS, strict=True)]
    pooled = global_group.mean(dim=(1, 2), keepdim=True).expand_as(global_group)
    return torch.cat((*moved, local, pooled), dim=-1)


def _linear(inputs, outputs, gain=1.):
    layer = nn.Linear(inputs, outputs)
    nn.init.normal_(layer.weight, std=gain*inputs**-0.5)
    nn.init.zeros_(layer.bias)
    return layer


class _Block(_Module):
    def __init__(self, w, depth, heads):
        super().__init__()
        self.heads = heads
        self.scale = (depth*(2 if heads else 1))**-0.5
        if heads:
            self.attn_norm = nn.LayerNorm(w)
            self.qkv = _linear(w, 3*w)
            self.proj = _linear(w, w)
        self.norm = nn.LayerNorm(w)
        self.ffn = nn.Sequential(_linear(w, 4*w), nn.GELU(), _linear(4*w, w))

    def _attention(self, x):
        b, length, w = x.shape
        packed = self.qkv(self.attn_norm(x)).reshape(b, length, 3, self.heads, w//self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        return self.proj(y.transpose(1, 2).reshape(b, length, w))

    def forward(self, x):
        if self.heads:
            x = torch.add(x, self._attention(x), alpha=self.scale)
            y = self.norm(x)
        else:
            # Keep normalization in autocast precision, then move narrow groups
            # in the residual stream's dtype to limit memory traffic.
            y = _transport(self.norm(x).to(dtype=x.dtype))
        return torch.add(x, self.ffn(y), alpha=self.scale)


class _Board(_Module):
    def __init__(self, w, depth, heads):
        super().__init__()
        self.stem = _linear(_INPUTS, w)
        self.position = None
        if heads:
            self.position = nn.Parameter(torch.empty(1, _SIDE**2, w))
            nn.init.normal_(self.position, std=0.2)
        self.blocks = nn.Sequential(*(_Block(w, depth, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(w)
        self.readout = _linear(w, _OUTPUTS, gain=0.2)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (_SIDE, _SIDE, _INPUTS):
            raise ValueError('Expected observations of shape (batch, 12, 12, 12)')
        x = self.stem(x)
        if self.position is not None:
            x = x.flatten(1, 2)+self.position.to(dtype=x.dtype)
        logits = self.readout(self.norm(self.blocks(x)))
        return logits.reshape(x.shape[0], _SIDE, _SIDE, _OUTPUTS)


def build(name):
    """Use the caller's training seed and device."""
    if torch is None:
        raise ModuleNotFoundError('PyTorch is required to train 126')
    return _Board(*_SIZES[name])


def tiny(name):
    """Fixed CPU initialization for parity checks, preserving the training RNG."""
    if torch is None:
        raise ModuleNotFoundError('PyTorch is required for 126 parity checks')
    heads = 2 if _SIZES[name][2] else 0
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(126)
        return _Board(64, 2, heads)
