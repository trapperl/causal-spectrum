"""Large paired JEPA for 96-pixel frames, 16 kHz waveforms and UTF-8 text.

The packet, context and prediction codes stay 128-dimensional so all five
mathematical losses, probe questions and expanding prediction directions can
operate on them directly. Only the context model sees a sequence of packets.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from . import net
else:
    import net


D = net.D
PIXELS = 96
SAMPLES = 2000
# Exact production base counts, independent of the optional role directions.
# Each arm owns one trainable set and one frozen sensory copy.
TRAINABLE = 51_942_112
SENSOR_PARAMS = 8_804_256


class Residual(nn.Module):
    def __init__(self, layer, width, kernel):
        super().__init__()
        self.path = nn.Sequential(
            net._conv(layer, width, width, kernel, 1),
            layer(width, width, kernel, padding=kernel // 2, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.silu(x + self.path(x))


def _stack(layer, inputs, widths, kernels, strides, blocks):
    layers = []
    for width, kernel, stride, count in zip(widths, kernels, strides, blocks, strict=True):
        layers.append(net._conv(layer, inputs, width, kernel, stride))
        layers.extend(Residual(layer, width, kernels[-1]) for _ in range(count))
        inputs = width
    return layers


def _code(inputs):
    return nn.Sequential(nn.Linear(inputs, D, bias=False), nn.LayerNorm(D))


class Caption(net.Caption):
    """Three stride-two stages keep the eight-byte support mask of 173."""
    def __init__(self, widths):
        nn.Module.__init__(self)
        channels = 16 if widths[0] == 8 else 64
        self.bytes = nn.Embedding(257, channels, padding_idx=0)
        self.net = nn.Sequential(*_stack(nn.Conv1d, channels, widths[1:],
                                         (5, 5, 5), (2, 2, 2), (1, 1, 2)))
        self.head = _code(widths[-1])


class Sensors(net.Sensors):
    def __init__(self, tiny):
        nn.Module.__init__(self)
        widths = (8, 16, 24, 32) if tiny else (48, 96, 192, 256)
        # Preserve a 3x3 grid for position and eight ordered time bins for
        # sound. No normalization uses a different example in the batch.
        self.image = nn.Sequential(
            *_stack(nn.Conv2d, 3, widths, (7, 3, 3, 3), (4, 2, 2, 2), (0, 1, 1, 2)),
            nn.Flatten(), _code(9 * widths[-1]),
        )
        self.sound = nn.Sequential(
            *_stack(nn.Conv1d, 1, widths, (31, 11, 7, 5), (5, 5, 5, 2), (0, 1, 1, 2)),
            nn.Flatten(), _code(8 * widths[-1]),
        )
        self.text = Caption(widths)

    def packets(self, rgb, audio, text):
        n = rgb.size(0)
        if (rgb.shape != (n, 3, PIXELS, PIXELS) or audio.shape != (n, SAMPLES)
                or text.shape != (n, 256)):
            raise ValueError('invalid 175 sensory packet')
        image, sound = self.av(rgb, audio)
        return torch.stack((image, sound, self.text(text)), dim=1)


def _gate(inputs, width):
    return nn.Sequential(nn.Linear(inputs, 2 * width), nn.GLU(dim=-1), nn.LayerNorm(width))


class Context(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.enter = _gate(inputs, width)
        self.update = nn.Sequential(nn.Linear(width, 2 * width), nn.GLU(dim=-1),
                                    nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.out = _code(width)

    def forward(self, x):
        hidden = self.enter(x)
        return self.out(self.norm(hidden + self.update(hidden)))


class Head(net.Head):
    def __init__(self, width):
        nn.Module.__init__(self)
        self.memory = nn.Linear(256, D, bias=False)
        self.relay = _gate(2 * D, width)
        self.out = _code(D + width)


class JEPA(net.JEPA):
    """Matched architecture for both learners. tiny is for synthetic CI only."""
    disable_av_text = False

    def __init__(self, tiny=False):
        nn.Module.__init__(self)
        hidden, head, delay = (64, 64, 16) if tiny else (1024, 768, 64)
        self.online = Sensors(tiny)
        self.target = copy.deepcopy(self.online).requires_grad_(False).eval()
        self.history = nn.GRU(2 * D, hidden, num_layers=4, batch_first=True)
        self.horizon = nn.Embedding(17, delay)
        # Concatenate the latest observation with temporal history. Image
        # and sound can also use text, the caption predictor cannot.
        av = hidden + delay + 2 * D
        self.context = nn.ModuleList(Context(n, hidden) for n in (av + D, av + D, av))
        self.heads = nn.ModuleList(Head(head) for _ in range(3))
        self.readout = nn.Linear(D, 256)

    def forward(self, x, s, t, horizon, memory, return_aux=False):
        n = x.size(0)
        if (x.shape != (n, 16, 3, PIXELS, PIXELS) or s.shape != (n, 16, SAMPLES)
                or t.shape != (n, 256) or horizon.shape != (n,)
                or memory.shape != (n, 3, 256)):
            raise ValueError('invalid 175 history, horizon or memory shape')
        rgb, pcm = x.flatten(0, 1), s.flatten(0, 1)
        if self.training and torch.is_grad_enabled() and x.is_cuda:
            # Non-reentrant checkpointing also supports autograd.grad for
            # the encoder gradient measurements. Both paths are deterministic.
            image, sound = checkpoint(self.online.av, rgb, pcm, use_reentrant=False,
                                      preserve_rng_state=False)
        else:
            image, sound = self.online.av(rgb, pcm)
        image = image.reshape(n, 16, D)
        sound = sound.reshape(n, 16, D)
        with torch.autocast(device_type=x.device.type, enabled=False):
            history = torch.cat((image, sound), dim=-1).float()
            _, hidden = self.history(history)
        av = torch.cat((hidden[-1], history[:, -1], self.horizon(horizon.long())), dim=-1)
        text = self.online.text(t)
        # A whole-record caption is privileged information for 183. Keep
        # its online representation for the spread loss, outside AV inputs.
        conditioning = torch.zeros_like(text) if self.disable_av_text else text
        full = torch.cat((av, conditioning), dim=-1)
        features = torch.stack((self.context[0](full), self.context[1](full),
                                self.context[2](av)), dim=1)
        pred = torch.stack([head(features[:, k], memory[:, k])
                            for k, head in enumerate(self.heads)], dim=1)
        if not return_aux:
            return pred
        return pred, {
            'context': features,
            'online': torch.stack((image[:, -1], sound[:, -1], text), dim=1),
            'have_text': t.ne(0).any(dim=1),
        }
