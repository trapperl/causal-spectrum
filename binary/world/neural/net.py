"""Predict sensory codes from 16 visible packets and contextual memory.

All three-way axes are in image, sound, caption order. The EMA teacher sees
one target packet at a time. It contains no context model, memory, or readout.
"""
import copy

import torch
from torch import nn
import torch.nn.functional as F


D = 128


def _conv(layer, channels, outputs, width, step):
    return nn.Sequential(
        layer(channels, outputs, width, stride=step, padding=width // 2, bias=False),
        nn.GroupNorm(8, outputs),
        nn.SiLU(),
    )


def _absent_zero(x, code):
    present = x.flatten(1).ne(0).any(1, keepdim=True)
    return code.masked_fill(~present, 0)


class Caption(nn.Module):
    def __init__(self):
        super().__init__()
        self.bytes = nn.Embedding(257, 48, padding_idx=0)
        self.net = nn.Sequential(
            _conv(nn.Conv1d, 48, 64, 5, 2),
            _conv(nn.Conv1d, 64, 96, 5, 2),
            _conv(nn.Conv1d, 96, D, 5, 2),
        )
        self.head = nn.Sequential(nn.Linear(D, D, bias=False), nn.LayerNorm(D))

    def forward(self, text):
        x = self.net(self.bytes(text).transpose(1, 2))
        # Only windows with a real byte vote. Byte 0 is token 1, never padding.
        mask = text.ne(0).reshape(text.size(0), x.size(2), 8).any(-1)
        total = mask.sum(1, keepdim=True).clamp_min(1)
        pooled = x.masked_fill(~mask[:, None, :], 0).float().sum(2) / total
        return _absent_zero(text, self.head(pooled))


class Sensors(nn.Module):
    """No shared normalization statistics across packets or modalities."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            _conv(nn.Conv2d, 3, 32, 5, 2),
            _conv(nn.Conv2d, 32, 64, 3, 2),
            _conv(nn.Conv2d, 64, D, 3, 2),
            _conv(nn.Conv2d, D, D, 3, 1),
            nn.AvgPool2d(2), nn.Flatten(),
            nn.Linear(4 * D, D, bias=False), nn.LayerNorm(D),
        )
        self.sound = nn.Sequential(
            _conv(nn.Conv1d, 1, 32, 15, 5),
            _conv(nn.Conv1d, 32, 64, 9, 4),
            _conv(nn.Conv1d, 64, 96, 5, 2),
            _conv(nn.Conv1d, 96, D, 5, 1),
            nn.AvgPool1d(5), nn.Flatten(),
            nn.Linear(5 * D, D, bias=False), nn.LayerNorm(D),
        )
        self.text = Caption()

    def av(self, rgb, audio):
        image = _absent_zero(rgb, self.image(rgb))
        sound = _absent_zero(audio, self.sound(audio[:, None, :]))
        return image, sound

    def packets(self, rgb, audio, text):
        n = rgb.size(0)
        if (rgb.shape != (n, 3, 32, 32) or audio.shape != (n, 1000)
                or text.shape != (n, 256)):
            raise ValueError("invalid sensory packet")
        image, sound = self.av(rgb, audio)
        return torch.stack((image, sound, self.text(text)), dim=1)


class Relay(nn.Module):
    """Learn a content vector and a multiplicative gate on that content."""

    def __init__(self, inputs):
        super().__init__()
        self.gated = nn.Sequential(nn.Linear(inputs, 2 * D), nn.GLU(dim=-1),
                                   nn.LayerNorm(D))

    def forward(self, x):
        return self.gated(x)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = nn.Linear(256, D, bias=False)
        self.relay = Relay(2 * D)
        self.out = nn.Sequential(nn.Linear(2 * D, D, bias=False), nn.LayerNorm(D))

    def forward(self, context, memory):
        # Preserve the no-evidence zero. The 256 coordinates are probabilities
        # of possible joint events. No hard selection or detached projection.
        value = self.memory(memory * 16.0)
        message = self.relay(torch.cat((context, value), dim=-1))
        return self.out(torch.cat((context, message), dim=-1))


def _spread(z, valid):
    """Per-modality variance floor and mean squared off-diagonal covariance."""
    z = z.float().transpose(0, 1)
    mask = valid.t().unsqueeze(-1)
    n = mask.sum(1, keepdim=True)
    values = z.masked_fill(~mask, 0)
    mean = values.sum(1, keepdim=True) / n.clamp_min(1)
    x = (values - mean).masked_fill(~mask, 0)
    cov = x.transpose(1, 2).bmm(x) / (n - 1).clamp_min(1)
    var = cov.diagonal(dim1=-2, dim2=-1)
    variance = F.relu(1.0 - (var + 1e-4).sqrt()).mean(-1)
    off = cov - torch.diag_embed(var)
    decorrelation = off.square().sum((-2, -1)) / (D * (D - 1))
    enough = n.flatten().gt(1)
    return ((variance + decorrelation) * enough).sum() / enough.sum().clamp_min(1)


class JEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.online = Sensors()
        self.target = copy.deepcopy(self.online).requires_grad_(False).eval()
        self.history = nn.GRU(2 * D, 2 * D, num_layers=2, batch_first=True)
        self.horizon = nn.Embedding(17, 32)
        self.context = nn.ModuleList([Relay(3 * D + 32), Relay(3 * D + 32),
                                      Relay(2 * D + 32)])
        self.heads = nn.ModuleList(Head() for _ in range(3))
        # The auxiliary training objective predicts an index of a joint
        # semantic event. The code predictor never reads a decoded byte.
        self.readout = nn.Linear(D, 256)

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def update_ema(self, momentum=.996):
        if not 0 <= momentum <= 1:
            raise ValueError("invalid EMA momentum")
        # GroupNorm and LayerNorm have no running statistics to synchronize.
        for teacher, student in zip(self.target.parameters(), self.online.parameters()):
            teacher.lerp_(student, 1.0 - momentum)

    def forward(self, x, s, t, horizon, memory, return_aux=False):
        n = x.size(0)
        if (x.shape != (n, 16, 3, 32, 32) or s.shape != (n, 16, 1000)
                or t.shape != (n, 256) or horizon.shape != (n,)
                or memory.shape != (n, 3, 256)):
            raise ValueError("invalid history, horizon or memory shape")
        i, a = self.online.av(x.flatten(0, 1), s.flatten(0, 1))
        i, a = i.reshape(n, 16, D), a.reshape(n, 16, D)
        # Keep the recurrent kernel in FP32 even under CUDA bfloat16 AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            _, hidden = self.history(torch.cat((i, a), dim=-1).float())
        av = torch.cat((hidden[-1], self.horizon(horizon.long())), dim=-1)
        text = self.online.text(t)
        full = torch.cat((av, text), dim=-1)
        # Text never enters the caption forecast, directly or via recurrent
        # state. The caller builds memory[:, 2] from visible AV alone.
        features = torch.stack((self.context[0](full), self.context[1](full),
                                self.context[2](av)), dim=1)
        pred = torch.stack([head(features[:, k], memory[:, k])
                            for k, head in enumerate(self.heads)], dim=1)
        if not return_aux:
            return pred
        return pred, {
            "context": features,
            "online": torch.stack((i[:, -1], a[:, -1], text), dim=1),
            "have_text": t.ne(0).any(dim=1),
        }

    def loss(self, pred, target, have_text, aux=None):
        """Masked cosine distance plus spread of predictions and online codes.

        Supply the auxiliary dictionary from forward for direct regularization
        of the online sensory codes in addition to the prediction gradients.
        """
        if (pred.ndim != 3 or pred.shape[1:] != (3, D)
                or target.shape != pred.shape or have_text.shape != (pred.size(0),)):
            raise ValueError("invalid latent loss input")
        with torch.autocast(device_type=pred.device.type, enabled=False):
            present = have_text.bool()
            av = torch.ones_like(present)
            valid = torch.stack((av, av, present), dim=1)
            hidden = ~valid.unsqueeze(-1)
            prediction = pred.float().masked_fill(hidden, 0)
            future = target.detach().float().masked_fill(hidden, 0)
            cost = 1.0 - F.cosine_similarity(prediction, future, dim=-1)
            loss = cost.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
            loss = loss + 0.2 * _spread(prediction, valid)
            if aux is not None:
                allowed = torch.stack((av, av, present & aux["have_text"]), dim=1)
                loss = loss + 0.2 * _spread(aux["online"], allowed)
            return loss
