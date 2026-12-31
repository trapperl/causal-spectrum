"""Shared, fixed image and sound targets for the two 183 JEPAs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import net175
else:
    import net175


GRID = 8
TILE = net175.PIXELS // GRID
RGB = 3 * GRID * GRID
BANDS = 32
FFT = 2048
WEIGHT = 4.
TRAINABLE = net175.TRAINABLE + (net175.D + 1) * (RGB + BANDS)


@torch.no_grad()
def features(rgb, pcm):
    """One normalized 96px RGB frame and one 125 ms, 16 kHz tick per row.

    Return channel-major 8x8 tile means and 32 log powers, all in [-1, 1].
    Each band spans 250 Hz, excluding its lower edge and including its upper
    edge. Sum one-sided energy before taking logs. No clip or batch statistics.
    """
    n = rgb.size(0)
    if (not n or rgb.shape != (n, 3, net175.PIXELS, net175.PIXELS) or
            pcm.shape != (n, net175.SAMPLES) or pcm.device != rgb.device or
            not rgb.is_floating_point() or not pcm.is_floating_point()):
        raise ValueError('expected normalized 183 audiovisual ticks')
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        image = F.avg_pool2d(rgb.float(), TILE).flatten(1).clamp(-1., 1.)
        window = torch.hann_window(net175.SAMPLES, periodic=True, dtype=torch.float32,
                                   device=pcm.device)
        spectrum = torch.fft.rfft(pcm.float() * window, n=FFT)
        power = spectrum[:, 1:].abs().square()  # omit DC
        power[:, :-1].mul_(2.)  # Nyquist has no negative-frequency partner
        energy = power.reshape(n, BANDS, -1).sum(-1) / (FFT * window.square().sum())
        # -90 to 0 dB relative to unit mean square. Silence maps to -1.
        sound = (1. + (2./9.) * energy.clamp(1.e-9, 1.).log10()).clamp(-1., 1.)
        return image, sound


class JEPA(net175.JEPA):
    """Start at persistence and learn a change from each corrected prediction."""
    disable_av_text = True

    def __init__(self, tiny=False):
        super().__init__(tiny=tiny)
        self.signal_heads = nn.ModuleList(nn.Linear(net175.D, d) for d in (RGB, BANDS))
        for head in self.signal_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _signal(self, pred, rgb, pcm):
        if pred.shape != (rgb.size(0), 3, net175.D):
            raise ValueError('expected a 183 prediction per visible tick')
        with torch.autocast(device_type=pred.device.type, enabled=False):
            code = F.normalize(pred[:, :2].float(), dim=-1) * math.sqrt(net175.D)
            carry = features(rgb, pcm)
            return tuple(carry[k] + head(code[:, k]) for k, head in enumerate(self.signal_heads))

    def forecast_signal(self, pred, rgb, pcm):
        """Only the corrected JEPA output and the last visible tick are needed."""
        return tuple(v.clamp(-1., 1.) for v in self._signal(pred, rgb, pcm))

    def loss(self, pred, target, have_text, aux=None):
        base = super().loss(pred, target, have_text, aux)
        if aux is None or 'signal' not in aux:
            return base
        rgb, pcm, y, a = aux['signal']
        if y.shape != rgb.shape or a.shape != pcm.shape:
            raise ValueError('expected one future tick per history')
        # Penalize overshoot even outside the valid output interval. Clamping
        # during training can strand predictions at the wrong endpoint.
        image, sound = self._signal(pred, rgb, pcm)
        iy, sy = features(y, a)
        return base + (WEIGHT / 2.) * (F.mse_loss(image, iy) + F.mse_loss(sound, sy))
