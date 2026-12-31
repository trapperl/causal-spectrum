"""CPU fixtures. Run python3 -B test_signal183.py in this directory."""
import math
import unittest

import torch

if __package__:
    from . import net175, signal183 as signal
else:
    import net175
    import signal183 as signal


def ticks(n=2):
    return torch.zeros(n, 3, 96, 96), torch.zeros(n, 2000)


class TestSignal(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)

    def test_tile_order_and_band_power(self):
        rgb, pcm = ticks()
        rgb[0, 1, 12:24, 36:48] = .75
        rgb[0, 2, :6, :12] = -1.
        pcm[0] = .5 * torch.sin(torch.arange(2000) * (2. * math.pi * 1125 / 16000))
        image, sound = signal.features(rgb, pcm)
        self.assertEqual(image.shape, (2, 192))
        self.assertEqual(sound.shape, (2, 32))
        self.assertEqual(image[0, 64 + 8 + 3].item(), .75)
        self.assertEqual(image[0, 128].item(), -.5)
        self.assertEqual(image.count_nonzero().item(), 2)
        self.assertEqual(sound[0].argmax().item(), 4)
        self.assertAlmostEqual(sound[0, 4].item(), 1. + math.log10(.125) * 2./9., places=5)
        torch.testing.assert_close(sound[1], -torch.ones(32))
        self.assertTrue(torch.isfinite(sound).all())
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            alone = signal.features(rgb[:1], pcm[:1])
        for actual, expected in zip(alone, (image, sound)):
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected[:1])

    def test_count_and_exact_initial_carry(self):
        model = signal.JEPA(tiny=True)
        count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertEqual(count(model) - count(net175.JEPA(tiny=True)), 28896)
        self.assertEqual(signal.TRAINABLE, 51_971_008)
        self.assertTrue(model.disable_av_text)
        rgb, pcm = ticks()
        rgb.uniform_(-1., 1.)
        pcm.uniform_(-.2, .2)
        pred = torch.randn(2, 3, 128)
        torch.testing.assert_close(model.forecast_signal(pred, rgb, pcm),
                                   signal.features(rgb, pcm), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            signal.features(rgb, pcm[:, :-1])
        with self.assertRaises(ValueError):
            model.forecast_signal(pred[:, :2], rgb, pcm)

    def test_loss_training_and_clamp(self):
        model = signal.JEPA(tiny=True)
        pred, target = torch.randn(2, 3, 128), torch.randn(2, 3, 128)
        have = torch.tensor([True, False])
        aux = dict(online=pred.clone(), have_text=have)
        old = net175.JEPA.loss(model, pred, target, have, aux)
        torch.testing.assert_close(model.loss(pred, target, have, aux), old)
        torch.testing.assert_close(model.loss(pred, target, have),
                                   net175.JEPA.loss(model, pred, target, have))
        rgb, pcm = ticks()
        y, a = ticks()
        y.fill_(.5)
        a.uniform_(-.1, .1)
        aux['signal'] = rgb, pcm, y.requires_grad_(), a.requires_grad_()
        future = signal.features(y, a)
        cost = model.loss(pred, target, have, aux)
        torch.testing.assert_close(cost, old + 2. * (.25 + (future[1] + 1.).square().mean()))
        cost.backward()
        self.assertIsNone(y.grad)
        self.assertIsNone(a.grad)
        for head in model.signal_heads:
            self.assertGreater(head.weight.grad.norm().item(), 0.)
            self.assertGreater(head.bias.grad.norm().item(), 0.)
        with torch.no_grad():
            model.signal_heads[0].bias.fill_(2.)
            model.signal_heads[1].bias.fill_(-2.)
        image, sound = model.forecast_signal(pred, rgb, pcm)
        torch.testing.assert_close(image, torch.ones_like(image))
        torch.testing.assert_close(sound, -torch.ones_like(sound))
        model.zero_grad(set_to_none=True)
        model.loss(pred, target, have, aux).backward()
        self.assertTrue((model.signal_heads[0].bias.grad > 0.).all())
        self.assertTrue((model.signal_heads[1].bias.grad < 0.).all())

    def test_corrected_av_codes_receive_gradients_but_text_cannot_leak(self):
        model = signal.JEPA(tiny=True)
        with torch.no_grad():
            for head in model.signal_heads:
                head.weight[:, 0].fill_(.01)
        rgb, pcm = ticks()
        pcm.uniform_(-.2, .2)
        pred = torch.randn(2, 3, 128, requires_grad=True)
        outputs = model.forecast_signal(pred, rgb, pcm)
        changed = pred.detach().clone()
        changed[:, 2] += 99.
        torch.testing.assert_close(model.forecast_signal(changed, rgb, pcm), outputs)
        sum(v.sum() for v in outputs).backward()
        self.assertTrue((pred.grad[:, :2].norm(dim=-1) > 0.).all())
        self.assertEqual(pred.grad[:, 2].count_nonzero().item(), 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
