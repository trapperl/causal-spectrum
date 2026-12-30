"""Synthetic checks of the production 175 dimensions and small CPU gradients."""
import unittest

import torch

if __package__:
    from . import memory, net175, objective
else:
    import memory, net175, objective


def sample():
    x = torch.rand(4, 16, 3, 96, 96) * 2 - 1
    s = torch.rand(4, 16, 2000) * 2 - 1
    t = torch.randint(1, 257, (4, 256))
    t[1, 12:] = 0
    t[3].zero_()
    h = torch.tensor([1, 4, 8, 16])
    law = torch.rand(4, 3, 256)
    return x, s, t, h, law / law.sum(-1, keepdim=True)


class LargeNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(175)

    def test_production_capacity(self):
        # Allocate only shapes. The real paired worker measures allocator
        # peaks separately, after creation of AdamW's lazy moments.
        with torch.device('meta'):
            model = net175.JEPA()

        def count(module):
            return sum(p.numel() for p in module.parameters())

        for module, expected in (
                (model.online.image, 4_145_072), (model.online.sound, 2_465_264),
                (model.online.text, 2_193_920), (model.history, 22_831_104),
                (model.horizon, 1_088), (model.context, 18_640_640),
                (model.heads, 1_632_000), (model.readout, 33_024)):
            self.assertEqual(count(module), expected)
        self.assertEqual(count(model.online), net175.SENSOR_PARAMS)
        self.assertEqual(count(model.target), net175.SENSOR_PARAMS)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),
                         net175.TRAINABLE)
        self.assertEqual(count(model), net175.TRAINABLE + net175.SENSOR_PARAMS)

    def test_training_math_and_teacher(self):
        model = net175.JEPA(tiny=True).train()
        self.assertFalse(model.target.training)
        x, s, t, h, law = sample()
        target = model.target.packets(x[:, -1].flip(0), s[:, -1].flip(0), t)
        self.assertFalse(target.requires_grad)
        self.assertFalse(target[-1, 2].any())
        x.requires_grad_()
        s.requires_grad_()
        law.requires_grad_()
        pred, aux = model(x, s, t, h, law, return_aux=True)
        self.assertEqual(pred.shape, (4, 3, 128))
        self.assertEqual(aux['context'].shape, pred.shape)
        self.assertEqual(aux['online'].shape, pred.shape)
        have = t.ne(0).any(1)
        self.assertTrue(torch.equal(have, aux['have_text']))
        base = model.loss(pred, target, have, aux)
        evidence = [memory.empty(4) for _ in range(2)]
        for view in evidence:
            view['law'][:, 3] = 1.
            view['same'][0, 1, 0] = 1.
            view['different'][0, 2, 1] = 1.
            view['mask'][:, 0] = 1.
            view['compose'][:, 0] = .7
        terms = objective.losses(model, aux, target, have, evidence)
        self.assertEqual(set(terms), set(objective.NAMES))
        balance = objective.Balance()
        loss = balance.combine(model, base, terms, 1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for g in (x.grad[:, 0], s.grad[:, 0], law.grad, model.readout.weight.grad,
                  model.online.text.bytes.weight.grad, model.history.weight_hh_l3.grad,
                  model.horizon.weight.grad, model.context[2].update[0].weight.grad):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum().item(), 0)
        for p in model.target.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        old = [p.clone() for p in model.target.parameters()]
        optimizer = torch.optim.AdamW(model.online.parameters(), lr=0.0003)
        optimizer.step()
        model.update_ema(.5)
        changed = False
        for previous, teacher, online in zip(old, model.target.parameters(), model.online.parameters()):
            torch.testing.assert_close(teacher, .5 * previous + .5 * online.detach())
            changed |= not torch.equal(previous, teacher)
        self.assertTrue(changed)

    @torch.no_grad()
    def test_no_caption_leakage(self):
        model = net175.JEPA(tiny=True).eval()
        x, s, t, h, law = sample()
        pred, aux = model(x, s, t, h, law, return_aux=True)
        altered = law.clone()
        altered[:, :2].zero_()
        masked, alt = model(x, s, torch.zeros_like(t), h, altered, return_aux=True)
        self.assertTrue(torch.equal(aux['context'][:, 2], alt['context'][:, 2]))
        self.assertTrue(torch.equal(pred[:, 2], masked[:, 2]))
        self.assertFalse(torch.equal(pred[:, :2], masked[:, :2]))
        changed = model(x, s, t, h.roll(1), law)
        for k in range(3):
            self.assertFalse(torch.equal(changed[:, k], pred[:, k]))
        with self.assertRaises(ValueError):
            model(x[..., :32, :32], s, t, h, law)
        with self.assertRaises(ValueError):
            model.online.packets(x[:, -1], s[:, -1, :1000], t)


if __name__ == '__main__':
    unittest.main()
