"""129. Check sizes, gradient flow and isolation of the candidate axis."""
import unittest

import network129 as net


torch = net.torch


class Design(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(net.NAMES, ('decoder', 'ranker'))
        self.assertEqual(net.parameters('decoder'), 39_381_122)
        self.assertEqual(net.parameters('ranker'), 6_576_001)
        with self.assertRaises(KeyError):
            net.parameters('unknown')


@unittest.skipIf(torch is None, 'Requires PyTorch')
class Networks(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(12988)

    def proposals(self):
        # The same prior and observations are used for all candidates.
        x = torch.rand(2, 1, 24, 24, 8).repeat(1, 4, 1, 1, 1)
        x[..., :4] = (x[..., :4] > .5).float()
        x[..., 2:4] *= x[..., :2]
        x[..., 6:] = 0.
        x[:, 0, :, ::4, 6] = 1.
        x[:, 1, :, 2::4, 6] = 1.
        x[:, 2, ::4, :, 7] = 1.
        x[:, 3, 3::4, :, 7] = 1.
        return x

    def test_full_counts(self):
        with torch.device('meta'):
            for name in net.NAMES:
                model = net.build(name)
                self.assertEqual(sum(p.numel() for p in model.parameters()), net.parameters(name))

    def test_shapes_and_gradients(self):
        x = self.proposals()
        for name in net.NAMES:
            model = net.build(name, tiny=True)
            if name == 'decoder':
                data = x[:, 0, ..., :4]
                y = model(data)
                self.assertEqual(tuple(y.shape), (2, 24, 24, 2))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(y, data[..., 2:4])
            else:
                data = x
                y = model(data)
                self.assertEqual(tuple(y.shape), (2, 4))
                target = torch.tensor([.1, -.2, .3, -.2])
                loss = (y-y.mean(1, keepdim=True)-target).square().mean()
            self.assertEqual(y.dtype, torch.float32)
            self.assertTrue(torch.isfinite(y).all())
            loss.backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(model.stem.weight.grad.abs().sum().item(), 0.)
            with self.assertRaises(ValueError):
                model(data[..., :-1])

    def test_ranker_panel_order_and_singleton(self):
        model = net.build('ranker', tiny=True).eval()
        x = self.proposals()
        with torch.no_grad():
            scores = model(x)
            order = [3, 1, 0, 2, 1]
            torch.testing.assert_close(model(x[:, order]), scores[:, order], rtol=1e-5, atol=1e-5)
            for j in range(4):
                single = model(x[:, j:j+1])
                torch.testing.assert_close(single, scores[:, j:j+1], rtol=1e-5, atol=1e-5)
        x.requires_grad_()
        model(x)[0, 1].backward()
        self.assertGreater(x.grad[0, 1].abs().sum().item(), 0.)
        self.assertFalse(x.grad[0, [0, 2, 3]].any())
        self.assertFalse(x.grad[1].any())

    def test_periodic_translation(self):
        x = self.proposals()
        delta = (7, -3)
        shifted = torch.roll(x, delta, (2, 3))
        with torch.no_grad():
            rank = net.build('ranker', tiny=True).eval()
            torch.testing.assert_close(rank(shifted), rank(x), rtol=2e-5, atol=2e-5)
            decode = net.build('decoder', tiny=True).eval()
            expected = torch.roll(decode(x[:, 0, ..., :4]), delta, (1, 2))
            torch.testing.assert_close(decode(shifted[:, 0, ..., :4]), expected, rtol=2e-5, atol=2e-5)
