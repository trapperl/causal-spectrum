"""126 architecture checks. The job requires every Torch test to run."""
from unittest import TestCase, skipIf

import network126 as net


torch = net.torch


class Design(TestCase):
    def test_counts(self):
        self.assertEqual(net.NAMES, ('small', 'transformer', 'large'))
        self.assertEqual([net.parameters(n) for n in net.NAMES],
                         [7_100_546, 99_353_858, 102_876_034])

    def test_reach_without_the_global_group(self):
        # Six local layers already permit every cell to reach the opposite
        # corner on a 12x12 torus. This says nothing about fitted weights.
        self.assertEqual(set(net._SHIFTS), {(y, x) for y in range(-1, 2)
                                           for x in range(-1, 2) if y or x})
        sites = {(0, 0)}
        for _ in range(net._SIZES['small'][1]):
            sites |= {((y+dy) % 12, (x+dx) % 12) for y, x in sites for dy, dx in net._SHIFTS}
        self.assertEqual(len(sites), 144)


@skipIf(torch is None, 'PyTorch required')
class Network(TestCase):
    def test_full_parameter_counts(self):
        # No full-size optimizer or allocation is needed for shape accounting.
        with torch.device('meta'):
            for name in net.NAMES:
                model = net.build(name)
                self.assertEqual(sum(p.numel() for p in model.parameters()), net.parameters(name))
                self.assertEqual(model.position is not None, name == 'transformer')

    def test_tiny_is_deterministic_and_has_gradients(self):
        x = torch.randn(2, 12, 12, 12, generator=torch.Generator().manual_seed(42))
        for name in net.NAMES:
            before = torch.random.get_rng_state()
            model = net.tiny(name)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 12, 12, 2))
            self.assertTrue(torch.isfinite(out).all())
            with torch.no_grad():
                torch.testing.assert_close(out, net.tiny(name)(x), rtol=1e-5, atol=1e-6)
            out.square().mean().backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(model.stem.weight.grad.abs().sum().item(), 0.)

    def test_transport_at_seams_and_isolation_between_boards(self):
        x = torch.zeros(2, 12, 12, 16)
        x[0, 0, 0] = 1.
        y = net._transport(x)
        for j, (dy, dx) in enumerate(net._SHIFTS):
            self.assertEqual(y[0, dy % 12, dx % 12, j].item(), 1.)
            self.assertEqual(y[0, :, :, j].sum().item(), 1.)
        self.assertTrue(torch.equal(y[..., 8:14], x[..., 8:14]))
        torch.testing.assert_close(y[0, ..., 14:], torch.full_like(y[0, ..., 14:], 1/144))
        self.assertFalse(y[1].any())

    def test_small_is_torus_equivariant(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(126)
            model = net.build('small')
            x = torch.randn(1, 12, 12, 12)
            delta = (-5, 7)
            predicted = model(torch.roll(x, delta, dims=(1, 2)))
            expected = torch.roll(model(x), delta, dims=(1, 2))
            torch.testing.assert_close(predicted, expected, rtol=2e-5, atol=2e-5)
            with self.assertRaises(ValueError):
                model(x[..., :-1])
