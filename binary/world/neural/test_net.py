"""Synthetic CPU checks for the neural predictor. No media or GPU required."""
import unittest

import torch
import torch.nn.functional as F

if __package__:
    from .net import D, JEPA
else:
    from net import D, JEPA


def batch():
    x = torch.randn(4, 16, 3, 32, 32).clamp_(-1, 1)
    s = torch.randn(4, 16, 1000).clamp_(-1, 1)
    t = torch.randint(1, 257, (4, 256))
    t[0, 0] = 256
    t[1, 33:] = 0
    t[3] = 0
    h = torch.tensor([1, 4, 8, 16])
    memory = torch.rand(4, 3, 256)
    memory /= memory.sum(-1, keepdim=True)
    return x, s, t, h, memory


class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workers = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.workers)

    def setUp(self):
        torch.manual_seed(173)
        self.m = JEPA().train()

    def gradient(self, x):
        self.assertIsNotNone(x)
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreater(x.abs().sum().item(), 0)

    @torch.no_grad()
    def test_packets(self):
        x, s, t, _, _ = batch()
        x, s = x[:, -1], s[:, -1]
        self.assertTrue(self.m.online.training)
        self.assertFalse(self.m.target.training)
        z = self.m.online.packets(x, s, t)
        self.assertEqual(z.shape, (4, 3, D))
        torch.testing.assert_close(self.m.target.packets(x, s, t), z)
        # Any one missing sensor leaves the other two embeddings unchanged.
        for k in range(3):
            packets = [x, s, t]
            packets[k] = torch.zeros_like(packets[k])
            a = self.m.online.packets(*packets)
            self.assertFalse(a[:, k].any())
            self.assertTrue(z[:, k].any())
            for j in range(3):
                if k != j:
                    self.assertTrue(torch.equal(a[:, j], z[:, j]))
        # A single encoded zero byte is a real observation.
        t.zero_()
        t[0, 0] = 1
        z = self.m.online.packets(x, s, t)
        self.assertTrue(z[0, 2].any())
        self.assertFalse(z[1:, 2].any())

    def test_training_and_teacher(self):
        m = self.m
        x, s, t, h, memory = batch()
        # Future codes are always produced by the separate sensory copy.
        y = m.target.packets(x[:, -1].flip(0), s[:, -1].flip(0), t)
        self.assertFalse(y.requires_grad)
        old = [w.clone() for w in m.target.parameters()]
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4)
        x.requires_grad_()
        s.requires_grad_()
        memory.requires_grad_()
        pred, aux = m(x, s, t, h, memory, return_aux=True)
        self.assertEqual(pred.shape, (4, 3, D))
        for key in ("context", "online"):
            self.assertEqual(aux[key].shape, pred.shape)
            self.assertTrue(aux[key].requires_grad)
            aux[key].retain_grad()
        logits = m.readout(aux["context"])
        self.assertEqual(logits.shape, (4, 3, 256))
        # Use an arbitrary synthetic semantic class, never a packet byte.
        semantics = torch.arange(12)
        loss = m.loss(pred, y, t.any(1), aux)
        self.assertTrue(torch.isfinite(loss))
        loss = loss + .1 * F.cross_entropy(logits.flatten(0, 1), semantics)
        loss.backward()
        self.gradient(aux["context"].grad)
        self.gradient(aux["online"].grad)
        self.gradient(x.grad[:, 0])
        self.gradient(s.grad[:, 0])
        self.gradient(m.online.image[0][0].weight.grad)
        self.gradient(m.online.sound[0][0].weight.grad)
        self.gradient(m.online.text.bytes.weight.grad[1:])
        self.assertFalse(m.online.text.bytes.weight.grad[0].any())
        self.gradient(m.history.weight_hh_l1.grad)
        self.gradient(m.horizon.weight.grad)
        self.gradient(m.readout.weight.grad)
        for k, head in enumerate(m.heads):
            self.gradient(memory.grad[:, k])
            self.gradient(head.memory.weight.grad)
            gate = head.relay.gated[0].weight.grad
            self.gradient(gate[:D])
            self.gradient(gate[D:])
        opt.step()
        changed = False
        for start, teacher, student in zip(old, m.target.parameters(), m.online.parameters()):
            self.assertFalse(teacher.requires_grad)
            self.assertIsNone(teacher.grad)
            self.assertTrue(torch.equal(start, teacher))
            changed |= not torch.equal(start, student)
        self.assertTrue(changed)
        m.update_ema(.75)
        for start, teacher, student in zip(old, m.target.parameters(), m.online.parameters()):
            torch.testing.assert_close(teacher, .75 * start + .25 * student.detach())
        with self.assertRaises(ValueError):
            m.update_ema(1.1)

    def test_caption_is_hidden(self):
        m = self.m
        x, s, t, h, memory = batch()
        memory.requires_grad_()
        pred, aux = m(x, s, t, h, memory, return_aux=True)
        # Force a change in every text-derived input. Only the text forecast
        # and its context must remain invariant.
        other = memory.detach().clone()
        other[:, :2] = 0
        with torch.no_grad():
            masked, empty = m(x, s, torch.zeros_like(t), h, other, return_aux=True)
        self.assertTrue(torch.equal(pred[:, 2], masked[:, 2]))
        self.assertTrue(torch.equal(aux["context"][:, 2], empty["context"][:, 2]))
        for k in (0, 1):
            self.assertFalse(torch.equal(aux["context"][:, k], empty["context"][:, k]))
        pred[:, 2, 5].sum().backward()
        self.gradient(memory.grad[:, 2])
        self.assertFalse(memory.grad[:, :2].any())
        for p in m.online.text.parameters():
            self.assertTrue(p.grad is None or not p.grad.any())

    @torch.no_grad()
    def test_memory_and_horizon_conditioning(self):
        x, s, t, h, memory = batch()
        memory.zero_()
        pred, aux = self.m(x, s, t, h, memory, return_aux=True)
        self.assertTrue(torch.equal(pred, self.m(x, s, t, h, memory)))
        for k in range(3):
            one = memory.clone()
            one[:, k, 3] = 1
            out, a = self.m(x, s, t, h, one, return_aux=True)
            self.assertTrue(torch.equal(aux["context"], a["context"]))
            for j in range(3):
                self.assertEqual(torch.equal(out[:, j], pred[:, j]), k != j)
        shifted = self.m(x, s, t, h.roll(1), memory)
        for k in range(3):
            self.assertFalse(torch.equal(shifted[:, k], pred[:, k]))

    def test_loss_mask_and_stop_gradient(self):
        pred = torch.randn(4, 3, D, requires_grad=True)
        y = torch.randn_like(pred, requires_grad=True)
        valid = torch.tensor([False, True, False, True])
        baseline = self.m.loss(pred, y, valid)
        q = pred.detach().clone()
        z = y.detach().clone()
        q[~valid, 2] = float("nan")
        z[~valid, 2] = float("nan")
        self.assertTrue(torch.equal(self.m.loss(q, z, valid), baseline))
        baseline.backward()
        self.assertIsNone(y.grad)
        self.assertFalse(pred.grad[~valid, 2].any())
        self.gradient(pred.grad[valid, 2])
        self.gradient(pred.grad[:, :2])
        self.assertTrue(torch.isfinite(self.m.loss(q[:1], z[:1], valid[:1])))

    def test_spread_and_decorrelation(self):
        # Hold the latent predictions perfect. Vary only the auxiliary
        # online codes, with equal unit variance in each non-collapsed case.
        valid = torch.ones(D, dtype=torch.bool)
        v = torch.eye(D) * D**.5
        v = (v - v.mean(0))[:, None, :].expand(-1, 3, -1)

        def penalty(z):
            return self.m.loss(v, v, valid, {"online": z, "have_text": valid})

        healthy = penalty(v)
        tied = penalty(v[..., :1].expand_as(v))
        flat = penalty(torch.ones_like(v))
        self.assertGreater(flat.item(), healthy.item() + .1)
        self.assertGreater(tied.item(), healthy.item() + .1)
        near = (.001 * torch.randn_like(v)).requires_grad_()
        penalty(near).backward()
        self.gradient(near.grad)


if __name__ == "__main__":
    unittest.main()
