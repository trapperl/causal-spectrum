"""Shape-only synthetic tests. No Torch, real checkpoint, or accelerator."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

if __package__:
    from . import budget175 as budget, guard
else:
    import budget175 as budget
    import guard


class Tensor:
    def __init__(self, count, width=4, trainable=False):
        self.count, self.width = count, width
        self.requires_grad = trainable
        self.grad = None

    def element_size(self):
        return self.width

    def numel(self):
        return self.count


def module(params, buffers=()):
    return SimpleNamespace(parameters=lambda: iter(params), buffers=lambda: iter(buffers))


def arm(enhanced, count=51_942_112, sensors=8_804_256):
    active, teacher = Tensor(count, trainable=True), Tensor(sensors)
    model = module([active, teacher])
    model.target = module([teacher])
    return SimpleNamespace(model=model, enhanced=enhanced, anchor=None,
                           optimizer=SimpleNamespace(state={}))


class Budget(unittest.TestCase):
    def test_pair_and_forecast(self):
        arms = [arm(False), arm(True)]
        report = budget.preflight(arms, budget.MAX_EXISTING)
        self.assertEqual(report['max_existing_bytes'], 18_644_556_799)
        self.assertEqual(report['slot_bytes'], 1536*guard.MIB)
        self.assertEqual(report['enhanced']['optimizer_bytes'], 0)
        self.assertEqual(report['reference']['ema_bytes'], 4*8_804_256)
        self.assertEqual(report['projected_snapshot_bytes'], 1_352_261_760 + 8 +
                         2048*(128*12+4) + budget.EXTRA_BYTES)
        self.assertEqual(report['projected_training_bytes'], 1_767_798_656 + 8 +
                         2048*(128*16+4))
        self.assertLess(report['projected_snapshot_bytes'], budget.SLOT)
        arms[1].anchor = module([Tensor(8_804_256)])
        self.assertEqual(budget.measure(arms)['projected_snapshot_bytes'],
                         report['projected_snapshot_bytes'])
        arms[1].model.corrections = {'c': Tensor(128)}
        self.assertEqual(budget.measure(arms)['projected_training_bytes'],
                         report['projected_training_bytes']-(128*16+4))

    def test_retained_pair(self):
        pair = [arm(False), arm(True)]
        limit = 19_644_556_799
        self.assertEqual(budget.max_existing(guard.DISK176), limit)
        with self.assertRaises(RuntimeError):
            budget.preflight(pair, limit)
        report = budget.preflight(pair, limit, disk=guard.DISK176)
        self.assertEqual(report['max_existing_bytes'], limit)
        with self.assertRaises(RuntimeError):
            budget.preflight(pair, limit+1, disk=guard.DISK176)
        with self.assertRaises(RuntimeError):
            budget.preflight(pair, limit, disk=guard.DISK176+1)

    def test_measured_state(self):
        arms = [arm(False, 200, 60), arm(True, 200, 60)]
        a = arms[1]
        p = next(a.model.parameters())
        p.grad = Tensor(200)
        a.optimizer.state[p] = dict(exp_avg=Tensor(200), exp_avg_sq=Tensor(200),
                                    step=Tensor(1), config=None)
        guard.RUNS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=guard.RUNS) as folder:
            f = Path(folder)/'size'
            f.write_bytes(b'12345')
            report = budget.measure(arms, snapshot=f, peak_allocated=1234, peak_reserved=4096)
        self.assertEqual(report['enhanced']['gradient_bytes'], 800)
        self.assertEqual(report['enhanced']['optimizer_bytes'], 1604)
        self.assertEqual(report['snapshot_bytes'], 5)
        self.assertEqual(report['peak_allocated_bytes'], 1234)
        self.assertEqual(report['peak_reserved_bytes'], 4096)
        json.dumps(report, allow_nan=False)
        self.assertEqual(budget.preflight(arms, 0)['reference']['trainable_parameters'], 200)

    def test_limits(self):
        pair = [arm(False), arm(True)]
        budget.preflight(pair, 17_760_000_000)
        for value in (-1, budget.MAX_EXISTING+1, 20_000_000_000):
            with self.assertRaises(RuntimeError):
                budget.preflight(pair, value)
        with self.assertRaises(RuntimeError):
            budget.preflight(pair[::-1], 0)
        with self.assertRaises(RuntimeError):
            budget.preflight([arm(False, 100_000_000), arm(True, 100_000_000)], 0)
        next(pair[0].model.parameters()).width = 2
        with self.assertRaises(RuntimeError):
            budget.preflight(pair, 0)


if __name__ == '__main__':
    unittest.main()
