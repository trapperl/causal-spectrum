"""Synthetic tests of the 183 census, size accounting and stopping rules."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import budget175, guard, protocol183 as plan, regrow, schedule175
    from . import stream175, test_budget175, test_refresh, test_stream175
else:
    import budget175, guard, protocol183 as plan, regrow, schedule175
    import stream175, test_budget175, test_refresh, test_stream175


def pending(first):
    data = test_refresh.evidence(first, mixed=True)
    for (full, _), _, _, _ in data.values():
        full[:, 64:] = 0
    return data


class Protocol(unittest.TestCase):
    def test_augmentation_no_caption_hint(self):
        args = test_stream175.inputs(8)
        a = stream175.augment(args, -1, 16, 8, 0, allow_flip=False)
        args[2][:, 0] = 65
        b = stream175.augment(args, -1, 16, 8, 0, allow_flip=False)
        for k in (0, 1, 3, 4, 5):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue(np.all(a[4][:, 0, 0, 0] < a[4][:, 0, 0, -1]))

    def test_eligibility_stays_out_of_av(self):
        order = test_refresh.schedule(183)
        bank = plan.Bank(0, order)
        with self.assertRaises(RuntimeError):
            bank.observe(test_refresh.evidence(order[0]), order[0])
        for first in order[::8]:
            data = pending(first)
            bank.observe(data, first)
            self.assertFalse(data[1][0][0][:, 64:].any())
        loaded = plan.Bank(0, order)
        loaded.load_state_dict(bank.state_dict(), 1200)
        for i in range(0, 8, 2):
            x, _, src = loaded.rows(i)
            self.assertEqual(x.shape, (1200*24, 73))
            self.assertFalse(x[:, 64:].any())
            av, y, keep = loaded.rows(i+1)
            np.testing.assert_array_equal(keep, src[src % 3 != 0])
            np.testing.assert_array_equal(av, x[src % 3 != 0, :64])
            np.testing.assert_array_equal(y, keep.astype(np.uint8))

    def test_endpoint(self):
        rates = [plan.learning_rate(k) for k in range(plan.ROUNDS)]
        self.assertAlmostEqual(rates[0], 3e-4)
        self.assertAlmostEqual(rates[-1], 3e-5)
        self.assertTrue(np.all(np.diff(rates) < 0))
        final = schedule175.steps(plan.ROUNDS, 0, plan.BATCH)
        self.assertEqual(final, 32912)
        for n, step in [(400, final-1), (399, final), (400, final)]:
            raw = dict(records=n, forecast_pass={'reference': True, 'enhanced': False},
                       math_advantage=False)
            result = plan.decide(raw, step)
            self.assertNotIn('math_advantage', result)
            self.assertEqual(result['decision'] is not None, n == 400 and step == final)

    def test_graph_bound_and_budget(self):
        min_role = regrow._cost(SimpleNamespace(fields=[0], rows=[0, 1]))
        count = (4*guard.MIB - regrow.BASE)//min_role
        self.assertEqual(count*4*3, 8928)
        self.assertGreaterEqual(plan.CAPACITY, count*4*3)
        self.assertEqual(plan.CAPACITY, plan.READOUT_BYTES//16384)
        pair = [test_budget175.arm(k, 51_971_008) for k in (False, True)]
        limit = budget175.max_existing(guard.DISK183)
        self.assertEqual(limit, 21_611_002_367)
        report = budget175.preflight(pair, limit, disk=guard.DISK183)
        self.assertLess(report['projected_snapshot_bytes'], guard.LARGE_SLOT)
        with self.assertRaises(RuntimeError):
            budget175.preflight(pair, limit+1, disk=guard.DISK183)
        pair[1].model.corrections = range(2049)
        with self.assertRaises(RuntimeError):
            budget175.preflight(pair, 1, disk=guard.DISK176)
        pair[1].model.corrections = range(plan.CAPACITY)
        budget175.preflight(pair, 1, disk=guard.DISK183)
        pair[1].model.corrections = range(plan.CAPACITY+1)
        with self.assertRaises(RuntimeError):
            budget175.preflight(pair, 1, disk=guard.DISK183)

    def test_output_isolation(self):
        pin = 'a'*40
        with tempfile.TemporaryDirectory() as root, patch.object(guard, 'RUNS', Path(root)), \
                patch.object(guard, '_verified', (pin, guard.now(), guard.utc())):
            def make(name, resume=False):
                return guard.Guard(Path(root)/name, pin, 1, 'example', slot=guard.LARGE_SLOT,
                                   disk=guard.DISK183, continuation=resume)
            for name in ('176-paired', '175-paired', 'sub/183-paired'):
                with self.assertRaises(RuntimeError):
                    make(name)
            with self.assertRaises(RuntimeError):
                make('183-paired', resume=True)
            with make('183-paired') as g:
                self.assertEqual(g.identity['disk_bytes'], 25_000_000_000)
                g.save(lambda f: f.write(b'pair'), lambda f: f.read() == b'pair',
                       {'epoch': 0}, status='complete')
            with self.assertRaises(FileExistsError), make('183-paired'):
                self.fail()


if __name__ == '__main__':
    unittest.main()
