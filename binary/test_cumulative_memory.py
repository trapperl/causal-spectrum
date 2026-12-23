"""025. Check transfer, bounded memory, counterbalancing and evaluation isolation."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np

import cumulative_experiment as ex
import cumulative_memory as memory
import cumulative_scene as scene
import scientist_model as sm


IDS = np.asarray(ex.study24.FIXED)
BASE = 2683500


def teach(lib, k, gain=.42):
    y = sm.GRID+gain*np.sin(np.pi*k*sm.GRID)
    return lib.update(y, IDS, sm.DESIGN[IDS] @ y, 42, sm.DESIGN[42] @ y)


class MemoryTests(unittest.TestCase):
    def test_fast_inference_keeps_same_winners(self):
        trials, readings, _ = ex._exam(BASE)
        lib = memory.Library()
        for k in (1, 2, 3, 4):
            teach(lib, k)
            teach(lib, k, .36)
        for bank in ((), lib.snapshot(), lib.snapshot(recent=True)):
            bot = sm.Scientist(len(readings), bank)
            for j, choice in enumerate(trials):
                bot.update(np.full(len(readings), choice), readings[:, j])
                means, names = memory.predict(bank, trials[:j+1], readings[:, :j+1])
                np.testing.assert_allclose(means, bot.curve, atol=2e-11)
                self.assertEqual(names, [bot.names[i] for i in bot.winner])

    def test_confirm_and_resume_pending(self):
        lib = memory.Library()
        self.assertEqual(teach(lib, 1)['action'], 'skip')
        self.assertFalse(lib.slots)
        copy = memory.restore(json.loads(json.dumps(lib.export())))
        self.assertEqual(teach(lib, 1, -.35), teach(copy, 1, -.35))
        self.assertEqual(len(copy.slots), 1)
        self.assertEqual(copy.export(), lib.export())
        self.assertEqual(memory.restore(copy.export()).export(), lib.export())

    def test_lru_and_snapshot(self):
        lib = memory.Library()
        for k in range(1, 5):
            teach(lib, k)
            self.assertEqual(teach(lib, k, .38)['action'], 'add')
        frozen = lib.snapshot()
        originals = np.array(frozen)
        self.assertEqual(teach(lib, 1)['action'], 'revise')
        self.assertIsNot(frozen[0], lib.snapshot()[0])
        teach(lib, 5)
        event = teach(lib, 5)
        self.assertEqual((event['action'], event['removed'], event['id']), ('evict', 2, 5))
        self.assertEqual([s['id'] for s in lib.slots], [1, 3, 4, 5])
        np.testing.assert_array_equal(frozen, originals)
        self.assertIs(lib.snapshot(recent=True)[0], lib.snapshot()[-1])

    def test_veto_and_reversed_path(self):
        lib = memory.Library()
        teach(lib, 1)
        teach(lib, 1)
        before = lib.export()['slots'][0]
        with patch.object(sm, 'compress', return_value=dict(coef=[0.], denom=0.)):
            self.assertEqual(teach(lib, 1)['action'], 'retain')
        after = lib.export()['slots'][0]
        self.assertEqual(after, dict(before, last=3))
        for value in (IDS[0], 624-IDS[0]):
            with self.assertRaises(ValueError):
                lib.update(sm.GRID, IDS, sm.DESIGN[IDS] @ sm.GRID, value, np.zeros(4))
        self.assertEqual(lib.tick, 3)

    def test_reject_invalid_model(self):
        lib = memory.Library()
        teach(lib, 2)
        teach(lib, 2)
        obj = lib.export()
        for row in (dict(pending=[0]), dict(tick=-1), dict(slots=obj['slots']*2),
                    dict(serial=0), dict(pending=[float('nan')]*33)):
            with self.assertRaises(ValueError):
                memory.restore(dict(obj, **row))

    def test_order_balance(self):
        for p in zip(*scene.ORDERS):
            self.assertEqual(sorted(p), list(range(4)))
        pairs = Counter((a, b) for order in scene.ORDERS for a, b in zip(order, order[1:]))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {1})

    def test_exam_has_no_feedback(self):
        w = scene.worlds(BASE, 16)
        data = ex._discovery(BASE, w, ex.study24.Planner(None, False), lambda: None)
        tape = {}
        t, model = ex._course(BASE, w, data, ex._exam(BASE), lambda: None, tape)
        ids, y, (x, z) = ex._exam(BASE+1)
        other = {}
        alt, result = ex._course(BASE, w, data, (ids, y, (x, z+100)), lambda: None, other)
        self.assertEqual(model, result)
        self.assertEqual(tape, other)
        self.assertNotEqual(t['panel4'], alt['panel4'])
        for j in range(9):
            row = t[f'panel{j}']
            self.assertEqual(row['cold'], t['panel0']['live'])
            self.assertEqual(row['frozen'], t[f'panel{min(4, j)}']['live'])
            self.assertEqual(t[f'mix{j}']['live'], t[f'composition{j}']['live'])
            self.assertEqual(t[f'pair_use{j}']['live']['n'], 12)
        self.assertEqual(t['composition0']['live'], t['composition0']['singles'])
        acc = t['acceleration']
        self.assertEqual(acc['end']['correct'], sum(t[f'panel{j}']['live']['correct'] for j in (0, 4)))
        self.assertEqual(acc['start']['correct'], 2*t['panel2']['live']['correct'])
        self.assertEqual(t['panel0']['live']['n'], 28*2*64)
        self.assertEqual(sum(r['correct'] for r in t['events'].values()), 16)

    def test_cuda_complete_block(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        cpu, _ = ex.block('025', BASE, 16)
        gpu, _ = ex.block('025', BASE, 16, torch, True)
        self.assertEqual(cpu['comparisons'], 50000)
        self.assertEqual(gpu, cpu)


if __name__ == '__main__':
    unittest.main()
