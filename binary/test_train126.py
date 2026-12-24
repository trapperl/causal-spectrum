"""126. Exercise decisions and recovery on smoke worlds or synthetic scores only."""
from io import BytesIO
from unittest import TestCase, skipIf
from unittest.mock import patch

import numpy as np

import assess126 as audit
import play126
import train126 as train


net, world, torch = train.net, train.world, train.torch


class Protocol(TestCase):
    def test_budget_and_rates(self):
        self.assertEqual(set(train.ORDER), set(net.NAMES))
        self.assertEqual(train.settings()['worlds_per_model'], 524288)
        self.assertEqual(train.rate(255), train.LR)
        self.assertAlmostEqual(train.rate(train.STEPS-1), train.LR*.1)
        for step in (-1, train.STEPS):
            with self.assertRaises(ValueError):
                train.rate(step)
        estimate = train.projection({k: dict(train_s=.5, eval_s=1) for k in net.NAMES})
        self.assertGreater(estimate, 3*train.STEPS*.5)

    def test_counterfactual_planning(self):
        e = world.episode('smoke', 71, 4)
        goals = world.execute(e.start, e.labels, e.commands[:, :4])
        with patch.object(world, 'step', side_effect=AssertionError('Simulator in planner')):
            words, result = world.plan(e.start, e.labels, goals)
        np.testing.assert_array_equal(result, goals)
        options = np.stack([world.execute(e.start, e.labels,
                            np.tile([(j >> k) & 1 for k in (3, 2, 1, 0)], (4, 1)))
                            for j in range(16)])
        np.testing.assert_array_equal(words, (options == goals).all((2, 3)).argmax(0))
        self.assertTrue(all(x.all() for x in world.planning(e, e.labels).values()))

    def test_action_information_and_demo(self):
        calls = []
        def predict(x):
            calls.append(x.copy())
            return np.full((*x.shape[:3], 2), .5)
        rows = audit.assess(predict, 'smoke', 33, 4)
        self.assertEqual(set(rows), set(world.POLICIES))
        self.assertEqual(len(calls), 4)
        self.assertFalse(calls[0][..., 8:].any())
        for x in calls[1:]:
            self.assertTrue((x[..., (8, 10)].sum((1, 2, 3)) == world.GRAINS).all())
        demo = play126.demo(predict, 4)
        self.assertEqual(demo['before'], demo['after'])
        self.assertEqual(demo['grains'], 36)

    def test_world_pairing_and_all_comparisons(self):
        metrics = ('motion', 'links', 'brier', 'both', 'endpoint', 'path', 'goals', 'forecast')
        one = {k: np.ones(8, float) for k in metrics}
        zero = {k: np.zeros(8, float) for k in metrics}
        sample = {n+'.'+p: zero.copy() for n in net.NAMES for p in world.POLICIES}
        sample[audit.TARGET] = one
        row = audit.summarize([sample])
        self.assertTrue(row['paired']['large.random']['motion']['supported'])
        self.assertTrue(row['paired']['large.random']['brier']['adverse'])
        with self.assertRaises(ValueError):
            audit.decision({k: row for k in audit.FINAL})
        row['worlds'] = audit.BATCH*audit.TEST_BATCHES
        checks = audit.decision({k: row for k in audit.FINAL})
        self.assertTrue(checks['passed'])
        sample['small.active']['motion'] = np.ones(8)
        miss = audit.summarize([sample])
        miss['worlds'] = row['worlds']
        checks = audit.decision(dict(familiar=row, regional=miss))
        self.assertTrue(checks['useful'])
        self.assertFalse(checks['passed'] or checks['size_helps'])
        del sample['small.active']
        with self.assertRaises(ValueError):
            audit.summarize([sample])

    @skipIf(torch is None, 'Requires PyTorch')
    def test_resumed_adam_step_matches_cpu(self):
        # A real training step, tensor-only load and Adam state round trip.
        for name in ('large', 'transformer'):
            model = net.tiny(name)
            opt = train.optimizer(model, False)
            train.update(model, opt, 0, *world.training('smoke', 44, 4), device='cpu')
            data = BytesIO()
            torch.save(dict(weights=model.state_dict(), opt=opt.state_dict(),
                            settings=train.settings()), data)
            data.seek(0)
            saved = torch.load(data, map_location='cpu', weights_only=True)
            copy = net.tiny(name)
            copy.load_state_dict(saved['weights'])
            other = train.optimizer(copy, False)
            other.load_state_dict(saved['opt'])
            x, y = world.training('smoke', 45, 4)
            a = train.update(model, opt, 1, x, y, device='cpu')
            b = train.update(copy, other, 1, x, y, device='cpu')
            self.assertAlmostEqual(a, b)
            for first, second in zip(model.parameters(), copy.parameters(), strict=True):
                torch.testing.assert_close(first, second, rtol=0, atol=0)
