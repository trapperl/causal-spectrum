"""023. Isolate the attachment from the evaluator with a toy linear camera task."""
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import glide_model as gm
import glide_scene as env
import glide_vision as vision
import inquiry_jepa as attach
from jepa.model import JEPA
from jepa import train
from jepa.evaluate import ridge


BASE = 2097297


def step(world, p, v, action):
    force = gm.BUTTONS[action] * world['gain'].reshape((len(p),) + (1,) * (p.ndim-1))
    speed = .5 * v + force.reshape(v.shape)
    return (p + speed) % 32, speed


def move(model, p, v, action, method='symbolic', mismatch=False):
    gain = model['gain'] if method == 'symbolic' else -model['gain']
    return step(dict(gain=np.roll(gain, 1) if mismatch else gain), p, v, action)


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        # Exercise the adapter without relying on any of the candidate laws.
        self.enterContext(patch.dict(sys.modules, inquiry_scene=SimpleNamespace(step=step),
                                     inquiry_math=SimpleNamespace(move=move)))
        self.enterContext(patch.multiple(attach, TRAIN=8, TEST=5))
        rng = env.stream(BASE, 3019)
        bg = vision.scene(BASE, 2)
        self.world = dict(bg=bg, gain=np.array([.75, 1.25]))
        discovery = vision.render(bg, rng.uniform(0., 32., (2, 65, 2)), rng)
        self.model = dict(detector=vision.fit(discovery), gain=self.world['gain'].copy())

    def test_repository_training_and_independent_panels(self):
        x, y = attach._training(BASE, self.world)
        self.assertEqual(x.shape, (2, 8*4, 32, 32))
        query = attach._panel(BASE, self.world, True)[0]
        self.assertFalse(np.array_equal(x[:, :20], query))
        host = attach.retrain(BASE, self.world, self.model, steps=1)
        self.assertEqual(host.steps, 1)
        expected = JEPA(attach._seed(BASE))
        def pool(images):
            frames = (images - self.model['detector']['background'][:, None])
            return frames.reshape(2, -1, 16, 2, 16, 2).sum((3, 5)).reshape(-1, 4, 256)
        rng = env.stream(BASE, 3021)
        ids = np.concatenate([rng.permutation(16) for _ in range(4)])
        target = expected.targets(pool(y)[ids])
        expected.update(expected.loss_grad(pool(x)[ids], target)[2], train.LR, train.EMA)
        for group in ('params', 'teacher'):
            for key, value in getattr(expected, group).items():
                np.testing.assert_array_equal(getattr(host, group)[key], value)

    def test_forecasts_match_action_order_and_baseline_states(self):
        query = attach._panel(BASE, self.world, True)[0]
        host = JEPA(attach._seed(BASE))
        p, ok, views, direct = attach._views(host, self.model, query, lambda: None)
        self.assertTrue(ok.all())
        vel = attach._observe(self.model['detector'], query)[1]
        for key, gain in [('attached', self.model['gain']), ('old', -self.model['gain']),
                          ('mismatched', self.model['gain'][::-1])]:
            np.testing.assert_array_equal(views[key][..., :-2], views['host'])
            # Impulse at step 1 and three coasts, v(t+1) = .5 v(t) + force.
            delta = 1.875 * (.5*vel[:, :, None] + gm.BUTTONS[1:] * gain[:, None, None, None])
            np.testing.assert_allclose(views[key][..., -2:], delta, atol=1e-10)
            if key == 'attached':
                np.testing.assert_allclose(direct, (p[:, :, None]+delta) % 32, atol=1e-10)
        np.testing.assert_array_equal(views['linear'], views['host'][..., :10])
        np.testing.assert_array_equal(views['nonneural'][..., -2:], views['attached'][..., -2:])

    def test_readouts_and_compact_export(self):
        guard = Mock()
        x, y = attach._training(BASE, self.world)
        host = attach._train(BASE, self.model['detector'], x, y, 1, guard)
        heads = attach._heads(host, self.model, x, y, guard)
        export = json.dumps(attach._export(BASE, host, heads), indent=2, allow_nan=False)
        self.assertLess(len(export), 70*1024)
        restored = attach.load_heads(json.loads(export))
        p, _, views, _ = attach._views(host, self.model, x, guard)
        observed = vision.encode(self.model['detector'], y)[0]
        target = gm.wrap(observed[0] - p[0].repeat(4, axis=0))
        for name, w in attach.WIDTH.items():
            weight, intercept = ridge(views[name][0].reshape(-1, w), target)
            np.testing.assert_allclose(restored[name][0][0], weight, atol=1e-9)
            np.testing.assert_allclose(restored[name][1][0, 0], intercept, atol=1e-9)
        self.assertGreater(guard.call_count, 7)

    def test_no_held_out_truth_during_fit_or_inference(self):
        original = attach._panel
        totals, first, _ = attach.run(BASE, self.world, self.model, steps=1)
        def altered(base, world, held_out):
            movie, p, v = original(base, world, held_out)
            return (movie, (p+8) % 32, v) if held_out else (movie, p, v)
        with patch.object(attach, '_panel', altered):
            changed, second, _ = attach.run(BASE, self.world, self.model, steps=1)
        self.assertEqual(first, second)
        self.assertEqual(first['trainable'], 1009088)
        for name in attach.ARMS:
            self.assertEqual(totals['endpoint'][name]['n'], 2*5*4)
            self.assertEqual(changed['endpoint'][name]['correct'], 0)
        self.assertEqual(totals['endpoint']['symbolic']['correct'], 2*5*4)

    def test_guard_and_invalid_inputs(self):
        with self.assertRaises(TimeoutError):
            attach.run(BASE, self.world, self.model, Mock(side_effect=TimeoutError))
        with self.assertRaises(ValueError):
            attach.run(BASE, dict(bg=self.world['bg'][:1]), self.model)
        with self.assertRaises(ValueError):
            attach.retrain(BASE, self.world, self.model, steps=0)
        with self.assertRaises(ValueError):
            attach.load_heads(dict(format='bad'))
