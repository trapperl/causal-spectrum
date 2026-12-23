"""Check 010 against direct counts, full response tables and saved-model use."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import world_model as wm


def observations():
    """A different fixture from the benchmark. Press 1 can depend on press 0."""
    x = np.broadcast_to(np.arange(256), (1, 4, 256))
    y = x.copy() & 15
    y[:, 0] ^= 1
    y[:, 1] ^= 2*((x[:, 1] & 17) == 17)
    y[:, 2] ^= 4*(((x[:, 2] >> 2) ^ (x[:, 2] >> 7)) & 1)
    return x, y


def reference(x, y, degree, bit, k):
    """Scalar correlation sums over one button's actual transitions."""
    counts = {}
    for mask in range(256):
        if mask.bit_count() <= degree:
            counts[mask] = sum(
                (1 if ((int(a) ^ int(b)) >> bit) & 1 else -1)
                * (-1)**((mask & int(a)).bit_count())
                for a, b in zip(x, y))
    order = sorted(counts, key=lambda m: (-abs(counts[m]), m))[:k]
    return order, [counts[m] for m in order]


class WorldModelTests(unittest.TestCase):
    def test_attach_preserves_host_and_equals_scalar_vectors(self):
        x, y = observations()
        model = wm.fit(x[:, :, ::3], y[:, :, ::3])
        x = x[:, :, 2:14]
        host = np.random.default_rng(8888).normal(size=(*x.shape, 17)).astype(np.float32)
        z = wm.attach(model, x, host)
        np.testing.assert_array_equal(z[..., :17], host, strict=True)
        for b, t in np.ndindex(4, 12):
            a = int(x[0, b, t])
            np.testing.assert_array_equal(z[0, b, t, 17:], wm.vector(model, a % 16, a//16, b),
                                          strict=True)
        with self.assertRaises(ValueError):
            wm.attach(model, x, host[0])
        with self.assertRaises(ValueError):
            wm.attach(model, x, host*np.nan)

    def test_train_on_observed_next_masks(self):
        x, y = observations()
        m = wm.fit(x, y)
        self.assertEqual(m['masks'].shape, (1, 4, 4, 4))
        np.testing.assert_array_equal(m['masks'][0, 1, 1], [0, 1, 16, 17])
        np.testing.assert_array_equal(m['weights'][0, 1, 1], [-128, -128, -128, 128])
        pred, margin = wm.predict_with_margin(m, x)
        np.testing.assert_array_equal(pred, y, strict=True)
        np.testing.assert_array_equal(wm.predict(m, x), y)
        self.assertEqual(margin.shape, (1, 4, 4, 256))
        self.assertTrue((margin == 256).all())
        # Degree one cannot recover XOR on the full grid. Zero votes keep state.
        linear = wm.fit(x, y, degree=1)
        pred, margin = wm.predict_with_margin(linear, x)
        np.testing.assert_array_equal(pred[:, 2], x[:, 2] & 15)
        self.assertFalse(margin[:, 2, 2].any())

    def test_direct_correlations_and_future_predictions(self):
        rng = np.random.default_rng(71001)
        x = rng.integers(256, size=(2, 4, 13), dtype=np.uint8)[:, :, ::-1]
        y = rng.integers(16, size=x.shape, dtype=np.uint8)
        query = rng.integers(256, size=(2, 4, 521))
        x[..., 1] = x[..., 0]
        for degree in (1, 2, 3, 8):
            with patch.object(wm, '_BATCH', 3):
                m = wm.fit(x, y, degree, 3)
                pred, margin = wm.predict_with_margin(m, query)
            for world, button, bit in np.ndindex(2, 4, 4):
                key = world, button
                idx = world, button, bit
                masks, weights = reference(x[key], y[key], degree, bit, 3)
                np.testing.assert_array_equal(m['masks'][idx], masks)
                np.testing.assert_array_equal(m['weights'][idx], weights)
                for t in (0, 255, 256, 520):
                    context = int(query[key][t])
                    vote = sum(w*(-1)**((mask & context).bit_count())
                               for mask, w in zip(masks, weights))
                    self.assertEqual(margin[idx][t], abs(vote))
                    self.assertEqual((pred[key][t] >> bit) & 1,
                                     ((context >> bit) & 1) ^ (vote > 0))

    def test_repeated_and_conflicting_samples_and_integer_extremes(self):
        x = np.zeros((1, 4, 256), np.uint8)
        y = np.full_like(x, 15)
        m = wm.fit(x, y, degree=1)
        np.testing.assert_array_equal(m['masks'][0, 0, 0], [0, 1, 2, 4])
        self.assertTrue((m['weights'] == 256).all())
        complete = wm.fit(x, y, 8, 256)
        pred, margin = wm.predict_with_margin(complete, x[:, :, :1])
        self.assertTrue((margin == 65536).all() and (pred == 15).all())
        y[:, :, ::2] = 0
        conflict = wm.fit(x, y)
        self.assertFalse(conflict['weights'].any())
        queries = np.full((1, 4, 2), 173)
        np.testing.assert_array_equal(wm.predict(conflict, queries), queries & 15)

    def test_serialization_and_standalone_inference(self):
        x, y = observations()
        model = wm.fit(x, y)
        text = wm.dumps(model)
        self.assertEqual(wm.dumps(wm.loads(text)), text)
        runs = Path(__file__).resolve().parents[1] / 'runs'
        runs.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=runs) as temp:
            path = Path(temp) / 'model.json'
            wm.save(model, path)
            restored = wm.load(path)
        np.testing.assert_array_equal(wm.predict(restored, x), y)
        self.assertEqual(wm.infer(restored, state=1, switches=1, button=1), 3)
        self.assertEqual(wm.infer(restored, state=1, switches=0, button=1), 1)
        data = json.loads(text)
        for change in (dict(format='wrong'), dict(masks=[]), dict(weights=[0]),
                       dict(samples=255), dict(degree=1), dict(extra=1)):
            with self.assertRaises(ValueError):
                wm.loads(json.dumps({**data, **change}))
        with self.assertRaises(ValueError):
            wm.dumps(wm.fit(np.repeat(x, 2, axis=0), np.repeat(y, 2, axis=0)))

    def test_two_step_plan_simulates_intermediate_state(self):
        model = wm.fit(*observations())
        menu = [dict(switches=1, button=1), dict(switches=1, button=0)]
        result = wm.plan(model, 0, 3, menu)
        self.assertEqual(result, dict(found=True, steps=[
            dict(state=0, switches=1, button=0, next_state=1),
            dict(state=1, switches=1, button=1, next_state=3)]))
        self.assertEqual(wm.plan(model, 0, 3, menu[:1]), dict(found=False, steps=[]))
        self.assertEqual(wm.plan(model, 4, 4, []), dict(found=True, steps=[]))
        self.assertEqual(len(wm.plan(model, 0, 1)['steps']), 1)
        self.assertFalse(wm.plan(model, 0, 8)['found'])

    def test_tools_and_numeric_adapter(self):
        model = wm.fit(*observations())
        self.assertEqual([d['name'] for d in json.loads(json.dumps(wm.TOOLS))], ['predict', 'plan'])
        args = dict(state=1, switches=1, button=1)
        answer = wm.tool(model, dict(name='predict', arguments=args))
        self.assertEqual(json.loads(json.dumps(answer)), dict(next_state=3, margins=[256]*4))
        plan = wm.tool(model, dict(name='plan', arguments=dict(state=0, goal=3)))
        self.assertEqual(plan['steps'][-1]['next_state'], 3)
        v = wm.vector(model, **args)
        np.testing.assert_array_equal(v, np.array([1, 1, 0, 0, -.25, .25, -.25, -.25], np.float32),
                                      strict=True)
        for req in (dict(name='fit', arguments={}), dict(name='predict', arguments={}),
                    dict(name='plan', arguments=dict(state=0, goal=16)),
                    dict(name='predict', arguments=dict(args, button=True)),
                    dict(name='plan', arguments=dict(state=0, goal=1, controls=[{}]))):
            with self.assertRaises(ValueError):
                wm.tool(model, req)

    def test_invalid_training_and_inference(self):
        x, y = observations()
        for a, b in ((x[0], y[0]), (x, y[:, :, :-1]), (x*2, y), (x, y+16),
                     (x.astype(float), y), (x[:, :, :0], y[:, :, :0]),
                     (np.tile(x, 2), np.tile(y, 2))):
            with self.assertRaises(ValueError):
                wm.fit(a, b)
        for degree, k in ((0, 1), (2, 0), (1, 10), (8, True)):
            with self.assertRaises(ValueError):
                wm.fit(x, y, degree, k)
        with self.assertRaises(ValueError):
            wm.predict(wm.fit(x, y), np.repeat(x, 2, axis=0))

    def test_cuda_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(71002)
        x = rng.integers(256, size=(2, 4, 256))
        y = rng.integers(16, size=x.shape)
        x[0] = 0
        y[0] = 15
        query = np.concatenate([x, x[:, :, :3]], axis=2)
        for degree, k in ((1, 4), (2, 4), (3, 4), (8, 4), (8, 256)):
            cpu = wm.fit(x, y, degree, k)
            gpu = wm.fit(x, y, degree, k, torch)
            for key in ('weights', 'masks'):
                np.testing.assert_array_equal(cpu[key], gpu[key], strict=True)
            expected = wm.predict_with_margin(cpu, query)
            for a, b in zip(expected, wm.predict_with_margin(gpu, query, torch)):
                np.testing.assert_array_equal(a, b, strict=True)
            np.testing.assert_array_equal(expected[0], wm.predict(gpu, query, torch), strict=True)


if __name__ == '__main__':
    unittest.main()
