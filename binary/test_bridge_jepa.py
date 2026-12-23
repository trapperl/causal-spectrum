"""CPU unit tests for the 011 pixel path, matched heads and local export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import bridge_jepa as bridge
from jepa import train, world
from jepa.evaluate import ridge
from jepa.model import DIM, JEPA


def example():
    rng = np.random.default_rng(11991)
    x = rng.integers(256, size=(3, 4, 12))
    labels = rng.integers(16, size=x.shape)
    query = rng.integers(256, size=(3, 4, 7))
    tables = rng.integers(16, size=(3, 4, 256))
    return x, labels, query, tables


class AttachmentTests(unittest.TestCase):
    def test_spectral_update_matches_repository_training(self):
        seed = 12731
        guard = Mock()
        actual = bridge._train(seed, 1, guard)
        guard.assert_called_once_with()
        model = JEPA(seed)
        frames, future = train.train_batch(np.random.default_rng(seed+10000),
                                           world.split_layouts()['train'], train.BATCH)
        kernel = train.response_kernel(train.observed_effects(frames, future), 'spectral')
        grad = model.loss_grad(frames, model.targets(future), kernel, train.STRENGTH)[2]
        model.update(grad, train.LR, train.EMA)
        self.assertEqual(actual.steps, 1)
        for group in ('params', 'teacher'):
            for name, expected in getattr(model, group).items():
                np.testing.assert_array_equal(getattr(actual, group)[name], expected)

    def test_renderer_respects_lamp_order_and_joint_layout_split(self):
        splits = world.split_layouts()
        self.assertFalse(set(map(tuple, splits['train'])) & set(map(tuple, splits['test'])))
        history, future = bridge._render(splits['train'][:2], bridge._rng(11991, 1))
        signs = world.observed_effects(history, future)
        expected = [[1 if i & (1 << b) else -1 for b in range(4)] for i in range(16)]
        np.testing.assert_array_equal(signs, expected*2)
        self.assertTrue((history[:16, -1] == history[0, -1]).all())

    def test_matched_and_wrong_tables_both_use_decoded_state(self):
        x, _, _, tables = example()
        z = np.zeros(x.shape+(DIM,), np.float32)
        decoder = (np.zeros((DIM, 4)), np.array([1., -1., 1., -1.]))
        # Work from world one to exercise both the block offset and wraparound.
        state, bare, views = bridge._batch(z[1:], x[1:] >> 4, decoder, tables, 1)
        self.assertTrue((state == 5).all())
        ids = (x[1:] & 240) + 5
        expected = np.take_along_axis(tables[1:], ids, axis=2)
        other = np.take_along_axis(tables[[2, 0]], ids, axis=2)
        np.testing.assert_array_equal(bare, expected)
        for name in ('attached', 'mismatched'):
            np.testing.assert_array_equal(views[name][..., :-4], views['host'])
        np.testing.assert_array_equal(bridge._pack(views['attached'][..., -4:]), expected)
        np.testing.assert_array_equal(bridge._pack(views['mismatched'][..., -4:]), other)
        np.testing.assert_array_equal(bridge._pack(views['decoded'][..., :4]), state)

    def test_batched_heads_match_independent_ridge(self):
        rng = np.random.default_rng(9683)
        x = rng.standard_normal((2, 4, 12, 9))
        x[..., 8] = x[..., 1]
        y = rng.standard_normal((2, 4, 12, 4))
        w, b = bridge._ridge(x, y)
        for i in np.ndindex(2, 4):
            expected_w, expected_b = ridge(x[i], y[i])
            np.testing.assert_allclose(w[i], expected_w, atol=1e-10)
            np.testing.assert_allclose(b[i][0], expected_b, atol=1e-10)

    def test_no_test_fitting_hidden_invariance_and_local_replay(self):
        base = 123456
        train_x, labels, query, tables = example()
        bridge.RUNS.mkdir(exist_ok=True)
        temp = self.enterContext(TemporaryDirectory(dir=bridge.RUNS))
        path = Path(temp) / 'attachment.npz'
        # Small disjoint layout panels keep this one-update integration test cheap.
        layouts = {k: v[:4] for k, v in world.split_layouts().items()}
        self.enterContext(patch.object(world, 'split_layouts', return_value=layouts))
        guard = Mock()
        out, info, times = bridge.run(base, train_x, labels, query, tables, 1, guard, export=path)
        self.assertEqual(info['steps'], 1)
        self.assertEqual(info['trainable'], 1009088)
        self.assertEqual(set(times), {'jepa', 'heads'})
        self.assertGreater(guard.call_count, 8)
        bundle = bridge.load(path)
        self.assertEqual(bundle['seed'], info['seed'])
        # Recreate the held-out pixel histories independently of the readouts.
        pixels, _ = bridge._render(layouts['test'], bridge._rng(base, 4))
        scene = bridge._rng(base, 5).integers(len(layouts['test']), size=query.shape)
        visible = pixels[16*scene[0].ravel() + (query[0].ravel() & 15)]
        buttons = np.repeat(np.arange(4), query.shape[-1])
        for condition, gain in dict(visible=1., dim=.25, hidden=0.).items():
            self.assertEqual(set(out[condition]), set(bridge.METHODS))
            self.assertEqual(info['decoder'][condition]['total'], query.size)
            neutral = visible[:, -1:]
            frames = neutral + gain*(visible-neutral)
            pred = bridge.predict(bundle, frames, query[0].ravel() >> 4, buttons)
            for name, values in out[condition].items():
                self.assertEqual(values.shape, query.shape)
                np.testing.assert_array_equal(pred[name], values[0].ravel())
            indexed = 16*(query[0].ravel() >> 4) + pred['state']
            np.testing.assert_array_equal(pred['bare'], tables[0, buttons, indexed])
        # Change only current test lamps. No trained parameter or hidden result
        # may change. Exercise atomic replacement of an uncommitted export.
        altered, _, _ = bridge.run(base, train_x, labels, query ^ 15, tables, 1, export=path)
        restored = bridge.load(path)
        for name in bridge.METHODS:
            np.testing.assert_array_equal(altered['hidden'][name], out['hidden'][name])
        for key in ('decoder', 'tables'):
            for a, b in zip(bundle[key], restored[key]):
                np.testing.assert_array_equal(a, b)
        for name in bridge.WIDTHS:
            for a, b in zip(bundle['heads'][name], restored['heads'][name]):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(list(Path(temp).iterdir()), [path])

    def test_guard_and_invalid_inputs(self):
        x, y, q, t = example()
        with self.assertRaises(TimeoutError):
            bridge.run(11, x, y, q, t, 1, Mock(side_effect=TimeoutError))
        with self.assertRaises(ValueError):
            bridge.run(11, x[:1], y[:1], q[:1], t[:1], 1)
        with self.assertRaises(ValueError):
            bridge.run(11, x, y, q, t[:, :, :-1], 1)
        with self.assertRaises(ValueError):
            bridge.load(bridge.RUNS/'..'/'elsewhere.npz')
        with self.assertRaises(ValueError):
            bridge.predict({}, np.empty((0, 4, 256)), 0, 0)


if __name__ == '__main__':
    unittest.main()
