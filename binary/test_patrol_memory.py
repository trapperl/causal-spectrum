"""Image inference, ambiguity, masking and persistence tests for patrol memory."""
import json
import unittest

import numpy as np

import glide_model as gm
import glide_scene as scene
import glide_vision as vision
from patrol_memory import Bank


def model(n=1, thrust=1.):
    w = np.zeros((n, 9, 2))
    w[:, 1:3] = .65*np.eye(2)
    w[:, 3:5] = thrust*np.eye(2)
    return w


def sample(w, length=4):
    n = len(w)
    x = np.zeros((n, 16, 9))
    x[:, :, 0] = x[:, :, 6] = x[:, :, 8] = 1.
    x[:, :, 3:5] = gm.BUTTONS[[1, 3, 2, 4]*4]
    y = (x @ w).clip(-6., 6.)
    valid = np.tile(np.arange(16) < length, (n, 1))
    return x, y, valid, np.full(n, .035)


class MemoryTests(unittest.TestCase):
    def test_recall_from_images(self):
        seed, n = 1597110, 2
        motion = scene.machines(seed, n)[0]
        bg = vision.scene(seed, n)
        commands = scene.stream(seed, 1).integers(5, size=(n, 192))
        path = scene.movie(motion, scene.start(seed, n, 2), commands)
        fit = gm.fit(vision.render(bg, path, scene.stream(seed, 3)), commands)
        actions = np.tile([0, 1, 3, 2, 4], (n, 1))
        path = scene.movie(motion, scene.start(seed, n, 4), actions)
        frames = vision.render(bg, path, scene.stream(seed, 5))
        xy, seen = vision.encode(fit['detector'], frames)
        velocities = gm.wrap(xy[:, 1:] - xy[:, :-1])
        x = gm._inputs(xy[:, 1:-1], velocities[:, :-1], actions[:, 1:])
        valid = seen[:, :-2] & seen[:, 1:-1] & seen[:, 2:]
        b = Bank(fit['weights'])
        current = fit['weights'].copy()
        current[:, 3] *= -1
        recall = b.match(current, x, velocities[:, 1:], valid, np.full(n, .035))
        np.testing.assert_array_equal(recall, [0, 0])

    def test_independent_worlds_and_live_competitor(self):
        old, revised = model(4), model(4, -1)
        b = Bank(old)
        np.testing.assert_array_equal(b.save(revised, np.array([1, 1, 0, 1], bool)), [1, 1, -1, 1])
        target = revised.copy()
        target[1] = old[1]
        current = model(4, .51)
        current[3] = target[3]
        x, y, valid, noise = sample(target, 3)
        x[:, 3:] = y[:, 3:] = np.nan
        # Data from exactly three observations, including a single push of B.
        np.testing.assert_array_equal(b.match(current, x, y, valid, noise), [1, 0, -1, -1])
        np.testing.assert_array_equal(b.weights[:, 0], old)
        np.testing.assert_array_equal(current[0], model(1, .51)[0])

    def test_coasts_and_one_motor_are_insufficient(self):
        old = model(4)
        x, y, valid, sigma = sample(old)
        valid[0, 2:] = False
        x[1, :, 4] = 0.
        x[2, :, 3:5] = 0.
        valid[3] = False
        y = x @ old
        b = Bank(old)
        # Even a perfect fit to one motor must not trigger a switch.
        np.testing.assert_array_equal(b.match(model(4, -1), x, y, valid, sigma), [-1]*4)

    def test_absolute_peak_and_noise_guards(self):
        old = model(4)
        b = Bank(old)
        x, y, valid, sigma = sample(old, 16)
        y[0, :, 0] += .11
        y[1, 2, 0] += .20
        y[2, :, 0] += .11
        sigma[2] = .08
        y[3, :, 1] -= .02
        np.testing.assert_array_equal(b.match(model(4, -1), x, y, valid, sigma), [-1, -1, 0, 0])

    def test_runner_up_and_unobserved_differences(self):
        old = model(3)
        b = Bank(old)
        revised = old.copy()
        revised[0, 5, 1] = .6  # sine term vanishes at the observed positions
        revised[1, 1, 0] = .5  # no velocity evidence for alternate inertia
        revised[2, 0, 0] = .04  # a small, ambiguous drift difference
        np.testing.assert_array_equal(b.save(revised, np.ones(3, bool)), [1]*3)
        x, y, valid, noise = sample(old)
        np.testing.assert_array_equal(b.match(model(3, -1), x, y, valid, noise), [-1]*3)
        x[0, :, 5:7] = (1., 0.)
        x[1, :, 1] = 1.
        valid[2] = True
        np.testing.assert_array_equal(b.match(model(3, -1), x, x @ old, valid, noise), [0]*3)

    def test_queue_round_trip_and_original_protection(self):
        old = model(2)
        b = Bank(old)
        old[:] = 0.
        select = np.ones(2, bool)
        np.testing.assert_array_equal(b.save(model(2, 1.01), select), [-1]*2)
        for slot, value in [(1, .5), (2, -.5), (3, -1.), (1, .25)]:
            revised = model(2, value)
            np.testing.assert_array_equal(b.save(revised, np.array([True, False])), [slot, -1])
            revised[:] = 0.
            np.testing.assert_array_equal(b.weights[0, slot], model(1, value)[0])
            self.assertEqual(b.export(1), Bank(model()).export())
            replica = Bank.load(json.loads(json.dumps(b.export(0), allow_nan=False)))
            np.testing.assert_array_equal(b.weights[:1], replica.weights)
            self.assertEqual(replica.export(), b.export())
        self.assertEqual(replica.save(model(1, -.25), select[:1]).tolist(), [2])
        np.testing.assert_array_equal(b.save(model(2, -.25), select), [2, 1])
        np.testing.assert_array_equal(b.weights[:1], replica.weights)
        np.testing.assert_array_equal(b.weights[:, 0], model(2))

    def test_invalid_memory_and_input(self):
        b = Bank(model())
        payload = b.export()
        for bad in (dict(payload, extra='unexpected'), dict(payload, next=2),
                    dict(payload, next=True), dict(payload, weights=[]),
                    dict(payload, weights=model(2).tolist(), next=2)):
            with self.assertRaises(ValueError):
                Bank.load(bad)
        with self.assertRaises(ValueError):
            b.save(model(), [1])
        x, y, valid, noise = sample(model())
        with self.assertRaises(ValueError):
            b.match(model(), x, y, valid, noise*0.)
        with self.assertRaises(ValueError):
            b.match(model(), x, y[:, :-1], valid, noise)
        y[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            b.match(model(), x, y, valid, noise)


if __name__ == '__main__':
    unittest.main()
