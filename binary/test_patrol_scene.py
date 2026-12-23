"""Check 014–018 evaluator timelines independently of the controllers."""
import unittest

import numpy as np

import glide_scene as env
import glide_vision as vision
import patrol_scene as scene


BASE = 1597031
STUDIES = ('014', '015', '016', '017', '018')


class PatrolSceneTests(unittest.TestCase):
    def test_timing_and_returns(self):
        patterns = ('ABCA', 'ABCDEF', 'ABCBAB', 'ABCDEF', 'ABCBAB')
        for study, pattern in zip(STUDIES, patterns):
            for n in (4, 32):
                w = scene.world(study, BASE, n)
                self.assertEqual(w['stable'].sum(), n//4)
                self.assertEqual(w['regimes'].shape, (n, 128))
                change = np.diff(w['regimes'], axis=1, prepend=0) != 0
                np.testing.assert_array_equal(change, w['event'])
                self.assertFalse(change[:, ::32].any())
                for i, row in enumerate(change):
                    times = np.flatnonzero(row)
                    sequence = w['regimes'][i, np.r_[0, times]]
                    expected = 'A' if w['stable'][i] else pattern
                    self.assertEqual(''.join('ABCDEF'[j] for j in sequence), expected)
                    self.assertTrue(np.all(np.diff(times) >= 14))
                    self.assertFalse(row[-16:].any())
                    returns = np.zeros(128, bool)
                    for j, t in enumerate(times):
                        returns[t] = sequence[j+1] in sequence[:j+1]
                    np.testing.assert_array_equal(w['return_event'][i], returns)

    def test_blind_starts_and_jumping_reference_goals(self):
        n = 4
        w = scene.world('014', BASE, n)
        initial = env.start(BASE, n, 1003)
        pos, vel = env.step(w['old'], *initial, np.zeros(n, int))
        np.testing.assert_array_equal(w['start'][0], pos)
        np.testing.assert_array_equal(w['start'][1], vel)
        pictures = vision.render(w['bg'], np.stack((initial[0], pos), axis=1), env.stream(BASE, 1004))
        np.testing.assert_array_equal(w['warm'], pictures)
        self.assertEqual(w['goals'].shape, (n, 4, 2))
        jumps = np.diff(w['goals'], axis=1, prepend=pos[:, None])
        size = np.abs((jumps+16) % 32 - 16)
        self.assertTrue(((size >= 7) & (size <= 15)).all())
        expected = vision.render(w['bg'], w['goals'], env.stream(BASE, 1006))
        np.testing.assert_array_equal(w['goal_images'], expected)
        other = scene.world('018', BASE, n)
        for key in ('warm', 'goals', 'goal_images', 'stable'):
            np.testing.assert_array_equal(w[key], other[key])

    def test_motion_and_exact_recurrence(self):
        for study in STUDIES:
            w = scene.world(study, BASE, 4)
            active = np.flatnonzero(~w['stable'])
            switches = np.where(w['event'][active])[1].reshape(len(active), -1)
            moments = [scene.motion(w, 0)]
            for times in switches.T:
                moments.append({k: np.stack([scene.motion(w, t)[k][i]
                                             for i, t in zip(active, times)])
                                for k in w['old']})
            moments[0] = {k: v[active] for k, v in moments[0].items()}
            for state in moments:
                u, v = state['motor'].transpose(1, 0, 2)
                np.testing.assert_allclose((u*v).sum(1), 0., atol=1e-12)
                self.assertTrue((np.linalg.norm(u, axis=1) > .5).all())
                self.assertTrue((np.linalg.norm(v, axis=1) > .5).all())
            if study == '014':
                np.testing.assert_array_equal(moments[1]['motor'], moments[2]['motor'])
                self.assertFalse(np.array_equal(moments[1]['current'], moments[2]['current']))
                for k in w['old']:
                    np.testing.assert_array_equal(moments[3][k], moments[0][k])
            if study == '015':
                for j, state in enumerate(moments):
                    for prior in moments[:j]:
                        d = np.linalg.norm(state['motor'] - prior['motor'], axis=(1, 2))
                        self.assertTrue((d > .4).all())
            if study in ('016', '017', '018'):
                refs = (1, 0, 2) if study == '017' else (1, 0, 1)
                for actual, j in zip(moments[3:], refs):
                    for key in w['old']:
                        if study == '017' and key in ('current', 'inertia'):
                            self.assertTrue((actual[key] != moments[j][key]).any((1, 2)).all())
                        else:
                            np.testing.assert_array_equal(actual[key], moments[j][key])

    def test_dropout_and_paired_noise(self):
        w = scene.world('018', BASE, 4)
        clean = scene.world('016', BASE, 4)
        np.testing.assert_array_equal(w['regimes'], clean['regimes'])
        self.assertTrue(clean['visible'].all())
        self.assertTrue(w['visible'][w['stable']].all())
        self.assertTrue(((~w['visible'][~w['stable']]).reshape(-1, 16).sum(1) == 1).all())
        pos = w['start'][0]
        for t in range(128):
            frame = scene.render(w, t, pos)
            np.testing.assert_array_equal(scene.render(w, t, pos), frame)
            shifted = scene.render(w, t, (pos+8) % 32)
            different = (frame != shifted).any((1, 2, 3))
            np.testing.assert_array_equal(different, w['visible'][:, t])
            same = (frame == scene.render(clean, t, pos)).all((1, 2, 3))
            np.testing.assert_array_equal(same, (w['regimes'][:, t] == 0) & w['visible'][:, t])

    def test_invalid_arguments(self):
        for study, n in [('011', 4), ('014', 0), ('016', 2)]:
            with self.assertRaises(ValueError):
                scene.world(study, BASE, n)
        w = scene.world('017', BASE, 4)
        for t in (-1, 128):
            with self.assertRaises(ValueError):
                scene.motion(w, t)
        with self.assertRaises(ValueError):
            scene.render(w, 0, w['start'][0][:2])


if __name__ == '__main__':
    unittest.main()
