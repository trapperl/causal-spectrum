"""CPU checks for 098, without opening the scored seed."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import reach_blind as study
import extend_inputs as jump
import lag_core
import lag_sand


class Blind(TestCase):
    def test_unknown_strides_and_disjoint_calibration(self):
        self.assertEqual(len(study.STRIDES), 21)
        self.assertFalse(set(jump.VECTORS) & set(study.STRIDES))
        for i in range(16):
            a, b, commands = study._world(17, i)
            self.assertNotEqual(a, b)
            self.assertNotEqual(a, tuple(-k for k in b))
            self.assertEqual(commands.shape, (32, 2))
            self.assertTrue(np.all(commands.sum(1) == 1))

    def test_compiled_rollout_matches_raw_votes(self):
        scenes = jump._scenes(41, 98002, 1)
        boards, cmd = jump._paired(scenes)
        x = jump._window(boards, cmd)
        y = jump._reference(boards, cmd, (2, -2)).ravel()
        rule, record = study.fit(x, y, 12)
        voter = lag_core.Experiment('cpu').fit('raw', x, y, lag_sand._groups(record['selected']), 3)
        board = jump._scenes(41, 98003, 1)[0]
        plans = np.array([[0, 1], [1, 1], [1, 0]], 'u1')
        with patch.object(jump, '_reference', side_effect=AssertionError):
            path = study.forecast(rule, board, plans)
        self.assertFalse(path.flags.writeable)
        self.assertFalse(rule[1].flags.writeable)
        frames = np.stack((board, board))
        for t, action in enumerate(plans):
            frames = voter.predict(jump._window(frames, action)).reshape(frames.shape)
            np.testing.assert_array_equal(path[t], frames)

    def test_all_plans_before_test_truth(self):
        events = []
        def predict(*args):
            events.append('predict')
            return np.zeros((32, 2, 64, 64), 'u1')
        def reveal(*args):
            events.append('reveal')
            return np.zeros((32, 2, 64, 64), 'u1')
        with patch.object(study, 'fit', side_effect=lambda *args: (None, {})), \
             patch.object(study, 'forecast', side_effect=predict), \
             patch.object(study, '_truth', side_effect=reveal):
            study._trial(10, 0)
        self.assertEqual(events, ['predict']*5 + ['reveal'])

    def test_transition_counts_penalize_incorrect_start(self):
        board = np.zeros((64, 64), 'u1')
        truth = np.zeros((32, 2, 64, 64), 'u1')
        truth[0, 1, 4, 4] = 1
        truth[-1, 1, 4, 4] = 1
        predicted = truth.copy()
        predicted[-2, 1, 4, 4] = 1
        d = study._counts(board, truth, predicted)
        self.assertEqual(d['motion'][-1], [1, 0, 1, 0])
        self.assertEqual(d['hits'], [1, 1, 1])
        self.assertEqual(d['exact_paths'], 1)
