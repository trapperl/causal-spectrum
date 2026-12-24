"""Held-out goals, search isolation and complete command tables for 118."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import pair_challenge as task


class Planning(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = task.design.frozen()
        cls.field = task.patches._field(3721)
        cls.truth = task.world.draw(3721)
        cls.routes = np.stack([task.design.indices(t, cls.field) for t in cls.truth])

    def test_batch_matches_sequential_commands(self):
        start = task.patches._scenes(2765, 118101, 1)[0]
        with patch.object(task.world, 'step', side_effect=AssertionError):
            table = task.predict(self.graph, self.routes, start)
        self.assertFalse(table.flags.writeable)
        self.assertEqual(table.shape, (256, 48, 48))
        for word in (0, 1, 13, 128, 151, 255):
            state = start
            for digit in format(word, '08b'):
                state = task.world.step(state, self.field, self.truth[int(digit)])
            np.testing.assert_array_equal(table[word], state)

    def test_tables_locked_before_scoring_and_goals_hidden(self):
        marks = []
        predict, generate = task.predict, task.world.step
        def lock(*args):
            value = predict(*args)
            self.assertFalse(value.flags.writeable)
            marks.append('locked')
            return value
        def realize(*args):
            self.assertEqual(marks, ['locked', 'locked'])
            return generate(*args)
        routes = dict(joint=self.routes, prior=self.routes[::-1])
        with patch.object(task, 'predict', side_effect=lock), \
                patch.object(task.world, 'step', side_effect=realize):
            result = task.run(4401, self.graph, routes, self.field, self.truth)
        score = task.summarize([result])
        self.assertEqual(score['scores']['joint']['exact_goals'], 4)
        self.assertEqual(score['scores']['joint']['exact_endpoints'], 256)
        self.assertEqual(score['scores']['joint']['worst_error'], 0)
        self.assertEqual(result['scores']['joint']['prediction'], result['truth'])
        self.assertGreater(score['scores']['prior']['worst_error'], 0)
        self.assertEqual(score['random_rate'], 1/256)

    def test_nearest_and_tied_goals(self):
        small = np.array([[[1, 0, 0]], [[1, 1, 1]], [[1, 1, 1]]])
        goals = np.array([[[1, 1, 1]], [[0, 0, 0]], [[1, 0, 1]]])
        np.testing.assert_array_equal(task.choose(small, goals), [1, 0, 0])
        routes = dict.fromkeys(task.METHODS, self.routes)
        blank = np.zeros((1, 48, 48), dtype='u1')
        with patch.object(task.patches, '_scenes', return_value=blank):
            result = task.run(110, self.graph, routes, self.field, self.truth)
        self.assertEqual(result['scores']['joint']['chosen'], [0]*4)
        self.assertEqual(result['scores']['joint'], result['scores']['prior'])
        self.assertEqual(result['scores']['joint']['exact_goals'], 4)
        self.assertLess(result['scores']['joint']['exact_programs'], 4)
        self.assertEqual(task.summarize([result])['random_rate'], 1)
