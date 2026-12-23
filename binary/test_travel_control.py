"""065. Forecast boundary, controls, integer readings and score semantics."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import direct_control as previous
from study_review import peer_sample
from travel_audit import decode
import travel_control as ex
from travel_experiment import SUITE
from travel_memory import Memory


BASE = 15_113_101


class TravelControl(unittest.TestCase):
    def test_measurements_match_direction_task(self):
        x, state = ex.history(BASE, 32, 65001)
        last = x[:, -4:-2]
        actions = np.repeat(ex.ACTIONS, 16)
        delta = ex.displacements(BASE, state, last, actions, 65002)
        self.assertEqual(delta.dtype, np.int16)
        np.testing.assert_array_equal(delta > 0, previous.outcomes(BASE, state, last, actions, 65002))
        np.testing.assert_array_equal(ex.displacements(BASE, state, last+7, actions, 65002),
                                      delta-7)

    def test_forecasts_serialized_before_both_forks(self):
        original, forecast, encode = ex.displacements, ex.forecast, ex.encode
        calls, forks = [], []

        def measure(base, state, last, commands, part):
            calls.append(part)
            if part == 65005:
                forks.append((state[1].copy(), commands))
            return original(base, state, last, commands, part)

        def predict(x, y, query, permutations, rank):
            calls.append('forecast')
            with patch.object(ex.plant, 'step', side_effect=AssertionError('Accessed simulator')):
                return forecast(x, y, query, permutations, rank)

        def save(pred):
            calls.append('encode')
            return encode(pred)

        trace = {}
        with (patch.object(ex, 'displacements', side_effect=measure),
              patch.object(ex, 'forecast', side_effect=predict),
              patch.object(ex, 'encode', side_effect=save)):
            d = SUITE.block('065', BASE, 16, trace=trace)
        self.assertEqual(calls, [65002, 'forecast']+['encode']*9+[65005, 65005, 'encode'])
        np.testing.assert_array_equal(forks[0][0], forks[1][0])
        self.assertEqual(tuple(c[1] for c in forks), ex.ACTIONS)
        self.assertEqual(d['comparisons'], 141072)
        self.assertEqual(len(d['scores']), 45)
        bank = Memory.restore(d['model']['memory'])
        self.assertEqual(encode(bank.predict(trace['queries'])), trace['predictions']['packed'])

    def test_changing_test_futures_leaves_all_guesses_unchanged(self):
        original = ex.displacements

        def alter(base, state, last, commands, part):
            value = original(base, state, last, commands, part)
            return value+43 if part == 65005 else value

        a = SUITE.block('065', BASE+1, 16)['model']
        with patch.object(ex, 'displacements', side_effect=alter):
            b = SUITE.block('065', BASE+1, 16)['model']
        self.assertNotEqual(a['observed'], b['observed'])
        self.assertEqual(a['predictions'], b['predictions'])
        self.assertEqual(a['memory'], b['memory'])

    def test_control_values(self):
        y = np.broadcast_to(np.array([-6, 0, 5, 8, -4, -3, 1, 2])[:, None, None], (8, 2, 2))
        signs = np.zeros((2, 2, 2, 2), bool)
        signs[1] = True
        typical = ex.typical(y, signs)
        np.testing.assert_array_equal(typical[:, 0, :, 0], [[-6, -4], [5, 1]])
        query = np.zeros((1, 16), dtype=np.int32)
        query[0, -2:] = [-7, 13]
        np.testing.assert_array_equal(ex.inertia(query)[0, :, 1], [[-1, 3], [-4, 7]])
        pred = np.broadcast_to(np.array([[-30, -31], [12, 4]]), (1, 2, 2, 2))
        prior = np.broadcast_to(np.array([[-1, 6], [4, 2]]), (2, 2, 2))
        np.testing.assert_array_equal(ex.fixed_gap(pred, prior)[0, 0], [[-12, -12], [-7, -16]])

    def test_thresholds_gap_direction_and_overflow(self):
        truth = np.zeros((4, 2, 2, 2), np.int16)
        guess = truth.copy()
        guess[0, 0, 1] = [100, -100]
        guess[0, 1, 1] = [200, -200]
        guess[1, 0, :, 0] = [101, 101]
        guess[2, 0, :, 1] = [-51, 50]
        guess[2, 1, 0, 0] = -201
        truth[3, 0, 0, 0], guess[3, 0, 0, 0] = -32768, 32767
        tests = ex.score(guess, truth)
        for key, expected in dict(joint=[1,0,1,0], later=[1,1,0,1], trajectory=[1,0,0,0],
                                  response=[1,1,0,0], direction=[0,0,0,0]).items():
            np.testing.assert_array_equal(tests[key], expected)
        np.testing.assert_array_equal(decode(ex.encode(guess), 4), guess)
        with self.assertRaises(ValueError):
            ex.encode(guess.astype(np.int64)+1)

    def test_fixture_and_seed_profiles(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), {'065': SUITE.truth('065')})
        cfg = SUITE.settings('065', 'overnight')
        self.assertEqual((cfg['base'], cfg['blocks'], cfg['machines']), (16400000, 16, 128))
        self.assertEqual(peer_sample('065'), 6)
        self.assertEqual(SUITE.costs('065')*128, 1128576)


if __name__ == '__main__':
    unittest.main()
