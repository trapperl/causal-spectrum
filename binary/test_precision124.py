import json
from unittest import TestCase

import precision124 as check


class Precision(TestCase):
    def test_independent_model_and_pilot_choices(self):
        def read(name):
            return json.loads((check.fit.FOLDER/(name+'.json')).read_bytes())
        data, model, pilot = read('training'), read('model'), read('pilot')
        actual = check.audit(data, model, pilot)
        self.assertEqual(actual['samples'], 12*(7+15+23+31))
        for k in ('one', 'two'):
            a = actual['arms'][k]
            self.assertEqual((a['training']['cases'], a['paid']['cases']), (84, 12))
            self.assertLess(a['worst_score'], 2**31)
        model['weights']['one'][0] += 1
        with self.assertRaises(ValueError):
            check.audit(data, model, pilot)

    def test_rounding_can_break_a_close_decision(self):
        from fractions import Fraction

        beta = [Fraction(1, 1024)]+[0]*15
        row = (2, 8, 5, [[3, 4]]*7, None)
        result = check._check('two', [row], beta, [0]*16)
        self.assertEqual(result['changes'], [[2, 8, 6, 4]])
        self.assertEqual(result['certified'], 0)
