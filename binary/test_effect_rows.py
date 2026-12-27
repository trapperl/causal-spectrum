import ast
import inspect
import unittest

import effect_rows
from effect_rows import EffectTable, contrast


class Effects(unittest.TestCase):
    def test_equal_rates_unknown_and_probe(self):
        book = EffectTable(['left','right'])
        for h, scale in enumerate([1, 2, 1, 1]):
            book.add(h, 'left', (1, 0), scale)
            book.add(h, 'left', (0, 1), scale*2)
            if h != 3:
                book.add(h, 'right', 0, scale)
                book.add(h, 'right', 1, scale*(3 if h == 2 else 2))
        book.freeze()
        self.assertEqual(book.label(0), book.label(1))
        self.assertNotEqual(book.label(0), book.label(2))
        self.assertEqual(book.probe(0, 2), 'right')
        self.assertEqual(book.distinguish([0,1,2]), ('right',4))
        self.assertEqual(book.support(1, 'left'), 6)
        self.assertIsNone(book.label(3))
        self.assertIsNone(book.probe(0, 3))
        self.assertIsNone(book.row(3, 'right'))
        self.assertEqual(contrast(book.row(0,'right'), book.row(2,'right')), (1,12))
        self.assertRaises(RuntimeError, book.add, 0, 'left', 1)

    def test_intervention_held_back(self):
        import body_spectrum_run
        import body_spectrum
        import numpy as np
        ids = np.arange(body_spectrum.STATES)
        source = ids[(ids//body_spectrum.M)%2 == 0]
        target = ids[(ids//body_spectrum.M)%2 == 1]
        labels = body_spectrum_run.measurements(ids, body_spectrum.ACTIONS)
        queries = set()
        def request(selected):
            self.assertTrue(set(selected).issubset(target))
            queries.update(selected)
            return labels[list(selected), 2]
        values, inferred, stats = body_spectrum.train(labels[source], labels[target,:2], request)
        self.assertTrue(queries.isdisjoint(inferred))
        self.assertEqual(len(inferred)+len(queries), len(target))
        self.assertGreater(len(inferred), 0)
        self.assertTrue(np.array_equal(values, labels))
        self.assertGreater(stats['reference']['merged'], 0)
        dynamics = body_spectrum.Dynamics(values)
        self.assertTrue(np.array_equal(values, dynamics.classes[dynamics.ids]))

    def test_integer_sources(self):
        import body_spectrum, body_spectrum_eye, body_spectrum_ear
        for module in (effect_rows, body_spectrum, body_spectrum_eye, body_spectrum_ear):
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                self.assertNotIsInstance(node, ast.Div)
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, float)


if __name__ == '__main__':
    unittest.main()
