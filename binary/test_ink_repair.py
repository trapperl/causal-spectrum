"""Contracts for the actual drawing learner, including its counterexamples."""
import ast
from pathlib import Path
import unittest

from binary.ink_repair import (_freeze, _permute, bits, columns, fit, predict,
                               separator, FULL)
from binary.ink_train import _read, beats


class RoleFixture:
    def role(self, piece, page):
        return page.bit_count() & 1


class DrawingRules(unittest.TestCase):
    def test_normalized_joint_rows_keep_evidence(self):
        # Two visible contexts have 2:1 and 4:2 of the same two spellings.
        r = _freeze(3, (4, None, None), {4: 504}, [3, 3, 0, 3, 3, 3, 3, 0, 0])
        self.assertEqual(r['tree'], [4, 0, 0])
        self.assertEqual(r['support'], [[0, 3], [0, 6]])
        self.assertEqual(predict(r, 4), (0, 0))
        self.assertEqual(predict(r, 0), (0, 0))

    def test_recurrence_and_direction(self):
        a, b = 15, 240
        # Reverse the relation in one cohort. One explicit contrast is insufficient.
        self.assertIsNone(separator(a, b, [(1, 0b11000011)], [(2, 0b00110011)]))
        result = separator(a, b, [(1, 0b00110011)], [(2, 0b00110011)])
        self.assertEqual(result[0], 2)
        self.assertEqual(result[2][:2], (1, 1))
        self.assertEqual(len(set(result[2][2:])), 4)

    def test_joint_question_breaks_parity_tie(self):
        # Parity of two visible marks has no marginal contrast in either fold.
        a, b = 15, 240
        y = 0b01100110
        questions = [(2, 0b10101010), (4, 0b11001100)]
        for question in questions:
            self.assertIsNone(separator(a, b, [(1, y)], [question]))
        q, c, _, _, _ = separator(a, b, [(1, y)], questions)
        self.assertEqual((q, c), (6, 0b10001000))

    def test_one_bad_example_reopens_but_does_not_invent(self):
        pages = [i << 10 for i in range(16)]
        pages[9] |= 3
        m, totals, traces, _ = fit(pages, [(0,), (1,)], RoleFixture())
        self.assertEqual(predict(traces[0]['before'], 0), (0, 1))
        self.assertEqual(predict(m['repaired'][0], 0), (0, 0))
        self.assertEqual(totals['repaired']['reopened_splits'], 0)

    def test_repeated_mistakes_revise_unanimous_rule(self):
        pages = [(i << 10) | (3 if i in (9, 11, 13, 15) else 0) for i in range(16)]
        m, stats, traces, _ = fit(pages, [(0,), (1,)], RoleFixture())
        self.assertEqual(traces[0]['commitments'], [[0, 0, 1]] * 8)
        self.assertEqual(predict(m['frozen'][0], 2), (0, 0))
        self.assertEqual(predict(m['repaired'][0], 2), (1, 1))
        self.assertEqual(predict(m['repaired'][0], 0), (0, 1))
        self.assertEqual(stats['repaired']['reopened_splits'], 2)
        self.assertEqual(len(traces[0]['reopened']), 1)

    def test_role_question_controls_prediction(self):
        # Each visible spelling 00 or 11 has role 0, and 01 or 10 has role 1.
        pieces = [(0,), (1, 2)]
        pages = [(i << 10) | ((i % 4) << 1) | ((i % 4).bit_count() & 1)
                 for i in range(32)]
        m, stats, _, signals = fit(pages, pieces, RoleFixture())
        self.assertGreater(m['repaired'][0]['tree'][0], FULL)
        self.assertGreater(stats['repaired']['role_questions'], 0)
        self.assertEqual(stats['no_roles']['role_questions'], 0)
        for page in pages:
            for j, record in enumerate(m['repaired']):
                x = predict(record, signals.encode(page))
                self.assertEqual(x, predict(record, signals.encode(page ^ record['mask'])))
                self.assertEqual(page & x[1], x[0])
                if not j:
                    self.assertEqual(x, (page & 1, 1))

    def test_later_reveals_cannot_change_initial_predictions(self):
        before = [(i << 13) | (i & 7) for i in range(16)]
        later = [(i << 13) | ((i & 3) << 1) for i in range(16, 32)]
        a = fit(before+later, [(0,), (1, 2)], RoleFixture())[2][0]
        b = fit(before+[p ^ 1 for p in later], [(0,), (1, 2)], RoleFixture())[2][0]
        self.assertEqual(a['before'], b['before'])
        self.assertEqual(a['commitments'], b['commitments'])

    def test_unknown_roles_do_not_pick_a_side(self):
        flag = 1 << 784
        rec = {'tree': [flag, 0, 1], 'common': [[0, 1], [1, 1]]}
        self.assertEqual(_read(rec, 0, flag), ((0, 0), 1, 1))
        self.assertEqual(_read(rec, flag, 0), ((1, 1), 1, 0))

    def test_shuffle_and_input_contracts(self):
        for n in range(2, 30):
            x = list(range(n))
            y = _permute(x, 153001)
            self.assertEqual(x, sorted(y))
            self.assertTrue(all(a != b for a, b in zip(x, y)))
        with self.assertRaises(ValueError):
            fit([0]*8, [(0,)], RoleFixture())
        with self.assertRaises(ValueError):
            columns([-1])
        self.assertEqual(list(bits(13)), [1, 4, 8])

    def test_f1_without_float_or_white_credit(self):
        blank = dict(tp=0, fp=0, fn=2, tn=9000)
        hit = dict(tp=1, fp=1, fn=1)
        self.assertTrue(beats(hit, blank))
        self.assertFalse(beats(hit, dict(tp=2, fp=2, fn=2)))

    def test_integer_surface(self):
        root = Path(__file__).parent
        for name in ('ink_bank', 'ink_roles', 'ink_repair', 'ink_metrics',
                     'ink_draft', 'ink_train', 'effect_rows'):
            code = ast.parse(root.joinpath(name+'.py').read_text(encoding='utf-8'))
            for node in ast.walk(code):
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, (float, complex), name)
                self.assertNotIsInstance(node, ast.Div, name)
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                    self.assertIsInstance(node.right, ast.Constant, name)
                    self.assertIs(type(node.right.value), int, name)
                    self.assertGreaterEqual(node.right.value, 0, name)
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, {'float', 'complex', 'torch', 'tensorflow',
                                                 'jax', 'grad', 'backward'}, name)


if __name__ == '__main__':
    unittest.main()
