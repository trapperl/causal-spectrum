"""Full-size input contract tests for the frozen piece evaluator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .ink_roles import UNKNOWN, load_roles
else:
    from ink_roles import UNKNOWN, load_roles


def fixture():
    """Cover all 784 sites. 79 independent XOR trees."""
    pieces, roots, joins = [], [], []
    offset = 0
    for width in [2, 3, 3] + [10] * 75 + [26]:
        group = tuple(range(offset, offset + width))
        pieces.append(group)
        ref = -1 - offset
        for pixel in group[1:]:
            joins.append(dict(left=ref, right=-1-pixel, left_size=2, right_size=2,
                              roles=2, cls=[0, 1, 1, 0], count=[175000] * 4))
            ref = len(joins) - 1
        roots.append(ref)
        offset += width
    return pieces, dict(format='claude-roles-v1', note='test', roots=roots, joins=joins)


class FrozenRoles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).joinpath('roles.json')
        self.pieces, self.obj = fixture()

    def read(self):
        self.path.write_text(json.dumps(self.obj), encoding='utf-8')
        return load_roles(self.path, self.pieces)

    def test_exact_support_alignment(self):
        self.pieces[1] = self.pieces[1][::-1]
        roles = self.read()
        self.assertEqual(roles.metadata['roots'], 79)
        self.assertEqual(roles.metadata['joins'], 705)
        self.assertTrue(all(type(x) is int for x in roles.metadata.values()))
        for i, group in enumerate(self.pieces):
            mask = sum(1 << p for p in group)
            self.assertEqual(roles.role(i, 0), 0)
            self.assertEqual(roles.role(i, mask), len(group) % 2)
            self.assertEqual(roles.role(i, 1 << group[-1]), 1)
            self.assertEqual(roles.role(i, ((1 << 784) - 1) ^ mask), 0)

    def test_unequal_stride_and_unknown_propagation(self):
        first, second = self.obj['joins'][1:3]
        first.update(roles=3, cls=[2, 0, 1, 2], count=[350000, 175000, 175000, 0])
        second.update(left=-5, right=1, left_size=2, right_size=3,
                      cls=[0, 1, 1, 1, 0, 1], count=[87500, 87500, 175000] * 2)
        roles = self.read()
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    image = (a << 2) | (b << 3) | (c << 4)
                    label = UNKNOWN if a and b else first['cls'][2*a+b]
                    expected = UNKNOWN if label == UNKNOWN else second['cls'][3*c+label]
                    self.assertEqual(roles.role(1, image), expected)
        self.assertEqual(roles.metadata['unknown_cells'], 1)

    def test_single_role_join_and_metadata(self):
        self.obj['joins'][0].update(roles=1, cls=[0]*4)
        roles = self.read()
        self.assertEqual(roles.role(0, 1), 0)
        self.assertEqual(roles.metadata['single_role_joins'], 1)
        self.assertEqual(roles.metadata['sum_roles'], 1409)
        self.assertEqual(roles.metadata['cells'], 2820)

    def test_bad_bitmap_or_index(self):
        roles = self.read()
        for pair in [(True, 0), (-1, 0), (79, 0), (0, False), (0, -1), (0, 1 << 784)]:
            with self.assertRaises(ValueError):
                roles.role(*pair)

    def test_bad_roots_and_supports(self):
        for ref in [False, -785, 705, self.obj['roots'][1]]:
            self.obj['roots'][0] = ref
            with self.assertRaises(ValueError):
                self.read()
        for bad in [(), (1,), (0, 0), (True,), (784,)]:
            self.pieces, self.obj = fixture()
            self.pieces[0] = bad
            with self.assertRaises(ValueError):
                self.read()
        self.pieces, self.obj = fixture()
        self.pieces[:2] = [(0, 2), (1, 3, 4)]
        with self.assertRaisesRegex(ValueError, 'supports'):
            self.read()

    def test_disconnected_cycle_rejected_even_when_each_reference_unique(self):
        # Swap the root of a tree and one of its leaves. All references
        # remain unique, but the tree can no longer be reached.
        root, join = self.obj['roots'][1], self.obj['joins'][1]
        self.obj['roots'][1], join['left'] = join['left'], root
        with self.assertRaisesRegex(ValueError, 'forward'):
            self.read()

    def test_wrong_order_or_unsupported_role(self):
        self.obj['roots'].reverse()
        with self.assertRaisesRegex(ValueError, 'ordered'):
            self.read()
        self.obj['roots'].reverse()
        self.obj['joins'][0]['count'] = [350000, 0, 0, 350000]
        with self.assertRaisesRegex(ValueError, 'no observation'):
            self.read()

    def test_invalid_join_fields(self):
        for change in (dict(left=True), dict(right=705), dict(left_size=0),
                       dict(right_size=True), dict(roles=-1), dict(roles=3),
                       dict(cls=[0, 1]), dict(cls=[0, 1, 2, 0]), dict(count=[0]*4),
                       dict(count=[175000]*3+[174999]), dict(cls=[-1, 1, 1, 0]),
                       dict(cls=[0, 1, True, 0]), dict(count=[1, -1, 2, 2]),
                       dict(count=[1, True, 1, 1]), dict(right_size=3, count=[87500, 87500, 175000]*2,
                                                        cls=[0, 1, 1, 0, 1, 1])):
            with self.subTest(change=change):
                self.pieces, self.obj = fixture()
                self.obj['joins'][0].update(change)
                with self.assertRaises(ValueError):
                    self.read()

    def test_invalid_json(self):
        valid = json.dumps(self.obj)
        for replacement in ('0.0', '1e0', 'NaN', 'Infinity', '0,"left":-1'):
            self.path.write_text(valid.replace('"left": -1,', '"left": '+replacement+',', 1),
                                 encoding='utf-8')
            with self.assertRaises(ValueError):
                load_roles(self.path, self.pieces)
