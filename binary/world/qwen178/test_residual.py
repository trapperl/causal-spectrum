"""Check job 177's residual quotient independently of its proposal quality."""

import unittest

import numpy as np

from binary.world.qwen177.engine import Model
from binary.world.qwen177.search import Ranking
from binary.world.qwen177.structure import DOWN, EMBED, FINAL, O, POST, PRE, READ, Edit, Plan
from binary.world.qwen177.test_engine import Tiny, small


def _impose(source, pairs):
    """At full width impose x_drop = x_keep at embedding and after each write.

    Identical updates preserve equality across each residual addition. Keep
    all read columns and RMS scales unchanged, with the original RMS width.
    """
    ref = Tiny(source.config, {name: w.copy() for name, w in source.w.items()})
    for drop, keep in pairs:
        ref.w[EMBED][:, drop] = ref.w[EMBED][:, keep]
        for i in range(source.config["num_hidden_layers"]):
            layer = ref.layer(i)
            for name in (O, DOWN):
                layer[name][drop] = layer[name][keep]
    return ref


class ResidualAudit(unittest.TestCase):
    def test_full_width_intervention(self):
        cfg = small()
        src = Tiny(cfg)
        src.w = {name: w.astype(np.float64) for name, w in src.w.items()}
        ids = np.random.default_rng(178).integers(cfg["vocab_size"], size=(4, 9))
        src.layer(0)[PRE][8] = 0
        src.layer(1)[POST][3] = -2
        src.w[FINAL][2] = -3
        full = Plan(cfg)
        original = Model(src, full, None).predict(ids, 0, 9)
        for pairs in ([(2, 8)], [(8, 2)], [(2, 8), (10, 3), (0, 11)]):
            with self.subTest(pairs=pairs):
                ref = _impose(src, pairs)
                target = Model(ref, full, None).predict(ids, 0, 9)
                self.assertGreater(np.max(abs(original - target)), 0.1)
                edits = [Edit("residual", drop=j, keep=k) for j, k in pairs]
                actual = Model(src, Plan(cfg, edits), None).predict(ids, 0, 9)
                np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12)

    def test_identical_signs_can_reverse_all_predictions(self):
        # A perfectly sign-matched pair with an activation ratio of 128.
        # The readout distinguishes their magnitudes at every prefix.
        cfg = small(h=4)
        src = Tiny(cfg)
        for i in range(cfg["num_hidden_layers"]):
            w = src.layer(i)
            w[O].fill(0)
            w[DOWN].fill(0)
        src.w[EMBED][:2] = [[1, 128, 0, 0], [-1, -128, 0, 0]]
        src.w[FINAL].fill(1)
        src.w[READ].fill(0)
        src.w[READ][:2] = [[-2, 1, 0, 0], [2, -1, 0, 0]]
        ids = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
        full = Plan(cfg)
        rank = Ranking(full, rows=len(ids))
        base, = Model(src, full, None).forecasts([ids], 0, 4, rank)
        count, proposals = rank.finish()
        self.assertEqual(count, 1)
        edit = next(e for e in proposals if e.kind == "residual")
        self.assertEqual(edit, Edit("residual", drop=0, keep=1))
        compact = Model(src, Plan(cfg, [edit]), None).predict(ids, 0, 4)
        reference = Model(_impose(src, [(0, 1)]), full, None).predict(ids, 0, 4)
        np.testing.assert_allclose(compact, reference, rtol=0, atol=1e-6)
        self.assertTrue((compact.argmax(1) != base.argmax(1)).all())
