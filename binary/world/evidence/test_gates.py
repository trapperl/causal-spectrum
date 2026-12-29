"""Small synthetic checks for the 166 rankings and vetoes."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import gates
from gates import M


FOREST = Path(os.environ.get("FOREST_EXE", Path(__file__).resolve().parents[3] / "runs/bin/forest"))


def row(features=(), label=0, article="synthetic", partial=M // 2):
    return dict(x=bytes(features) + bytes(40 - len(features)), support=41001,
                article=article, g=M if label == 0 else 0, u=int(label < 2),
                h=M if label == 2 else partial if label == 3 else 0,
                xloss=M if label == 2 else 0)


def square(prefix, n=32):
    return [row([a, b], 0 if a == b else 2, prefix + str(i % 4))
            for a, b in product((0, 1), repeat=2) for i in range(n)]


def reference_best(rows, impurity):
    """Independent row-by-row oracle for small, four-feature fixtures."""
    def value(group):
        g, h, x = (sum(r[k] for r in group) for k in ("g", "h", "xloss"))
        if impurity:
            return (g ** 2 + h ** 2 + x ** 2) // len(group)
        return sum(16 // p * abs(2 * g - p * (h + x)) for p in (1, 2, 4, 8, 16))

    cuts = []
    for j in range(4):
        values = sorted(r["x"][j] for r in rows)
        cuts += [[j, v] for v in sorted({values[(q * len(rows) - 1) // 4] for q in (1, 2, 3)})
                 if v < values[-1]]
    baseline = value(rows)
    best, highest = [], 0
    for k in (1, 2):
        for tests in combinations(cuts, k):
            if len({j for j, v in tests}) != k:
                continue
            children = defaultdict(list)
            for r in rows:
                children[tuple(r["x"][j] <= v for j, v in tests)].append(r)
            if any(len(g) < 24 or len({r["article"] for r in g}) < 3 for g in children.values()):
                continue
            gain = Fraction(sum(map(value, children.values())) - baseline, k)
            if gain > highest:
                best, highest = list(tests), gain
    return best


class Discovery(unittest.TestCase):
    def test_joint_only(self):
        rows = square("D")
        totals = gates._histogram(rows)
        cells = [totals(((1 << 32) - 1) << shift) for shift in range(0, 128, 32)]
        signed = [2 * g - h - x for _, g, h, x in cells]
        self.assertEqual(signed, [64*M, -64*M, -64*M, 64*M])
        self.assertEqual(sum(max(0, d) for d in signed) - max(0, sum(signed)), 128*M)
        self.assertEqual(gates._best(rows, "single"), [])
        self.assertEqual(gates._best(rows, "decision"), [[0, 0], [1, 0]])
        self.assertEqual(gates._best(rows, "impurity"), [[0, 0], [1, 0]])
        self.assertEqual(gates._best([dict(r, g=0, h=0, xloss=0) for r in rows], "decision"), [])
        edited = [dict(r, x=bytes(24) + r["x"][:16]) for r in rows]
        self.assertEqual(gates._best(edited, "no_views"), [])
        self.assertEqual(gates._best(edited, "decision"), [[24, 0], [25, 0]])

    def test_support_and_ties(self):
        # Columns 0 and 1 induce identical partitions. The first must win.
        rows = [row([b, 1 - b], 2 * b, str(i % 3)) for b in range(2) for i in range(24)]
        self.assertEqual(gates._best(rows, "decision"), [[0, 0]])
        self.assertEqual(gates._best(rows[:-1], "decision"), [])
        few = [dict(r, article="0") if i < 24 and r["article"] == "2" else r
               for i, r in enumerate(rows)]
        self.assertEqual(gates._best(few, "decision"), [])

    def test_histograms_match_direct_enumeration(self):
        rng = random.Random(166)
        rows = [row([rng.randrange(9) for _ in range(4)],
                    rng.randrange(5), str(i % 7), rng.randrange(M)) for i in range(417)]
        for arm in ("decision", "impurity"):
            self.assertEqual(gates._best(rows, arm), reference_best(rows, arm == "impurity"))
        full = 1 << len(rows)
        hist = gates._histogram(rows)
        for _ in range(8):
            mask = rng.randrange(full)
            selected = [r for i, r in enumerate(rows) if mask >> i & 1]
            self.assertEqual(hist(mask), (len(selected), *(sum(r[k] for r in selected)
                                                            for k in ("g", "h", "xloss"))))

    def test_unobserved_branch(self):
        discover = [r for r in square("D") if r["x"][:2] != bytes([1, 0])]
        count = square("C", 16)
        tree = gates._tree(discover, count, "decision", gates._counts(count))
        self.assertEqual(gates._route(tree["shape"], bytes([1, 0])), "unresolved")
        cell = tree["leaves"]["unresolved"]
        self.assertEqual(cell["counts"]["n"], 16)
        self.assertEqual(cell["pred"]["status"], "UNRESOLVED")
        self.assertEqual((cell["pred"]["score"], cell["pred"]["px"]), (0, M // 2))
        self.assertEqual(tree["variance"]["u"], dict(n=64, nonempty=4, total=M // 4,
                                                    between=M // 4, within=0))


class Counting(unittest.TestCase):
    def test_article_deletion(self):
        rows = [row([], 0 if i % 4 == 0 else 2, str(i % 4)) for i in range(16)]
        leaf = gates._leaf("c", rows, gates._counts(rows))
        self.assertEqual(leaf["pred"]["status"], "OK")
        self.assertEqual(leaf["pred"]["score"], 0)
        self.assertEqual((leaf["limiting"]["n"], leaf["limiting"]["g"]), (12, 0))
        good = [row([], 0, str(i % 4)) for i in range(16)]
        self.assertEqual(gates._leaf("c", good, gates._counts(good))["pred"]["score"], 12*M)

    def test_forecasts_and_fallback(self):
        rows = [row([], 0 if i < 13 else 2, str(i % 4)) for i in range(16)]
        total = gates._counts(rows + [row([], 2)] * 5)
        pred = gates._leaf("c", rows, total)["pred"]
        self.assertEqual(pred["pu"], M * (8*13*16 + 15*13*21) // (23*21*16))
        self.assertEqual(pred["px"], M * (8*8*16 + 15*3*21) // (23*21*16))
        for few in (rows[:15], [dict(r, article=str(i % 3)) for i, r in enumerate(rows)], []):
            p = gates._leaf("c", few, total)["pred"]
            self.assertEqual((p["score"], p["status"], p["pu"]), (0, "NO_SUPPORT", 13*M // 21))
            self.assertFalse(gates.veto({"budgeted": 0}, p, "budgeted"))

    def test_variance_with_mixed_cells(self):
        rows = [row([], i) for i in range(5)]
        totals = gates._counts(rows)
        cells = [gates._counts(rows[:3]), gates._counts(rows[3:])]
        self.assertEqual(gates._variance(cells, totals, "u"),
                         dict(n=5, nonempty=2, total=240000, within=133333, between=106666))
        self.assertEqual(gates._variance(cells, totals, "xloss")["total"], 160000)


class Calibration(unittest.TestCase):
    def test_whole_ties_and_budgets(self):
        rows = [row([], 2)] * 100 + [row([], 0)] * 3 + [row([], 4)]
        scores = [0] * 98 + [8, 7, 9, 8, 7, 6]
        preds = [dict(status="OK", score=s) for s in scores]
        cal = gates.calibrate(rows, preds, 300)
        self.assertEqual(cal, {"strict": 8, "budgeted": 8})
        self.assertEqual([gates.veto(cal, p, "strict") for p in preds[-6:]],
                         [False, False, True, False, False, False])
        self.assertEqual([gates.veto(cal, p, "budgeted") for p in preds[-6:]],
                         [True, False, True, True, False, False])
        self.assertEqual(gates.calibrate(rows, preds, 132)["budgeted"], 9)
        self.assertEqual(gates.calibrate(rows[1:], preds[1:], 300)["budgeted"], 9)
        self.assertEqual(gates.calibrate(rows[::-1], preds[::-1], 300), cal)

    def test_disabled_and_smaller_prefix(self):
        rows = [row([], 0), row([], 3)]
        p = dict(status="OK", score=7)
        cal = gates.calibrate(rows, [p, p], 1)
        self.assertEqual(cal, {"strict": 7, "budgeted": None})
        self.assertFalse(gates.veto(cal, p, "budgeted"))
        self.assertFalse(gates.veto(cal, p, "strict"))
        # Exactly 0.75 F1 points, and one millionth above.
        for h, expected in ((750000, 7), (750001, None)):
            rows[-1]["h"] = h
            self.assertEqual(gates.calibrate(rows, [p, p], 100)["budgeted"], expected)
        self.assertEqual(gates.calibrate([rows[0], row([], 4)], [p, dict(p, score=6)], 1),
                         {"strict": 0, "budgeted": 7})


class FrozenRankings(unittest.TestCase):
    def test_forest_formula(self):
        self.assertEqual([gates._label(row([], y)) for y in range(5)], list(range(5)))
        pred = gates._forest_pred([9001, 2005, 8022, 4301, 9], 499999)
        self.assertEqual(pred["score"], int(2*M*9001 / Fraction(16045*M + 499999*4301, M)))
        self.assertEqual(pred["pu"], 11006*M // 65536)
        self.assertEqual(pred["px"], 8022*M // 65536)

    def test_roundtrip_and_blind_inference(self):
        discover, count = square("private-discover"), square("private-count", 16)
        with TemporaryDirectory(dir=FOREST.parent) as tmp:
            path = Path(tmp) / "model"
            rankings = gates.fit(discover, count, FOREST, path)
            stored = json.dumps(rankings, sort_keys=True)
            self.assertNotIn("private-", stored)
            blind = [dict(x=r["x"], support=r["support"]) for r in count]
            expected = gates.predict(rankings, count, FOREST, path)
            actual = gates.predict(json.loads(stored), blind, FOREST, path)
            self.assertEqual(actual, expected)
            self.assertEqual(set(actual), set(gates.ARMS))
            self.assertEqual(actual["decision"][0]["score"], 12*M)
            self.assertEqual(actual["cutoff"][0]["score"], 65536 - 41001)
            self.assertEqual(actual["constant"][0]["pu"], M // 2)
            self.assertEqual(gates.paths(rankings)["c10"], ["x[0]>0 & x[1]<=0"])
            report = gates.summary(rankings)
            self.assertNotIn("by_source", json.dumps(report))
            self.assertEqual(report["trees"]["decision"]["supported_cells"], 4)
            with self.assertRaises(ValueError):
                gates.fit(count, count, FOREST, path)

    def test_all_forest_labels(self):
        with TemporaryDirectory(dir=FOREST.parent) as tmp:
            for i in range(5):
                rows = [row([1], i)] * 24
                path = Path(tmp) / str(i)
                fit = gates._fit_forest(rows, FOREST, path)
                self.assertEqual(fit["mean_partial"], M // 2 if i == 3 else 0)
                pred = gates._predict_forest(rows[:1], FOREST, path, fit["mean_partial"])[0]
                self.assertEqual(pred["pu"], M * (i < 2))
                self.assertEqual(pred["px"], M * (i == 2))
                self.assertEqual(pred["score"], 2 * M * 65536 if i == 0 else 0)


if __name__ == "__main__":
    unittest.main()
