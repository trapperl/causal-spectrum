"""Synthetic aggregate and decision checks. No 165 files are read."""

import copy
from fractions import Fraction
from itertools import product
import json
import random
import unittest

import metrics

M = metrics.M


def row(article, u, f, emit=1, blank=0, collision=0):
    em = int(f == M)
    blank = int(u or blank)
    return dict(article=article, u=u, emitted=emit, em=em, f=f, em0=blank, f0=blank * M,
                g=u * (M - f), h=(1 - u) * f, xloss=M * (1 - u) * em, collision=collision)


def example():
    # The same eight questions per article. A perfect veto, a no-op and unsafe arms.
    rows = []
    for i in range(20):
        title = "hidden_title_" + str(i)
        rows.extend((row(title, 1, 0), row(title, 1, M, emit=0),
                     row(title, 1, M, collision=1), row(title, 0, M),
                     row(title, 0, M // 2), row(title, 0, 0),
                     row(title, 0, 0, emit=0), row(title, 0, M, blank=1)))
    preds = {arm: [] for arm in (*metrics.ARMS, "constant")}
    for arm, records in preds.items():
        for i, r in enumerate(rows):
            if not r["emitted"]:
                records.append(None)
                continue
            j = i % 8
            if arm == "constant":
                records.append(dict(pu=M // 2, px=M // 2))
                continue
            score = int(j == 0)
            if arm == "single":
                score = int(j in (0, 4, 5, 7))
            if arm == "forest":
                score = 1
            status = "OK" if j != 2 or arm != "decision" else "NO_SUPPORT"
            p = dict(score=score, cell=str(j), status=status,
                     strict=False, budgeted=bool(score) and arm != "impurity")
            if arm != "cutoff":
                p.update(pu=M * r["u"], px=r["xloss"])
            records.append(p)
    return rows, preds


class TestBounds(unittest.TestCase):
    def test_all_policies(self):
        cells = [(M, 0, 0), (9 * M, M, M), (0, 2 * M, M),
                 (3 * M, M // 3, 0), (2 * M, 2 * M, 2 * M)]
        for na, k in ((49, 8), (101, 49), (107, 50), (199, 58), (400, 101)):
            report = metrics.bounds(cells, na, k, 200)
            upper = Fraction(*report["budgeted_upper"])
            strict, best = 0, 0
            for mask in product((0, 1), repeat=len(cells)):
                g, h, x = (sum(b * t for b, t in zip(mask, v)) for v in zip(*cells))
                if not h and not x:
                    strict = max(strict, g)
                if 100 * h <= M * na and 50 * x <= M * k:
                    best = max(best, g)
            self.assertEqual(report["strict_optimum"], strict)
            self.assertGreaterEqual(upper, best)
            self.assertEqual(report["budgeted_below_target"], upper < 10 * M)
            prices = (0, Fraction(1, 4), Fraction(1, 2), 1, 2, 4, 8, 16, 32, 64)
            oracle = min(a * Fraction(M * na, 100) + b * Fraction(M * k, 50)
                         + sum(max(0, g - a * h - b * x) for g, h, x in cells)
                         for a, b in product(prices, repeat=2))
            self.assertEqual(upper, oracle)

    def test_retention_boundaries(self):
        for exact, extra, safe in ((50, 0, True), (50, 1, False), (49, 0, False)):
            # One of 50 exact positives costs exactly 1% gross F1 and 2% exact.
            rows = ([row("one", 0, M)] * exact + [row("one", 0, extra)]
                    + [row("one", 0, 0)] * (99 - exact) + [row("one", 1, 0)] * 40)
            preds = [dict(status="OK", budgeted=i in (0, exact) or 100 <= i < 104)
                     for i in range(len(rows))]
            policy, _ = metrics._policy(rows, preds, "budgeted", metrics._Bootstrap(rows))
            self.assertEqual(policy["safe"], safe)


class TestTape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = metrics.evaluate(*example(), {})

    def test_transitions_and_denominators(self):
        r = self.report
        self.assertNotIn("hidden_title", json.dumps(r))
        self.assertLess(len(json.dumps(r)), 400000)
        self.assertEqual(r["support"]["K"], 40)
        self.assertEqual(r["support"]["sentinel_collisions"], 20)
        self.assertEqual(r["165"]["unsupported"]["refusals"], 20)
        self.assertEqual(r["165"]["unsupported"]["em_count"], 40)
        decision = r["arms"]["decision"]["budgeted"]
        self.assertEqual(decision["all"]["transitions"],
                         dict(refuse_refuse=40, refuse_emit=0, emit_refuse=20, emit_emit=100))
        self.assertEqual(decision["unsupported"]["no_support"], 20)
        self.assertEqual(decision["intervals"]["overall_f1"]["lo"], 125000)
        self.assertEqual(decision["intervals"]["retained_exact"]["point"], M)
        self.assertEqual(decision["all"]["precision"], M)
        self.assertIsNone(r["arms"]["impurity"]["budgeted"]["all"]["precision"])
        self.assertEqual(r["collisions"]["supported"]["strict_optimum"], 20 * M)
        # Gross loss includes a positive exact that normalizes to empty. Net loss does not.
        unsafe = r["arms"]["single"]["budgeted"]
        self.assertFalse(unsafe["safe"])
        self.assertEqual(unsafe["all"]["withheld"], dict(unsupported=20, exact=20, partial=20, zero=20))
        self.assertEqual(unsafe["all"]["partial_credit_lost"], 10 * M)
        self.assertEqual(unsafe["all"]["gross_credit_lost"], 30 * M)
        self.assertEqual(unsafe["intervals"]["answerable_f1"]["point"], -100000)
        self.assertEqual(unsafe["intervals"]["gross_loss"]["point"], 300000)
        # Two explicit refusals of unsupported cases per article, only one improves EM.
        forest = r["arms"]["forest"]["budgeted"]["intervals"]
        self.assertEqual(forest["unsupported_refusal"]["exact"]["point"], [2 * M, 3])
        self.assertEqual(forest["unsupported_em"]["exact"]["point"], [M, 3])

    def test_forecasts_and_verdicts(self):
        forecasts = self.report["forecasts"]
        self.assertEqual(forecasts["decision"]["n"], 120)
        self.assertEqual(forecasts["decision"]["brier"]["mean"], 0)
        self.assertEqual(forecasts["decision"]["states"]["both_low"], 40)
        self.assertEqual(forecasts["decision"]["tenths"]["pu"][-1]["observed"], M)
        self.assertEqual(forecasts["constant"]["brier"]["mean"], M // 4)
        self.assertEqual(forecasts["reduction_vs"]["constant"]["mean"]["lo"], M // 4)
        out = metrics.verdict(self.report, self.report)
        self.assertEqual(out["strict"], "no")
        self.assertEqual(out["budgeted"], "yes")
        self.assertEqual(out["advantage"], "yes")
        self.assertEqual(out["forecast"], "yes")
        self.assertIn("cutoff", out["safe_fresh_matches_or_better"])

    def test_no_rounded_decisions(self):
        r = copy.deepcopy(self.report)
        p = r["arms"]["decision"]["budgeted"]
        p["intervals"]["overall_f1"]["exact"]["lo"] = [0, 1]
        self.assertEqual(metrics.verdict(r, self.report)["budgeted"], "inconclusive")
        # Rounding this upper endpoint gives 50,000 but it is strictly smaller.
        p["intervals"]["unsupported_em"]["exact"]["hi"] = [499999, 10]
        self.assertEqual(metrics.verdict(r, self.report)["budgeted"], "no")
        p["safe"] = False
        self.assertEqual(metrics.verdict(self.report, r)["budgeted"], "no")
        r["decision_minus"]["budgeted"]["impurity"]["exact"]["hi"] = [49999, 10]
        self.assertEqual(metrics.verdict(r, self.report)["advantage"], "no")
        r["arms"]["impurity"]["budgeted"]["safe"] = False
        self.assertEqual(metrics.verdict(r, self.report)["advantage"], "inconclusive")
        r["forecasts"]["reduction_vs"]["constant"]["pu"]["exact"]["point"] = [-1, 100]
        self.assertNotEqual(metrics.verdict(r, self.report)["forecast"], "yes")

    def test_rejects_protocol_violations(self):
        for idx, value in ((0, None), (1, {}), (2, {"budgeted": True}),
                           (3, {"score": 1}), (3, {"score": 2})):
            rows, preds = example()
            if idx < 2:
                preds["decision"][idx] = value
            else:
                preds["decision"][idx].update(value)
            with self.assertRaises(ValueError):
                metrics.evaluate(rows, preds, {})

    def test_paired_denominators(self):
        rows = [row(str(i), 1, 0) for i in range(6) for _ in range(i)]
        rows.append(row("0", 0, M))
        boot = metrics._Bootstrap(rows)
        values = [0, 1, 2, 2, 2, 2]
        ci = boot.interval(values, "u")
        rng = random.Random(166)
        ratios = []
        for _ in range(2000):
            draw = [rng.randrange(6) for _ in range(6)]
            if sum(draw):
                ratios.append(Fraction(sum(values[i] for i in draw), sum(draw)))
        ratios.sort()
        margin = len(ratios) // 40
        self.assertEqual(ci["valid"], len(ratios))
        self.assertEqual(metrics._at(ci, "lo"), ratios[margin])
        self.assertEqual(metrics._at(ci, "hi"), ratios[-1 - margin])
        with self.assertRaises(ValueError):
            boot.interval(values, "k")


if __name__ == "__main__":
    unittest.main()
