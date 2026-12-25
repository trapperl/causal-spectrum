"""The speed of a replay must never change the stored plans."""
from unittest import TestCase
from unittest.mock import patch

import spectrum_check as check


class Decisions(TestCase):
    def test_retry_allowance_and_late_first_answer(self):
        def row(errors):
            return dict(plans={key: dict(distance=e, graph_steps=i+1)
                               for i, (key, e) in enumerate(zip(check.ARMS, errors, strict=True))})

        limit = check.LIMIT_NS
        times = [dict(original=1, wider=limit+1, connect=limit),
                 dict.fromkeys(check.ARMS, limit+1)]
        rows = [row([12, 0, 0]), row([20, 0, 0])]
        results = check.summarize(rows, times)
        self.assertEqual(results['wider']['exact'], 0)
        self.assertEqual(results['wider']['late'], 2)
        self.assertEqual(results['wider']['missing'], 1)
        self.assertEqual(results['wider']['endpoint_errors'], 12)
        self.assertEqual(results['connect']['late'], 1)
        self.assertEqual(results['connect']['exact'], 1)
        self.assertEqual(results['connect']['graph_steps'], 6)

    def test_first_exact_skips_both_retries(self):
        start, _ = check.demo._challenge(check.demo.SEED, 20)
        with patch.object(check.demo, '_challenge', return_value=(start & False, (0,)*32)):
            row, timing = check.trial(check.demo.SEED)
        self.assertEqual(row['boards'], 8)
        self.assertFalse(row['shared'])
        self.assertEqual(len(set(timing.values())), 1)
        for plan in row['plans'].values():
            self.assertEqual(plan, row['plans']['original'])
            self.assertEqual(plan['distance'], 0)
            self.assertEqual(plan['wrong_forecast_cells'], 0)
