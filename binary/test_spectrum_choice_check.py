"""Small deterministic evaluation checks that use no new challenge seeds."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum_choice_check as check
import spectrum_guided as guide


class TestChoiceCheck(TestCase):
    def test_real_replies_and_locked_controls(self):
        with patch.object(check.demo, '_challenge',
                          return_value=(np.zeros((24, 24), bool), (0,)*32)):
            row, _, _ = check.trial(32640100, 'missing')
        plans = row['plans']
        self.assertEqual(plans['adaptive']['boards'], 8)
        self.assertTrue(plans['adaptive']['certified'])
        self.assertEqual(plans['adaptive']['action'], 'ask')
        self.assertIsNone(plans['think']['commands'])
        self.assertFalse(plans['think']['exact'])
        self.assertEqual(plans['measured']['observed'], 0)
        saved = deepcopy(row)
        self.assertEqual(check.summarize([row])['paired']['think']['adaptive_only'], 1)
        self.assertEqual(row, saved)

    def test_record_and_replay(self):
        with TemporaryDirectory() as name:
            path = Path(name)
            data = {'summary': {'n': 5}}
            check.record(path, data, False)
            check.record(path, data, True)
            with self.assertRaises(FileExistsError):
                check.record(path, data, False)
            with self.assertRaises(ValueError):
                check.record(path, {'summary': {}}, True)

    def test_width_contract_and_bound(self):
        # Up to 32 candidates with 27 moves left, then 48 down to six.
        self.assertLessEqual(32*27+48*sum(range(6, 27))+26+6*64, 17920)
        for invalid in [0, 12, 24.0, 49, True]:
            with self.assertRaises(ValueError):
                guide.retry(None, None, None, None, width=invalid)
