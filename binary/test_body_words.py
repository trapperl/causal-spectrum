"""Check that the saved byte model alone drives the captions, including in JS."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

import body_words as words


class CaptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        phase, speed = np.meshgrid([0, 1024, 2048, 3072], [-12, 0, 12])
        model = words.fit(np.tile(phase, 40), np.tile(speed, 40))
        cls.model = json.loads(json.dumps(model))

    def test_every_caption_at_bin_edges(self):
        self.assertEqual(self.model['samples'], [32] * 12)
        for p in [-129, -128, 127, 128, 1919, 1920, 2175, 2176, 3967, 3968]:
            for v in [-5, -4, 4, 5]:
                self.assertEqual(words.caption(self.model, p, v), words.describe(p, v))

    def test_prefix_changes_the_next_byte(self):
        def best(p, v, prefix):
            row = words.scores(self.model, p, v, prefix)
            return max(row, key=row.get)
        self.assertEqual(best(550, -11, 'The bob is '), 'r')
        self.assertEqual(best(550, 11, 'The bob is '), 'f')
        self.assertEqual(best(550, 11, 'The bob is f'), 'a')
        self.assertEqual(best(2048, 0, 'The bo'), 'b')
        self.assertEqual(best(2048, 0, 'The bob is still near the bo'), 't')

    def test_decoder_has_no_access_to_reference(self):
        # If all examples show just one scene it cannot magically name another.
        limited = words.fit([0] * 32, [0] * 32)
        self.assertEqual(sum(limited['samples']), 32)
        with patch.object(words, '_label', side_effect=AssertionError):
            self.assertEqual(words.caption(self.model, 3000, 55),
                             'The bob is rising on the left.')
            self.assertEqual(words.caption(limited, 3000, 55),
                             'The bob is still near the top.')

    def test_reject_bad_training_input(self):
        for a, b in [([], []), ([0], [1, 2]), ([0.5], [1])]:
            with self.assertRaises(ValueError):
                words.fit(a, b)

    @unittest.skipUnless(shutil.which('node'), 'JS parity requires Node')
    def test_javascript_replays_integer_votes(self):
        js = Path(__file__).with_name('body_words.js').read_text(encoding='utf-8')
        cases = [(p, v, s) for p in [-129, -128, 128, 2048, 3500]
                 for v in [-5, -4, 4, 5] for s in ['', 'The bob is ', 'π what?']]
        test = """
        const [model, cases] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(cases.map(([p, v, s]) =>
          [caption(model, p, v), scores(model, p, v, s)])));
        """
        actual = subprocess.check_output(['node', '-e', js + test],
                                         input=json.dumps([self.model, cases]), text=True)
        expected = [[words.caption(self.model, p, v), words.scores(self.model, p, v, s)]
                    for p, v, s in cases]
        self.assertEqual(json.loads(actual), expected)
