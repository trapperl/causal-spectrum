"""Exercise the fixed history split without a downloaded tokenizer."""
import re
import unittest
from unittest.mock import patch

import numpy as np

from . import contexts
from .shared import RANK


class Tokens:
    """Simple punctuation-aware tokenizer for the local fixtures only."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("unexpected special tokens")
        return [self.vocab.setdefault(word, len(self.vocab))
                for word in re.findall(r"\w+|[^\w\s]", text)]


class ContextTests(unittest.TestCase):
    def test_distinct_causal_histories_and_labels(self):
        tokenizer = Tokens()
        discovery, fresh = contexts.batches(tokenizer)
        first = contexts.FIRST
        self.assertEqual(discovery.shape, (128, first+16))
        self.assertEqual(fresh.shape, (32, first+9))
        self.assertEqual(discovery.dtype, np.int64)
        self.assertEqual(fresh.dtype, np.int64)
        for actual, repeat in zip((discovery, fresh), contexts.batches(tokenizer)):
            np.testing.assert_array_equal(actual, repeat)
        # A rough lexical diversity check. The real tokenizer and the actual
        # numerical rank of every projection need separate verification.
        self.assertGreater(np.unique(discovery[:, first:]).size, RANK)
        histories = {tuple(row[:i+1]) for row in discovery for i in range(first, first+16)}
        self.assertEqual(len(histories), 2048)
        for text, row in zip(contexts.EVALUATION, fresh, strict=True):
            full = tokenizer.encode(text, add_special_tokens=False)
            for i in range(first, first+8):
                self.assertEqual(row[i+1], full[i+1])
                histories.add(tuple(row[:i+1]))
        self.assertEqual(len(histories), 2048+256)

    def test_collisions_stop_before_evaluation(self):
        for text in (contexts.DISCOVERY[0], contexts.EVALUATION[-1], contexts.RESERVED[1],
                     contexts.earlier.FRESH[0], contexts.tapes.UNSEEN[1]):
            changed = (text + " plus extra words that change the ending",) + contexts.EVALUATION[1:]
            with self.subTest(text=text), patch.object(contexts, "EVALUATION", changed):
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    contexts.batches(Tokens())

    def test_missing_label_or_start(self):
        shortened = (" ".join(["test"] * (contexts.FIRST+8)),) + contexts.EVALUATION[1:]
        with patch.object(contexts, "EVALUATION", shortened):
            with self.assertRaisesRegex(ValueError, "short"):
                contexts.batches(Tokens())
        with patch.object(contexts, "DISCOVERY", contexts.DISCOVERY[:-1]):
            with self.assertRaisesRegex(ValueError, "split size"):
                contexts.batches(Tokens())
