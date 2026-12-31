"""Independent checks of transfer screening, fallback and context isolation."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177 import tapes
from ..qwen177.search import _energy
from . import contexts, repair


class ContextTests(unittest.TestCase):
    def test_starts_stay_disjoint_and_split_by_complete_stem(self):
        starts = (tapes.STEMS + contexts.SUPPORT + contexts.SCREEN + contexts.FRESH +
                  (tapes.GENERATION,) + tapes.UNSEEN)

        class Tokens:
            def encode(self, stem, add_special_tokens):
                return [starts.index(stem)] * tapes.START

        familiar, aux, fresh = contexts.batches(Tokens())
        self.assertEqual((len(familiar), len(aux), len(fresh)), (16, 48, 16))
        np.testing.assert_array_equal(np.concatenate((familiar, aux, fresh))[:, 0], np.arange(80))
        acts = np.arange(48*8*3, dtype=np.float32).reshape(48, 8, 3)
        support, screen = repair.split_auxiliary(acts)
        np.testing.assert_array_equal(support, acts[:32].reshape(-1, 3))
        np.testing.assert_array_equal(screen.reshape(4, 4, 8, 3), acts[32:].reshape(4, 4, 8, 3))
        with self.assertRaises(ValueError):
            repair.split_auxiliary(acts[:-1])

        class Duplicate(Tokens):
            def encode(self, stem, add_special_tokens):
                if stem == contexts.FRESH[-1]:
                    stem = contexts.SCREEN[0]
                return super().encode(stem, add_special_tokens)

        with self.assertRaisesRegex(ValueError, "reused context"):
            contexts.batches(Duplicate())

        class SameBeginning(Tokens):
            def encode(self, stem, add_special_tokens):
                coded = super().encode(stem, add_special_tokens)
                if stem == contexts.FRESH[0]:
                    coded[:2] = [starts.index(contexts.SUPPORT[0])]*2
                return coded

        with self.assertRaisesRegex(ValueError, "scored prefixes"):
            contexts.batches(SameBeginning())


class ScreenTests(unittest.TestCase):
    @staticmethod
    def scalar(values):
        w = np.zeros((1, 1), np.float32)
        x = np.ones((4, 1), np.float32)
        target = np.asarray(values, np.float32).reshape(4, 1)
        return repair.screen_read(w, np.array([0]), w, w+1, x, target)

    def test_closed_interval_optimum_and_zero_baseline(self):
        for value, optimum in ((-.5, 0.), (0., 0.), (.25, .25), (1., 1.), (3., 1.)):
            edit, row = self.scalar([value]*4)
            self.assertEqual(row["optimum"], optimum)
            self.assertEqual(row["scale"], optimum)
            self.assertEqual(row["worse_groups"], 0)
            self.assertEqual(row["improved_groups"], 4 if optimum else 0)
            self.assertEqual(row["fallback"], int(optimum == 0))
            self.assertEqual(edit[1].shape, (1, int(optimum > 0)))
            if value:
                self.assertAlmostEqual(row["screen_error"], abs(value-optimum)/abs(value))
            else:
                self.assertIsNone(row["screen_error"])
                self.assertIsNone(row["unscaled_error"])
            json.dumps(row, allow_nan=False)

    def test_half_optimum_passes_all_groups(self):
        target = np.array([1., 1., 1., .25])
        (ids, read), row = self.scalar(target)
        self.assertEqual(row["optimum"], target.mean())
        self.assertEqual(row["scale"], .5 * target.mean())
        self.assertGreater(abs(target[-1] - row["optimum"]), target[-1])
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(read, [[row["scale"]]])
        self.assertTrue(np.all(abs(target - row["scale"]) < target))
        self.assertEqual(row["improved_groups"], 4)

    def test_one_conflicting_group_blocks_a_global_improvement(self):
        for last in (-.125, 0.):
            target = np.array([1., 1., 1., last])
            (ids, read), row = self.scalar(target)
            self.assertGreater(row["optimum"], 0.)
            self.assertLess(row["unscaled_error"], 1.)
            self.assertEqual(row["fallback"], 1)
            self.assertEqual(row["screen_error"], 1.)
            self.assertEqual(len(ids), 0)
            self.assertEqual(read.shape, (1, 0))

    def test_checks_discrete_writes_and_omits_unchanged_columns(self):
        # In this binade [1, 2), BF16 spacing is 1/128. Emulate round-to-
        # nearest-even independently of the machine's available Torch build.
        def rounded(weight, columns):
            self.assertTrue(np.all((columns >= 1.) & (columns < 2.)))
            return np.rint(columns*128)/128

        w = np.ones((1, 2), np.float32)
        x = np.tile(np.eye(2, dtype=np.float32), (4, 1))
        ids = np.arange(2)
        with patch.object(repair, "_stored", side_effect=rounded):
            proposal = w + np.array([[2.**-9, 2.**-7]], np.float32)
            target = x @ (proposal-w).T
            (keep, read), row = repair.screen_read(w, ids, w, proposal, x, target)
            np.testing.assert_array_equal(keep, [1])
            np.testing.assert_array_equal(read, [[1.+2.**-7]])
            self.assertAlmostEqual(row["screen_error"], 1/np.sqrt(17))
            # An exact continuous solution rounds away. The full step survives
            # casting but overshoots and costs more than no correction.
            proposal = w + .005
            target = np.full((len(x), 1), .003, np.float32)
            (keep, _), row = repair.screen_read(w, ids, w, proposal, x, target)
            self.assertAlmostEqual(row["optimum"], .6, places=5)
            self.assertGreater(row["unscaled_error"], 1.)
            self.assertEqual(row["fallback"], 1)
            self.assertEqual(len(keep), 0)

    def test_multichannel_group_oracle(self):
        rng = np.random.default_rng(180)
        for _ in range(12):
            ids = np.array([2, 5, 6])
            weight = rng.normal(size=(5, 8)).astype(np.float32)
            old = weight[:, ids]
            proposal = old + rng.normal(size=old.shape).astype(np.float32)
            x = rng.normal(size=(32, 3)).astype(np.float32)
            signal = x @ (proposal.astype(float) - old).T
            y = (rng.uniform(-.2, 1.1)*signal + rng.normal(size=signal.shape)).astype(np.float32)
            (keep, new), row = repair.screen_read(weight, ids, old, proposal, x, y)
            a = np.linalg.lstsq(signal.reshape(-1, 1), y.ravel(), rcond=None)[0][0]
            self.assertAlmostEqual(row["optimum"], np.clip(a, 0, 1), places=12)
            patched = weight.copy()
            patched[:, keep] = new
            actual = y - x @ (patched[:, ids].astype(float) - old).T
            for before, after in zip(np.split(y.astype(float), 4), np.split(actual, 4)):
                self.assertLessEqual(np.linalg.norm(after), np.linalg.norm(before))
            self.assertAlmostEqual(row["screen_error"],
                                   np.linalg.norm(actual)/np.linalg.norm(y.astype(float)))

    def test_invalid_screen(self):
        w = np.ones((1, 1), np.float32)
        x = np.ones((4, 1), np.float32)
        kwargs = dict(weight=w, ids=np.array([0]), original=w, proposed=w+1, check_x=x, target=x)
        for invalid in (dict(groups=0), dict(groups=True), dict(groups=-2),
                        dict(original=w[:, :0]), dict(proposed=w*np.inf), dict(target=x[:0]),
                        dict(check_x=x*np.nan), dict(target=x[:-1], check_x=x[:-1])):
            with self.assertRaises(ValueError):
                repair.screen_read(**(kwargs | invalid))


class RepairTests(unittest.TestCase):
    @staticmethod
    def twin(factor, confirmation=None):
        h = np.r_[1., 2., -1., -2.].astype(np.float32)
        x = np.column_stack((-2*h, h))
        w = np.array([[1., 4.]], np.float32)
        screen = np.column_stack((factor*h, h)).astype(np.float32)
        extra = (np.tile(x, (3, 1)), screen)
        bank, stats = repair.fit(x, w, _energy(w, x), np.arange(2), [1, 1], extra,
                                 confirmation=confirmation)
        return bank[1], stats["1"]

    def test_signed_partner_and_screen_reversal(self):
        (ids, read), row = self.twin(-2.)
        self.assertEqual(row["exact_donors"], 1)
        np.testing.assert_array_equal(ids, [1])
        np.testing.assert_array_equal(read, [[2.]])
        self.assertEqual(row["screen_error"], 0.)
        (ids, _), row = self.twin(2.)
        self.assertEqual(row["exact_donors"], 1)
        self.assertEqual(row["unscaled_error"], 2.)
        self.assertEqual(row["screen_error"], 1.)
        self.assertEqual(row["fallback"], 1)
        self.assertFalse(len(ids))

    def test_changed_confirmation_cannot_modify_the_edit(self):
        first = np.array([[-1., 1.], [-2., 2.]], np.float32)
        opposite = first * np.array([[-1., 1.]], np.float32)
        no_signal = first.copy()
        no_signal[:, 0] = 0.
        edit, report = self.twin(-1.)
        self.assertEqual(report["scale"], .5)
        np.testing.assert_array_equal(edit[1], [[3.]])
        for confirmation, expected in ((first, 0.), (opposite, 2.), (no_signal, None)):
            other, observed = self.twin(-1., confirmation)
            for a, b in zip(edit, other):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(observed.pop("transfer_error"), expected)
            absolute = observed.pop("zero_target_absolute_error")
            self.assertEqual(absolute, np.sqrt(5.) if expected is None else None)
            self.assertEqual(observed, report)

    def test_silent_input_and_repeated_zero_screen(self):
        x = np.zeros((8, 5), np.float32)
        w = np.ones((2, 5), np.float32)
        edits, stats = repair.fit(x, w, _energy(w, x), np.arange(5), [1, 3], (x, x),
                                  confirmation=x)
        for k in (1, 3):
            self.assertEqual(edits[k][1].shape, (2, 0))
            row = stats[str(k)]
            self.assertEqual(row["silent_donors"], k)
            self.assertIsNone(row["screen_error"])
            self.assertEqual(row["zero_target_absolute_error"], 0.)
        for extra in ((x[:0], x), (x, x[:3]), (x[:, :-1], x)):
            with self.assertRaises(ValueError):
                repair.fit(x, w, _energy(w, x), np.arange(5), [1], extra)

    def test_a109_full_width_preserves_both_reads(self):
        k = 24064
        labels = np.r_[0, 1 + np.arange(k-1) % 63, 0, 1 + np.arange(1535) % 63]
        x = np.eye(64, dtype=np.float32)[:, labels]
        w = np.array([[1.] + [2.]*(k-1) + [3.]*1536], np.float32)
        bank, stats = repair.fit(x, w, _energy(w, x), np.arange(25600), [1, k],
                                 (x[::-1], np.roll(x, 1, axis=0)), confirmation=-x)
        for cut in (1, k):
            ids, read = bank[cut]
            self.assertTrue(np.all(ids >= cut))
            new = w.copy()
            new[:, ids] = read
            np.testing.assert_array_equal(x[:, cut:] @ new[:, cut:].T, x @ w.T)
            self.assertEqual(stats[str(cut)]["transfer_error"], 0.)
            self.assertEqual(stats[str(cut)]["exact_donors"], cut)
