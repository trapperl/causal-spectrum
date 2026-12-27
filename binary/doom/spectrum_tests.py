"""Contract checks only. No generated game, Doom assets or benchmark results."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from . import stream
from .arena145 import CHAMPION, LIMIT, Result
from .selfplay import _draw
from .spectrum_hangar import SPLITS, matched, menu
from .spectrum_policy import FORK, INDEX, cues, fit

PATCHES = (((),), (("MOVE_LEFT",),), (("MOVE_RIGHT",),))
LEFT = (0, 1, 0)
RIGHT = (0, 0, 1)
KEEP = (1, 0, 0)


def prefix(brightness):
    samples = [(0,)*40]*(INDEX+1)
    samples[-2] = (brightness,)+(0,)*39
    return samples


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = cues(prefix(1)), cues(prefix(0))
        self.first = [(self.a, LEFT), (self.b, LEFT)]*2
        self.check = [(self.a, LEFT)]*2

    def test_equivalent_histories_transfer_real_button_decision(self):
        grouped, audit = fit(self.first, [], self.check, PATCHES)
        raw, _ = fit(self.first, [], self.check, PATCHES, "raw")
        self.assertEqual(audit["eligible_merges"], 1)
        self.assertEqual(grouped.choose(prefix(0), FORK, ()), (1, PATCHES[1]))
        self.assertIsNone(raw.choose(prefix(0), FORK, ()))
        self.assertIsNone(grouped.choose([], FORK-16, ()))

    def test_distinguishing_intervention_revokes_transfer(self):
        # Both keys still prefer the same patch. Evidence differs on action 2 only.
        second = [(self.b, (0, 1, 1))]
        player, audit = fit(self.first, second, self.check, PATCHES)
        self.assertEqual(audit["eligible_merges"], 0)
        self.assertEqual(audit["split"][0][2], 2)
        self.assertEqual(audit["past"], audit["split"])
        self.assertIsNone(player.choose(prefix(0), FORK, ()))
        self.assertEqual(player.choose(prefix(1), FORK, ()), (1, PATCHES[1]))

    def test_local_loss_veto_sparse_unseen_and_tie(self):
        player, _ = fit(self.first, [], self.check+[(self.b, KEEP)], PATCHES)
        self.assertEqual(player.explain(self.b), (0, "local_loss"))
        player, _ = fit(self.first[:1], [], self.check, PATCHES)
        self.assertEqual(player.explain(self.a), (0, "too_sparse"))
        self.assertEqual(player.explain(self.b), (0, "unseen"))
        player, _ = fit([(self.a, KEEP), (self.a, RIGHT)], [], self.check, PATCHES)
        self.assertEqual(player.explain(self.a), (0, "keep_best_or_tied"))

    def test_no_future_input_or_partial_labels(self):
        with self.assertRaises(ValueError):
            cues(prefix(0)+[(0,)*40])
        with self.assertRaises(ValueError):
            fit([(self.a, (0, 1))], [], self.check, PATCHES)
        with self.assertRaises(ValueError):
            fit([(self.b, (0, True, 0))], [], self.check, PATCHES)

    def test_prefix_and_seed_mismatch_fail_closed(self):
        early = Result(77, "death", FORK, [], (), False, "a")
        self.assertIsNone(matched(77, [early]*3))
        with self.assertRaises(RuntimeError):
            matched(78, [early]*3)
        a, b = (Result(77, "cut", LIMIT, prefix(0), (), False, "d", [s]*(INDEX+1))
                for s in ("p", "q"))
        with self.assertRaises(RuntimeError):
            matched(77, [a, a, b])

    def test_menu_changes_only_one_move(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"plan.json"
            for move in ([], ["MOVE_RIGHT"], ["MOVE_LEFT", "USE"]):
                stream.save(path, [move]*CHAMPION)
                patches, plans = menu(path)
                self.assertEqual(len(set(patches)), 3)
                self.assertEqual(len({p[:FORK]+p[FORK+1:] for p in plans}), 1)
                self.assertTrue(all(len(p) == LIMIT for p in plans))
                self.assertEqual(plans[0][FORK], tuple(sorted(move)))
        starts = [s for group in SPLITS.values() for s in group]
        self.assertEqual(len(starts), len(set(starts)))

    def test_integer_ticket_uses_two_random_words(self):
        a, b = Random(139), Random(139)
        for threshold in (5, 7)*50:
            n = ((b.getrandbits(32) >> 5) << 26) | (b.getrandbits(32) >> 6)
            self.assertEqual(_draw(a, threshold), n < (threshold << 53)//10)
        self.assertEqual(a.getstate(), b.getstate())


if __name__ == "__main__":
    unittest.main()
