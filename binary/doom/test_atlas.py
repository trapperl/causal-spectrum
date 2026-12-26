"""Practice, checkpoint and frozen replay on synthetic branching trajectories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import experiment, practice141, stream
from .atlas import Atlas
from .experience import Experience
from .model import GO, USE, Model, decode
from .navigation import descriptor
from .navigation import Route
from .test_model import OPTIONS, observation
from .test_study141 import BranchGame


class TimedGate(BranchGame):
    """Pause at a gate or drift into a dead end four decisions later.

    Staying on the original controls leaves the player stuck at the cap.
    Rushing through while running or firing kills the player.
    """

    def __init__(self, gate=5, volume=0):
        super().__init__()
        self.gate, self.volume = gate, volume

    def view(self):
        lost = self.wrong and self.i >= self.gate + 4
        return observation(245 if lost else 12 + self.i * 8, self.volume)

    def step(self, move):
        if self.i == self.gate:
            self.wrong = "MOVE_FORWARD" in move
            self.rushed = self.wrong and move != GO
        self.i += 1
        self.tic += 4
        if self.i == self.length:
            if self.rushed:
                return None, move, "death"
            if not self.wrong and move == USE:
                return None, move, "exit"
        return self.view(), move, "playing"


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        demo = self.root / "demo.av.gz"
        game = BranchGame(initial_seed=31)
        obs = game.reset(31)
        with stream.recording(demo, dict(map="E1M1")) as append:
            for i in range(game.length):
                now, tic = obs, game.tic
                obs, move, status = game.step(USE if i == game.length-1 else GO)
                append(tic, now, move, status)
        self.model = Model.fit([decode(demo, OPTIONS)], OPTIONS)
        self.model.route = Route.fit(demo)
        self.model.lessons = Experience()
        self.model.atlas = self.atlas = Atlas()

    def compare(self, game, seed):
        return practice141.compare(game, self.model, seed, None, archive=self.atlas)

    def play(self, game, player, name):
        path = self.root / f"{name}.av.gz"
        result = experiment.capture(game, path, 301, game.length, "model", player, OPTIONS)
        self.assertEqual(experiment.audit(path, player), result["steps"])
        with path.with_suffix(".jsonl").open(encoding="utf-8") as log:
            trace = [json.loads(line)["before"] for line in log]
        return result, trace

    def test_complete_controls_and_variants_retained_and_losses_counted(self):
        control = self.compare(BranchGame(initial_seed=31), 31)
        self.assertEqual((control["control"], control["pairs"]), ("exit", 0))
        winner, = self.atlas.paths
        self.assertEqual((winner.kind, winner.seed), ("control", 31))
        self.assertEqual(winner.route.to_dict(), self.model.route.to_dict())
        trial = self.compare(TimedGate(), 41)
        self.assertEqual(trial["control"], "cut")
        self.assertGreater(trial["negative"], 0)
        self.assertGreater(trial["variant_exits"], 0)
        self.assertEqual(len(self.atlas.paths), 1 + trial["variant_exits"])
        self.assertEqual(len(self.atlas.trials), trial["pairs"])
        for seed, at, plan, gain, index in self.atlas.trials:
            self.assertEqual((seed, at), (41, 5))
            if index is None:
                self.assertLess(gain, 0)
                continue
            self.assertGreater(gain, 0)
            path = self.atlas.paths[index]
            self.assertEqual((path.kind, path.seed), ("variant", seed))
            self.assertEqual(path.route.moves, (GO,)*at + plan + self.model.route.moves[at+len(plan):])
            self.assertEqual(path.poses.shape, (BranchGame.length, 3))
            self.assertEqual(path.sound.shape, (BranchGame.length, 5))

    def test_optional_archive_rejects_unmatched_winners(self):
        class DifferentPrefix(TimedGate):
            def view(self):
                rgb, pcm = super().view()
                if self.i == 1 and len(self.seeds) > 1:
                    pcm[0, 0] = 1
                return rgb, pcm

        practice141.compare(TimedGate(), self.model, 41, None)
        stats = self.compare(DifferentPrefix(), 42)
        self.assertGreater(stats["mismatched_prefixes"], 0)
        self.assertFalse(self.atlas.paths)
        self.assertFalse(self.atlas.trials)

    def test_repeat_seed_does_not_add_support_and_losses_reduce_score(self):
        self.compare(TimedGate(), 41)
        self.compare(TimedGate(), 41)
        self.assertFalse(self.atlas.offers())
        self.compare(TimedGate(), 42)
        score, wins, support, _ = self.atlas.offers()[5]
        self.assertEqual((wins, support), (2, 2))
        for plan in {plan for _, _, plan, _, win in self.atlas.trials if win is not None}:
            self.atlas.compare(43, 5, plan, -96, None)
        lower, wins, support, _ = self.atlas.offers()[5]
        self.assertLess(lower, score)
        self.assertEqual((wins, support), (2, 3))

    def test_stronger_timing_one_step_later_delays_switch(self):
        self.compare(TimedGate(5), 41)
        for seed in (42, 43, 44):
            self.compare(TimedGate(6), seed)
        self.assertEqual(set(self.atlas.offers()), {6})
        result, trace = self.play(TimedGate(6), self.model, "held-out")
        self.assertEqual(result["status"], "exit")
        self.assertEqual(trace[5]["policy"], "route")
        self.assertEqual(trace[6]["switch"], "paired")
        self.assertEqual(trace[6]["winning_seeds"], 4)
        self.assertNotEqual(self.atlas.paths[trace[6]["path"]].seed, 41)

    def test_frozen_round_trip_preserves_demo_and_selects_audible_variant(self):
        self.compare(TimedGate(), 41)
        self.compare(TimedGate(volume=2048), 42)
        checkpoint = self.root / "model.json"
        frozen = stream.encode(self.model.to_dict())
        stream.save(checkpoint, dict(model=self.model.to_dict(), wad_sha256=BranchGame.wad_sha256))
        loaded = experiment.load_checkpoint(checkpoint, BranchGame.wad_sha256)
        self.assertEqual(loaded.to_dict()["format"], "hangar-4")
        self.assertEqual(stream.encode(loaded.to_dict()), frozen)
        exact, trace = self.play(BranchGame(initial_seed=31), loaded, "unchanged")
        self.assertEqual(exact["status"], "exit")
        self.assertTrue(all(row["path"] == -1 and row["switch"] is None for row in trace))
        for volume, seed in ((0, 41), (2048, 42)):
            result, trace = self.play(TimedGate(volume=volume), loaded, f"sound-{volume}")
            self.assertEqual(result["status"], "exit")
            self.assertEqual([i for i, row in enumerate(trace) if row["switch"]], [5])
            self.assertEqual(loaded.atlas.paths[trace[5]["path"]].seed, seed)
            self.assertTrue(all(row["policy"] == "winning_path" for row in trace[5:]))
            self.assertEqual(trace[-1]["expected"], "exit")
        self.assertEqual(stream.encode(loaded.to_dict()), frozen)

    def test_autonomous_exit_adds_one_complete_path_without_paired_votes(self):
        for seed in (41, 42):
            self.compare(TimedGate(), seed)
        paths, votes = len(self.atlas.paths), len(self.atlas.trials)
        stats = practice141.play_and_learn(TimedGate(), self.model, 81, None,
                                           cap=BranchGame.length, archive=self.atlas)
        self.assertEqual(stats["status"], "exit")
        self.assertEqual(len(self.atlas.paths), paths + 1)
        path = self.atlas.paths[-1]
        self.assertEqual((path.kind, path.seed), ("autonomous", 81))
        self.assertEqual(len(path.route.moves), stats["steps"])
        self.assertEqual(len(self.atlas.trials), votes)

    def test_rejoin_shortlist_uses_approach_before_pruning_identical_rooms(self):
        # All 21 arrivals have the same last picture and sound. Only the
        # last path agrees with the approach to that room.
        for cue in ("vision", "sound"):
            with self.subTest(cue=cue):
                atlas = Atlas()
                for seed in range(21):
                    log, history = atlas.start(), []
                    for i, level in enumerate((33, 68, 120, 153)):
                        decoy = seed < 20 and i < 3
                        rgb, _ = observation(210 if decoy and cue == "vision" else level)
                        audio = (1, 0, 2, 2, 2) if decoy and cue == "sound" else (1, 0, 0, 1, 1)
                        image = descriptor(rgb)
                        history.append((image, audio, GO if i else ()))
                        log.append(rgb, image, audio, USE if i == 3 else GO)
                    atlas.keep("autonomous", seed, log, "exit")
                self.assertEqual(atlas.match(history, log.pose), (0, 20, 3))


if __name__ == "__main__":
    unittest.main()
