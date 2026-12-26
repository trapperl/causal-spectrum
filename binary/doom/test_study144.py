"""Exercise the paired learner and a frozen comparison without any game data."""

from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import practice144 as practice, study144 as study, stream
from .arena144 import CHAMPION, LIMIT, Result
from .reflex144 import pad, Reflex


PLAN = (("MOVE_FORWARD",),)*(CHAMPION-1) + (("USE",),)


class SyntheticArena:
    """Four observable situations. Only the fourth requires a late recovery."""

    def __init__(self):
        self.games = 0
        self.calls = []

    def play(self, jobs):
        self.calls.append([job[0] for job in jobs])
        self.games += len(jobs)
        return [self.one(*job) for job in jobs]

    def one(self, seed, moves, sense, policy):
        assert sense
        kind = seed % 4
        trail, prefixes = [], []
        choice = -1
        for at in range(0, CHAMPION+1, 16):
            if at == CHAMPION and early:
                break
            trail.append((kind*65 + at//16,)*40)
            prefixes.append(sha256(str((kind, moves[:at])).encode()).hexdigest())
            if policy is not None and choice == -1:
                selected = policy.choose(trail, at)
                if selected is not None:
                    choice, moves = selected
            side = "MOVE_LEFT" in moves[64]
            early = (kind == 0 or (kind == 1 and not side) or (kind == 2 and side))
        tail = kind == 3 and any("USE" in m for m in moves[CHAMPION:])
        steps = CHAMPION if early else 548 if tail else LIMIT
        status = "exit" if early or tail else "cut"
        digest = sha256(str((kind, moves[:steps], status)).encode()).hexdigest()
        return Result(seed, status, steps, trail, choice, early, digest, prefixes)


class StudyTests(unittest.TestCase):
    def test_disjoint_starts_and_old_test_quarantined(self):
        groups = [range(14900000, 14900020), range(15300001, 15300501), [study.SMOKE],
                  range(practice.MAP_FIRST, practice.MAP_FIRST+practice.N_MAP),
                  range(practice.CHECK_FIRST, practice.CHECK_FIRST+practice.CHECK*practice.ROUNDS),
                  practice.LESSONS, practice.TUNE, study.FINAL]
        self.assertEqual(sum(map(len, groups)), len(set().union(*groups)))
        self.assertEqual(len(study.FINAL), 500)
        self.assertEqual(practice.FORKS[-1], CHAMPION)

    def test_invalid_champion_and_failed_fingerprint(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "plan.json"
        for plan in [PLAN[:-1], PLAN+((),)*7, (("USE", "USE"),)*544, ([1],)*544]:
            stream.save(path, plan)
            with self.assertRaises(ValueError):
                study.load_plan(path)
        with self.assertRaises(RuntimeError):
            study.verify(SyntheticArena(), PLAN)

    def test_preserve_when_no_change_earns_support(self):
        arena = SyntheticArena()
        starts = practice.baseline(arena, PLAN, range(20))
        chart = practice.RouteMap.fit([(s.trail, s.by544) for s in starts])
        model = Reflex(PLAN, chart, [])
        tune = practice.tune(model, starts, {})
        self.assertEqual(tune["fixed_at"], -1)
        self.assertEqual(tune["adaptive"]["switches"], 0)
        self.assertEqual(model.threshold, 101)
        original = starts[0]
        repeat = arena.one(original.seed, pad(PLAN), True, model)
        self.assertIsNone(study.audit(model, original, repeat))
        repeat.digest = "bad"
        with self.assertRaises(RuntimeError):
            study.audit(model, original, repeat)

    def test_rehearsal_learns_both_choices_and_freezes_before_scoring(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source, root = folder/"route.json", folder/"run"
        stream.save(source, PLAN)
        arena = SyntheticArena()
        with (patch.object(study.record, "identify", return_value=("Doom shareware 1.9", "mock")),
              patch.object(study, "Engine", return_value=nullcontext(SimpleNamespace(wad_sha256="mock"))),
              patch.object(study.experiment, "smoke", return_value=dict(identical=True)),
              patch.object(study, "Arena", return_value=nullcontext(arena)),
              patch.object(study, "IDENTITY", "1001"),
              patch.object(study, "FINAL", range(15510001, 15510017)),
              patch.object(practice, "N_MAP", 80), patch.object(practice, "CHECK", 16),
              patch.object(practice, "FORKS", (64, 544)),
              patch.object(practice, "LESSONS", range(401, 433)),
              patch.object(practice, "TUNE", range(501, 533)), redirect_stdout(StringIO())):
            report = study.study(None, source, root, 1, 50)
            with self.assertRaises(FileExistsError):
                study.study(None, source, root, 1, 50)
        self.assertEqual(stream.load(root/"summary.json"), {**report, "training":
                         {**report["training"], "forks": [64, 544]}})
        self.assertEqual(len(report["rounds"]), 2)
        self.assertTrue(report["complete"])
        self.assertTrue(all(max(batch, default=0) < 15510001 for batch in arena.calls[:-2]))
        result = report["test"]
        comparison = result["champion_vs_144"]
        self.assertEqual(comparison["by544"], dict(games=16, base=8, player=12,
                                                   gained=4, lost=0, both=8, neither=4))
        self.assertEqual(comparison["by640"]["player"], 16)
        self.assertEqual(result["choices"], {"64": 4, "544": 4})
        self.assertEqual(result["drift"]["64"]["misses"], 8)
        self.assertEqual(result["drift"]["64"]["alerted_misses"], 8)
        self.assertEqual(result["reproduced_games"], 36)
        self.assertNotIn("MOVE_FORWARD", stream.encode(report))
        self.assertNotIn(str(folder), stream.encode(report))
        path = root/"model.json"
        model = Reflex.from_dict(stream.load(path)["model"])
        study.frozen(path, model, report["model_sha256"])
        model.support += 1
        with self.assertRaises(RuntimeError):
            study.frozen(path, model, report["model_sha256"])


if __name__ == "__main__":
    unittest.main()
