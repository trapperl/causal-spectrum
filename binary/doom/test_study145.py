"""Small observable rehearsal of training, paired prediction and skill return."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import practice145 as practice, study145 as study, stream
from .arena145 import Result, CHAMPION, LIMIT, OFFSETS
from .planner145 import plan_with


PLAN = (("MOVE_FORWARD",),)*(CHAMPION-1) + (("USE",),)
PADDED = PLAN+((),)*(LIMIT-CHAMPION)


class Simulated:
    """Two situations need the same first change, one also needs a second."""

    def __init__(self, iwad, workers, deadline, skill=2):
        self.skill = skill
        self.games = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def play(self, jobs):
        self.games += len(jobs)
        return [self.one(*j) for j in jobs]

    def one(self, seed, plan, sense, policy):
        assert sense
        kind = seed%4
        choices, trail, prefixes = (), [], []
        for at in OFFSETS:
            first = "MOVE_LEFT" in plan[448]
            second = "MOVE_LEFT" in plan[496]
            win = (kind in (0, 3) or (first and (kind == 1 or second)))
            if self.skill == 1:
                win = seed not in study.OLD[-2:]
            if at >= CHAMPION and win:
                break
            # No future decision can affect this pre-action observation.
            value = 20 if kind in (0, 3) else 160
            if at > 448 and first:
                value = 70 if kind == 1 else 205
            trail.append((value,)*40)
            prefixes.append((seed, at, hash(plan[:at]), value))
            if policy is not None:
                decision = policy.choose(trail, at, choices)
                if decision is not None:
                    action, change = decision
                    choices += ((at, action),)
                    plan = plan_with(plan, at, change)
        status, n = ("exit", CHAMPION) if win else ("cut", LIMIT)
        return Result(seed, status, n, trail, choices, win, str(hash(plan[:n])), prefixes)


class Study145Tests(unittest.TestCase):
    def test_starts_and_budget(self):
        stages = [study.REFERENCE, study.RETURN, practice.MAP, practice.SCREEN,
                  practice.CHECK, practice.FIT, practice.SECOND, practice.AUDIT,
                  practice.FINAL, study.OLD, [study.SMOKE], range(14900000, 14900020)]
        self.assertEqual(len(set().union(*stages)), sum(map(len, stages)))
        self.assertEqual(len(practice.FINAL), 500)
        self.assertEqual(len(practice.FORKS), 10)
        self.assertGreaterEqual(8*len(practice.FORKS)*practice.WIDTH, 2000)

    def test_distinct_composable_patches_preserve_time_and_prefix(self):
        for at in practice.FORKS:
            patches = practice.proposals(PADDED, at, 80)
            self.assertEqual(len(set(patches)), 80)
            for p in patches:
                alt = plan_with(PADDED, at, p)
                self.assertEqual(alt[:at], PADDED[:at])
                self.assertNotEqual(alt, PADDED)
                self.assertEqual(len(alt), LIMIT)
                self.assertEqual(alt[537], ("USE",))
                self.assertEqual(alt[at+len(p):], PADDED[at+len(p):])

    def test_no_wrong_plan_or_unrecognized_controls(self):
        p = Path(self.enterContext(TemporaryDirectory()))/"p.json"
        for data in [PLAN[:-1], PLAN+((),)*6, (("USE", "USE"),)*538, ([None],)*538]:
            stream.save(p, data)
            with self.assertRaises(ValueError):
                study.load_plan(p)

    def test_full_run_reaches_new_goals_after_second_correction(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source, out = folder/"plan.json", folder/"run"
        stream.save(source, PLAN)
        with (patch.object(study.record, "identify", return_value=("Doom shareware 1.9", "mock")),
              patch.object(study, "Engine", return_value=nullcontext(SimpleNamespace(wad_sha256="mock"))),
              patch.object(study.experiment, "smoke", return_value=dict(identical=True)),
              patch.object(study.transfer145, "run", return_value=dict(reload_identical=True)),
              patch.object(study.abstraction145, "compare", return_value={}),
              patch.object(study, "Arena", Simulated), patch.object(study, "RETURN", range(601, 613)),
              patch.object(practice, "WIDTH", 4), patch.object(practice, "FORKS", (448, 496)),
              patch.object(practice, "MAP", range(1, 33)), patch.object(practice, "SCREEN", range(50, 82)),
              patch.object(practice, "CHECK", range(100, 124)), patch.object(practice, "FIT", range(150, 182)),
              patch.object(practice, "SECOND", range(200, 232)), patch.object(practice, "AUDIT", range(301, 313)),
              patch.object(practice, "FINAL", range(501, 517)), redirect_stdout(StringIO())):
            report = study.study(None, source, out, 1, 100)
            with self.assertRaises(FileExistsError):
                study.study(None, source, out, 1, 100)
        self.assertTrue(report["complete"])
        self.assertEqual(report, stream.load(out/"summary.json"))
        self.assertEqual(report["test"]["counts"], {"0": 8, "1": 4, "2": 4})
        self.assertEqual(report["test"]["versus"]["single"]["by538"]["gained"], 4)
        self.assertEqual(report["test"]["versus"]["champion"]["by538"]["player"], 16)
        self.assertEqual(report["retention"]["by538"]["lost"], 0)
        self.assertEqual(report["forecast"]["modes"]["both"]["pairs"], 24)
        self.assertEqual(report["test"]["reproduced_games"], 50)
        self.assertEqual(stream.digest(out/"model.json"), report["model_sha256"])
        self.assertNotIn(str(folder), stream.encode(report))
        self.assertNotIn("MOVE_LEFT", stream.encode(report))


if __name__ == "__main__":
    unittest.main()
