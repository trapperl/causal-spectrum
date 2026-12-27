"""Offline 155 schedule, provenance and recovery tests. No strength measured."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import chess_joint_run as runner
else:
    import chess_joint_run as runner

SCRIPT = Path(runner.__file__).resolve()
STUB = r"""#!/usr/bin/env python3
import json, os, signal, sys
from pathlib import Path

if sys.argv[1] == "--version":
    print("mock")
elif sys.argv[1] == "train":
    assert not {"STOCKFISH", "INTERRUPT"} & set(os.environ)
    folder, model = map(Path, sys.argv[2:4])
    assert model.read_text() == "154 seed 22"
    seconds, threads, depth, seed = map(int, sys.argv[4:])
    assert (seed, seconds) in ((19055,4), (15522,900)) and (threads,depth) == (13,2)
    assert folder.name == "run"+str(seed) and not list(folder.iterdir())
    t = dict(seed=seed, threads=threads, depth=depth, seconds=seconds, rounds=2, games=50)
    (folder / "training.json").write_text(json.dumps(t))
    (folder / "best.txt").write_text(str(seed))
else:
    script, exe, model, fish, setting, first, count, dest, arm = sys.argv[1:]
    first, count = int(first), int(count)
    assert Path(script).name == "chess_joint_match.js"
    assert Path(model).read_text() == ("19055" if count == 2 else "15522")
    assert Path(fish).read_text() == "mock fish"
    if count == 2:
        assert (setting,first,arm) == ("elo:1320",0,"full")
    else:
        assert count == 8 and arm in ("full","single","immediate","base")
        assert Path(dest).parent.name == ("matches" if arm=="full" else "matches-"+arm)
    if setting.startswith("skill:"):
        assert arm == "full" and 0 <= first < 64
    if os.environ.get("INTERRUPT") and first == 16 and setting == "elo:1320" and arm == "full":
        os.kill(os.getppid(), signal.SIGTERM)
        signal.pause()
    src = Path(script).parent.parent / "results/spectrum/echo/fresh.json"
    openings = json.loads(src.read_text(), parse_float=str)["starts"]["selected"]
    outcome = {"single":-1, "immediate":-1, "base":1}.get(arm)
    games = [dict(k=k, side=side, winner=1 if outcome is None else side*outcome, reason="mock",
                  moves=openings[k]["moves"]+[1])
             for k in range(first, first+count) for side in (1,-1)]
    wins = sum(g["winner"] == g["side"] for g in games)
    data = dict(stockfish="Stockfish 19", arm=arm, setting=setting, first=first, count=count,
                games=games, wins=wins, draws=0, losses=2*count-wins, endings={"mock":2*count},
                plies=sum(len(g["moves"]) for g in games), replies=0, foreseen=0)
    tmp = dest + "." + str(os.getpid()) + ".part"
    with open(tmp, "x") as f:
        json.dump(data,f)
    os.link(tmp,dest)
    os.unlink(tmp)
"""


class TestJointRun(unittest.TestCase):
    def test_schedule(self):
        blocks = list(runner.schedule(Path("out")))
        self.assertEqual(len(blocks), 23)
        unique = set()
        for block in blocks:
            self.assertEqual(len(block), 8)
            self.assertEqual(len({s for _, s, _, _ in block}), 1)
            for arm, setting, first, path in block:
                start = 64 if setting in ("elo:1400","elo:1500","elo:1600","elo:1700") else 0
                self.assertIn(first, range(start,start+64,8))
                self.assertNotIn(path, unique)
                unique.add(path)
                peers = [a for a, _, k, _ in block if k == first]
                self.assertEqual(peers, ["full"] if setting.startswith("skill:")
                                 else ["full", "single", "immediate", "base"])

    def test_interrupt_and_resume(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp).resolve()
            stub, out, base, fish = [root / name for name in ("node", "out", "154", "sf")]
            stub.write_text(STUB)
            stub.chmod(0o700)
            base.write_text("154 seed 22")
            fish.write_text("mock fish")
            cmd = [sys.executable, "-B", SCRIPT, "--exe", stub, "--stockfish", fish,
                   "--base-model", base, "--out", out, "--revision", "a"*40]
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ["PATH"],
                       INTERRUPT="", STOCKFISH=str(fish))
            summary = out / "summary.json"
            stopped = subprocess.run(cmd, env=dict(env, INTERRUPT="1"), capture_output=True)
            self.assertNotEqual(stopped.returncode, 0)
            data = runner.read(summary)
            self.assertEqual((data["status"], data["games"], data["total_games"]), ("stopped", 32, 128))
            self.assertNotIn(str(root), summary.read_text())
            self.assertNotEqual(subprocess.run(cmd, env=env, capture_output=True).returncode, 0)
            with tempfile.TemporaryDirectory(dir=".") as other:
                # A changed opponent cannot inherit the partial scores.
                snapshot = Path(other).resolve() / "stopped"
                import shutil
                shutil.copytree(out, snapshot)
                fish.write_text("changed")
                bad = [snapshot if item == out else item for item in cmd] + ["--resume"]
                result = subprocess.run(bad, env=env, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"input or player changed", result.stderr)
                fish.write_text("mock fish")
            done = subprocess.run(cmd+["--resume"], env=env, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            data = runner.read(summary)
            self.assertEqual(data["status"], "complete")
            self.assertEqual((data["games"], data["total_games"], data["resumes"]), (1024, 2944, 1))
            self.assertEqual(data["training"]["15522"]["seed"], 15522)
            self.assertEqual(data["smoke"]["training"]["19055"]["seed"], 19055)
            self.assertEqual(len(list((out / "matches").glob("*.json"))), 64)
            self.assertEqual(data["rated"]["games"], 640)
            self.assertEqual(data["rated"]["delta_x2"], 5)
            self.assertEqual(data["settings"]["elo:1320"]["original"]["points_x2"], 211)
            self.assertTrue(data["matched_rated_total"])
            self.assertTrue(data["beat_both"])
            self.assertFalse(data["beat_base"])
            for arm in ("base", "single", "immediate"):
                row = data["baselines"][arm]
                self.assertEqual(row["games"], 640)
                self.assertEqual(row["repair_minus_baseline_x2"], -640 if arm=="base" else 640)
                self.assertEqual(len(list((out / ("matches-"+arm)).glob("*.json"))), 40)
            self.assertNotEqual(subprocess.run(cmd+["--resume"], env=env, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
