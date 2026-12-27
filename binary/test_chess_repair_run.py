"""Offline orchestration checks with stub processes. No chess score is measured."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("chess_repair_run.py")
STUB = r"""#!/usr/bin/env python3
import json, os, signal, sys
from pathlib import Path

if sys.argv[1] == "--version":
    print("mock")
elif sys.argv[1] == "train":
    assert "ORIGINAL_MODEL" not in os.environ
    folder = Path(sys.argv[2])
    seconds, threads, depth, seed = map(int, sys.argv[3:])
    assert seconds == (4 if seed > 100 else 900)
    assert (threads, depth) == (13, 2)
    t = dict(seed=seed, threads=threads, depth=depth, seconds=seconds, rounds=2,
             games=50, coarse_classes=3, fine_classes=6, addresses=100)
    (folder / "training.json").write_text(json.dumps(t))
    (folder / "best.txt").write_text(str(seed))
else:
    script, exe, model, fish, setting, first, count, dest, *extra = sys.argv[1:]
    first, count = int(first), int(count)
    arm = Path(dest).parent.name.removeprefix("matches-")
    if arm == "original":
        assert Path(exe).name == "old" and Path(model).read_text() == "original"
    else:
        assert Path(exe).name == "node"
        assert Path(model).read_text() == ("19022" if count == 2 else "22")
    assert extra == ([arm] if arm in ("single", "shuffle") else [])
    if setting.startswith("skill:"):
        assert arm == "matches" and 0 <= first < 64
    if os.environ.get("INTERRUPT") and first == 16 and setting == "elo:1320" and arm == "matches":
        os.kill(os.getppid(), signal.SIGTERM)
        signal.pause()
    openings = Path(script).parent.parent / "results/spectrum/echo/fresh.json"
    starts = json.loads(openings.read_text(), parse_float=str)
    outcome = {"single": -1, "shuffle": -1, "original": 1}.get(arm)
    games = [dict(k=k, side=side, winner=1 if outcome is None else side * outcome, reason="mock",
                  moves=starts["starts"]["selected"][k]["moves"] + [1])
             for k in range(first, first + count) for side in (1, -1)]
    wins = sum(g["winner"] == g["side"] for g in games)
    data = dict(stockfish="Stockfish 19", setting=setting, first=first, count=count,
                games=games, wins=wins, draws=0, losses=2*count-wins, endings={"mock": 2 * count},
                plies=sum(len(g["moves"]) for g in games), replies=0, foreseen=0)
    if extra:
        data["arm"] = extra[0]
    tmp = dest + "." + str(os.getpid()) + ".part"
    with open(tmp, "x") as f:
        json.dump(data, f)
    os.link(tmp, dest)
    os.unlink(tmp)
"""


class RunTest(unittest.TestCase):
    def test_interrupt_resume_and_locks(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp).resolve()
            stub, out = root / "node", root / "out"
            stub.write_text(STUB)
            stub.chmod(0o700)
            original = root / "old"
            original.write_text("old executable")
            model = root / "old.txt"
            model.write_text("original")
            cmd = [sys.executable, "-B", SCRIPT, "--exe", stub, "--stockfish", "unused",
                   "--original-exe", original, "--original-model", model,
                   "--out", out, "--revision", "a" * 40]
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                       INTERRUPT="", ORIGINAL_MODEL=str(model))
            summary = out / "summary.json"
            stopped = subprocess.run(cmd, env=dict(env, INTERRUPT="1"), capture_output=True)
            self.assertNotEqual(stopped.returncode, 0)
            data = json.loads(summary.read_text())
            self.assertEqual((data["status"], data["games"], data["total_games"]), ("stopped", 32, 128))
            self.assertNotEqual(subprocess.run(cmd, env=env, capture_output=True).returncode, 0)
            done = subprocess.run(cmd + ["--resume"], env=env, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            data = json.loads(summary.read_text())
            self.assertEqual((data["status"], data["games"]), ("complete", 1024))
            self.assertEqual(len(list((out / "matches").glob("*.json"))), 64)
            self.assertEqual(data["rated"]["games"], 640)
            self.assertEqual(data["rated"]["delta_x2"], -108)
            self.assertFalse(data["matched_rated_total"])
            self.assertEqual(data["total_games"], 2944)
            self.assertTrue(data["beat_both"])
            self.assertFalse(data["beat_original"])
            for arm in ("original", "single", "shuffle"):
                tmp = data["baselines"][arm]
                self.assertEqual(tmp["games"], 640)
                self.assertEqual(tmp["repair_minus_baseline_x2"], -640 if arm == "original" else 640)
                self.assertEqual(len(list((out / ("matches-" + arm)).glob("*.json"))), 40)
            self.assertNotEqual(subprocess.run(cmd + ["--resume"], env=env, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
