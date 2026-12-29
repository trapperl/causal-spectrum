"""Offline subprocess and resume tests using local fixtures, no GPU."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


STUB = r'''
import json, sys
from pathlib import Path

def arg(name):
    return Path(sys.argv[sys.argv.index(name)+1])

def rows(n):
    return [f"{i}\ta b c\tq" for i in range(n)]

name = Path(sys.argv[0]).name
if name == "dataset.py":
    d = arg("--out")
    d.mkdir()
    for file in ["dev.json", "dataset.json"]:
        (d / file).write_text("{}")
    for file, n, answer in [("dev.tsv", 2, ""), ("train.tsv", 8, ""), ("human.tsv", 8, "\tb")]:
        (d / file).write_text("".join(r + answer + "\n" for r in rows(n)))
elif name == "teacher.py":
    d = arg("--out")
    d.mkdir(exist_ok=True)
    n = 4 if "--limit" in sys.argv else 8
    answers = d / "answers.tsv"
    if n == 8:
        assert len(answers.read_text().splitlines()) == 4
    answers.write_text("".join(r + "\t" + a + "\n" for r, a in zip(rows(n), "a-!c"*2)))
    (d / "codes.tsv").write_text("a\t" + "0"*64 + "\n")
    (d / "teacher.json").write_text(json.dumps(dict(
        status="complete", rows=n, total=8, words=1, generated_rows=4,
        generation_ms=2000, cumulative_generation_ms=500*n, peak_reserved_bytes=2, peak_allocated_bytes=1,
        answered=n//2, abstained=n//4, unusable=n//4)))
elif name == "world":
    _, action, base, out, labels, codes = sys.argv
    assert action == ("distill-flat" if "no_walk" in Path(out).name else "distill")
    data = Path(labels).read_text()
    if "human" in Path(out).name:
        assert codes == "-" and all(r.endswith("\tb") for r in data.splitlines())
        assert len(data.splitlines()) == (3 if "smoke" in out else 6)
    else:
        assert ("surface" in Path(out).name) == (codes == "-")
        assert Path(labels).name == "answers.tsv"
        if codes != "-":
            assert Path(codes).name == "codes.tsv"
    Path(out).write_text(data)
elif name == "evaluate":
    assert [Path(f).stem.removeprefix("smoke_") for f in sys.argv[1:5]] == [
        "student", "surface", "human", "no_walk"]
    print("id\tstudent\tsurface\thuman\tno_walk\tv6\tnearest")
    for r in Path(sys.argv[5]).read_text().splitlines():
        print(r.split("\t")[0] + "\ta\tb\tc\ta\t-\t-")
elif name == "score.py":
    assert len(arg("--pred").read_text().splitlines()) == 3
    arg("--out").write_text('{"ok": true}')
else:
    raise ValueError(name)
'''


class Offline(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(directory.cleanup)
        self.root = root = Path(directory.name)
        shutil.copy(Path(__file__).with_name("run.py"), root / "run.py")
        for f in ["world", "evaluate", "teacher.py", "dataset.py", "score.py"]:
            p = root / f
            p.write_text("#!" + sys.executable + "\n" + STUB)
            p.chmod(0o700)
        for path in ["base", "train", "dev"]:
            (root / path).write_text(path)
        (root / "model").mkdir()
        self.out = root / "runs/test"

    def job(self, *args, code=0):
        cmd = [sys.executable, "run.py", "--out", "runs/test", "--model", "model",
               "--train", "train", "--dev", "dev", "--world", "./world",
               "--eval", "./evaluate", "--base", "base", "--count", "8", "--smoke-rows", "4"]
        p = subprocess.run(cmd + list(args), cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        return json.loads((self.out / "run.json").read_text())

    def test_resume(self):
        self.assertEqual(self.job("--smoke-only")["status"], "smoke_complete")
        self.assertFalse((self.out / "metrics.json").exists())
        state = self.job()
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["teacher"]["unusable"], 2)
        self.assertIn("no_walk", state["completed"])
        self.assertIn("smoke_no_walk", state["completed"])
        self.assertEqual(state["forecast"]["teacher_ms"], 2000)
        self.assertEqual(state["completed"], self.job()["completed"])
        (self.root / "base").write_text("other")
        self.assertEqual(self.job(code=1)["status"], "complete")
        (self.root / "base").write_text("base")
        (self.out / "student.csw").write_text("tampered")
        self.assertEqual(self.job(code=1)["status"], "failed")

    def test_forecast_prevents_launch(self):
        state = self.job("--seconds", "120", code=2)
        self.assertEqual(state["status"], "over_budget")
        self.assertNotIn("teacher", state["completed"])

    def test_deadline_prevents_launch(self):
        state = self.job("--seconds", "1", code=1)
        self.assertEqual(state["status"], "timeout")
        self.assertFalse(state["completed"])


if __name__ == "__main__":
    unittest.main()
