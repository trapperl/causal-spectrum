"""Read-only verification of the final 165 artifacts. No teacher imports or calls."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from common import (ROOT, PIN, JOB, OLD, STUDENT, digest, hashes, read, require,
                    tsv, write)

OUTPUTS = {
    "prepare": ["data/" + name for name in
                ("train.tsv", "human.tsv", "dev.tsv", "dev.json", "dataset.json")],
    "teacher": ["teacher/teacher.json", "teacher/answers.tsv", "teacher/codes.tsv"],
    "student": ["student.csw"], "evaluate": ["predictions.tsv"], "score": ["metrics.json"]
}
INPUTS = {"base": "base.csw", "train": "input/data/train-v2.0.json",
          "dev": "input/data/dev-v2.0.json", "world": "bin/world", "eval": "bin/evaluate_distill"}
DATA = {"train": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
        "dev": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
        "base": "ca2c50853fb33754e17fd935306e31a758242d27dca0afd1a16a32ac761ed709"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_files():
    # Never execute the old binaries. The old build and instrumented build
    # are distinct inputs. The old manifest also binds all distill/*.py files.
    names = [*INPUTS.values(), "job/run.json"]
    names.extend("job/" + p for group in OUTPUTS.values() for p in group)
    for name in names:
        path = OLD / name
        require(path.resolve(strict=True) == path and path.is_file(), "invalid old artifact")
    actual = hashes(OLD, names)
    state = read(JOB / "run.json")
    cfg = state["config"]
    require(state["status"] == "complete" and cfg["commit"] == PIN and cfg["count"] == 32768,
            "wrong 165 run")
    sources = git("ls-tree", "-r", "--name-only", PIN, "binary/world/distill").decode().splitlines()
    scripts = {Path(p).name: p for p in sources
               if Path(p).parent == Path("binary/world/distill") and p.endswith(".py")}
    require(set(cfg["inputs"]) == set(INPUTS) | set(scripts), "input manifest mismatch")
    for name, path in scripts.items():
        expected = sha256(git("show", PIN + ":" + path)).hexdigest()
        require(cfg["inputs"][name] == expected == digest(ROOT / path), "165 source changed")
    for key, path in INPUTS.items():
        require(actual[path] == cfg["inputs"][key], "165 input changed")
    for key, value in DATA.items():
        require(cfg["inputs"][key] == value, "staged file mismatch")
    for stage, paths in OUTPUTS.items():
        require([actual["job/" + p] for p in paths] == state["completed"][stage]["sha256"],
                "165 output changed")
    require(read(JOB / "metrics.json") == read(ROOT / "results/165-reader/metrics.json"),
            "published metrics mismatch")
    teacher = read(JOB / "teacher/teacher.json")
    require(teacher["status"] == "complete" and teacher["rows"] == 32768
            and teacher["config"]["input_sha256"] == actual["job/data/train.tsv"]
            and teacher["config"]["code_sha256"] == cfg["inputs"]["teacher.py"]
            and all(teacher[k + "_sha256"] == actual[f"job/teacher/{k}.tsv"]
                    for k in ("answers", "codes")), "teacher files disagree")
    return actual


def replay(out):
    # This process alone sees the old prediction column. Return only a
    # digest, so a later instrumented pass can check the entire sequence.
    with (JOB / "data/dev.tsv").open("rb") as stream:
        got = subprocess.check_output([out / "bin/trace", "--verify", STUDENT], stdin=stream)
    cached = tsv(JOB / "predictions.tsv", 7)
    require(next(cached) == "id student surface human no_walk v6 nearest".split(), "bad header")
    expected = bytearray()
    keys = set()
    for (qid, _, _), (name, answer, *_) in zip(tsv(JOB / "data/dev.tsv", 3), cached, strict=True):
        require(qid == name and name not in keys, "bad 165 alignment")
        keys.add(name)
        expected.extend(f"{name}\t{answer}\n".encode())
    require(len(keys) == 11873 and got == expected, "old answer mismatch")
    return sha256(got).hexdigest()


def passage_hash(text):
    h = 2166136261
    for b in text.encode():
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h


def cross_tab():
    def table():
        return {k: dict(quote=0, blank=0, failure=0) for k in ("answerable", "unsupported")}

    full, gate = table(), table()
    for sample, human, teacher in zip(tsv(JOB / "data/train.tsv", 3),
                                      tsv(JOB / "data/human.tsv", 4),
                                      tsv(JOB / "teacher/answers.tsv", 4), strict=True):
        require(sample == human[:3] == teacher[:3], "165 training rows disagree")
        row = "unsupported" if human[3] == "-" else "answerable"
        col = {"!": "failure", "-": "blank"}.get(teacher[3], "quote")
        full[row][col] += 1
        if passage_hash(sample[1]) % 5 == 0:
            gate[row][col] += 1
    require([sum(r[k] for r in full.values()) for k in ("quote", "blank", "failure")]
            == [24189, 6743, 1836] and sum(full["unsupported"].values()) == 11161
            and sum(r["blank"] + r["quote"] for r in gate.values()) == 6234, "bad 165 totals")
    return dict(all=full, gate_before_exclusions=gate)


if __name__ == "__main__":
    action, dest = sys.argv[1:]
    out = Path(dest)
    if action == "verify":
        write(out / "legacy.json", verify_files())
    elif action == "replay":
        write(out / "replay.json", {"student_column": replay(out)})
    else:
        raise ValueError("bad operation")
