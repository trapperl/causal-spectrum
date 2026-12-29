"""Local file formats shared by the isolated processes of 166."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "runs/165-reader"
JOB = OLD / "job"
TRAIN = OLD / "input/data/train-v2.0.json"
STUDENT = JOB / "student.csw"
PIN = "385b9bc4b2d2926afcf5578858747db8c501026b"
FOLDS = ("discover", "count", "calibrate", "fresh")
BLIND = ("fresh", "dev")
ARMS = ("decision", "impurity", "single", "no_views", "forest", "cutoff", "constant")
MODES = ("strict", "budgeted")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def pack(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(pack(value) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hashes(root, names):
    return {str(name): digest(root / name) for name in names}


def tsv(path, width):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = line.removesuffix("\n").split("\t")
            require(len(row) == width and all(row), "malformed record")
            yield row


def sufficient(stats):
    return (stats["articles"] >= 20 and stats["answerable"] >= 500
            and stats["unsupported"] >= 250 and stats["K"] >= 100)
