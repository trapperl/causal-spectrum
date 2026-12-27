"""Regenerate the paired drawings from 146. Keep all images in memory.

Full runs must reproduce the published fingerprints, individual class
scores and paired wins and losses before the caller can use the batches.
Smoke runs use only the development slices and never certify a replay.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from binary import draw146, judge146, strokes146 as strokes


SOURCE_REVISION = "35b3ac43cefe31bd78ca233bfae20e26195e406f"
SUMMARY = Path(__file__).resolve().parents[1]/"results/146-pictures/summary.json"


def _check(actual, expected, field):
    # JSON also distinguishes integer counts from booleans and decimals.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"146 replay mismatch at {field}")


def _reference():
    record = json.loads(SUMMARY.read_text(encoding="utf-8"))
    _check(record["revision"], SOURCE_REVISION, "source revision")
    _check(record["smoke"], False, "run type")
    settings = record["transfer"]
    for key, value in dict(train_start=1400, donors_per_other=1024, scale=strokes.SCALE,
                           permutation_seed=strokes.SHUFFLE).items():
        _check(settings[key], value, key)
    drawings = record["drawings"]
    for key, value in dict(seed_base=146200, neighbors=judge146.K, modes=list(strokes.MODES),
                           judge_indices=[71656, 75752]).items():
        _check(drawings[key], value, key)
    rows = drawings["by_size"]
    _check(sorted(rows), ["128", "32", "8"], "budgets")
    return rows


def _counts(hits):
    row = draw146._score(hits)
    gains = {key: {k: v[k] for k in ("gained", "lost", "net")}
             for key, v in row["gains"].items()}
    return dict(right=row["right"], gains=gains, attempts_per_method=row["attempts_per_method"])


def _check_counts(record, actual, label):
    for field in ("right", "attempts_per_method"):
        _check(record[field], actual[field], f"{label} {field}")
    _check(sorted(record["gains"]), sorted(actual["gains"]), f"{label} comparisons")
    for mode, values in actual["gains"].items():
        for key, count in values.items():
            _check(record["gains"][mode][key], count, f"{label} {mode} {key}")


def _verify(record, summary, hits, size):
    _check(record["digest"], summary["digest"], f"{size} digest")
    _check_counts(record, summary, str(size))
    _check(sorted(record["each"]), sorted(strokes.ANIMALS), f"{size} species")
    for name, outcomes in zip(strokes.ANIMALS, hits, strict=True):
        _check_counts(record["each"][name], _counts(outcomes), f"{size} {name}")


def replay(folder, smoke=False):
    """Return train, batches and hits by integer budget, and a JSON audit.

    Batch axes are animal, method, attempt, row, column. Hit arrays have
    the first three axes only. No recognition results enter the sampler.
    """
    reference = None if smoke else _reference()
    train, _, sizes, donors = strokes.load_split(folder, smoke)
    _check(len(train), len(strokes.ANIMALS), "animal count")
    _check(sizes, (8, 32) if smoke else (8, 32, 128), "training budgets")
    _check(donors, 32 if smoke else 1024, "donors")
    judge = judge146.make_judge(folder, smoke)
    n, seed = (6, 146100) if smoke else (80, 146200)
    pools = [strokes._counts(strokes.contexts(x[:donors]), x[:donors], strokes.CODES)
             for x in train]
    total = np.sum(pools, axis=0)
    batches, hits, rows = {}, {}, {}
    for size in sizes:
        batch = np.empty((len(strokes.ANIMALS), len(strokes.MODES), n, 28, 28), np.uint8)
        correct = np.empty(batch.shape[:3], bool)
        for i, (x, pool) in enumerate(zip(train, pools, strict=True)):
            rng = np.random.default_rng(seed+i)
            thresholds = rng.integers(strokes.SCALE, size=(n, 28, 28), dtype=np.int64)
            batch[i] = strokes.draw(x[:size], total-pool, thresholds)
            labels = judge.predict(batch[i].reshape(-1, 28, 28))
            correct[i] = labels.reshape(correct[i].shape) == i
        row = _counts(correct.swapaxes(0, 1))
        row["digest"] = sha256(batch).hexdigest()
        if reference is not None:
            _verify(reference[str(size)], row, correct, size)
        batches[size], hits[size], rows[str(size)] = batch, correct, row
    verification = dict(source_revision=SOURCE_REVISION, smoke=smoke, checked=not smoke,
                        by_size=rows)
    return train, batches, hits, verification
