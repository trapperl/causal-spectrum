"""Completed drawings across disjoint 128-example pools. Run on CPU only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

import numpy as np
import PIL

from binary import audit150, bands150, judge146, score150, sheet150
from binary import strokes146 as s


MODES = bands150.MODES


def settings(smoke):
    return dict(sets=2 if smoke else 16, draws=6 if smoke else 80, seed_base=150500 if smoke else 150000,
                split=[1400, 1656, 1912] if smoke else [78148, 80196, 82244],
                judge_rows=[1040, 1072] if smoke else [71656, 75752], neighbors=judge146.K,
                modes=list(MODES), band_rows=bands150.BAND, pool=bands150.POOL,
                selected=bands150.KEEP, tie_seed_offset=1000, shift=64)


def load(folder, smoke):
    """Training and unused rows come after all previous evaluation rows in full."""
    config = settings(smoke)
    first, mid, end = config["split"]
    if not end-mid == mid-first == 128*config["sets"]:
        raise RuntimeError("invalid split")
    data = []
    for i, animal in enumerate(s.ANIMALS):
        a = np.load(Path(folder)/f"{animal}.npy", mmap_mode="r", allow_pickle=False)
        if (a.dtype != np.uint8 or a.shape[1:] not in ((784,), (28, 28))
                or len(a) < max(end, config["judge_rows"][1])):
            raise ValueError(f"invalid input for {animal}")
        idx = np.random.default_rng(i).permutation(len(a))[first:end]
        data.append((a[idx].reshape(2, config["sets"], 128, 28, 28) >= 100).astype(np.uint8))
    return np.stack(data, axis=2)


def generate(train, config):
    """All paths finish before judging. Retain only aggregate map activity."""
    shape = (config["sets"], len(s.ANIMALS), len(MODES), config["draws"], 28, 28)
    pages = np.empty(shape, np.uint8)
    activity = {name: {} for name in MODES}
    donor = np.zeros((2, s.CODES), np.int64)
    for j, i in np.ndindex(shape[:2]):
        seed = config["seed_base"]+10*j+i
        rng = np.random.default_rng(seed)
        u = rng.integers(s.SCALE, size=shape[3:], dtype=np.int64)
        ranks = bands150.tie_ranks(seed+config["tie_seed_offset"], len(u))
        images, history = bands150.draw(train[j, i], u, ranks)
        for arm, count in ((0, 128), (2, 8)):
            ref = s.draw(train[j, i, :count], donor, u)[s.MODES.index("local")]
            if not np.array_equal(ref, images[arm]):
                raise RuntimeError(f"146 local mismatch at set {j}, animal {i}, size {count}")
        pages[j, i] = images
        for name, row in bands150.activity(images, history).items():
            counts = activity[name]
            for field, count in row.items():
                counts[field] = counts.get(field, 0)+int(count)
    return pages, activity


def evaluate(pages, train, unused, judge):
    """Paired recognition with a fixed denominator even after near-copy penalties."""
    labels = judge.predict(pages.reshape(-1, 28, 28)).reshape(pages.shape[:4])
    hits = labels == np.arange(len(s.ANIMALS))[None, :, None, None]
    flags = np.empty_like(hits)
    totals = []
    for j, i in np.ndindex(pages.shape[:2]):
        flags[j, i], row = audit150.measure(pages[j, i], train[j, i], unused[j, i])
        totals.append(row)
    audit = audit150.combine(totals)
    scores = score150.summarize(hits, flags)
    rejected = {}
    for k, name in enumerate(MODES):
        rejected[name] = int((labels[:, :, k] < 0).sum())
        if (audit[name]["attempts"] != scores["attempts_per_method"]
                or audit[name]["train_50"] != scores["flagged"][name]
                or scores["raw"]["right"][name] - scores["flagged_hits"][name]
                != scores["clean"]["right"][name]):
            raise RuntimeError("audit and recognition totals disagree")
    return scores, audit, rejected


def verdict(scores):
    if scores["sets"] != 16 or scores["attempts_per_method"] != 12800:
        raise ValueError("incomplete evaluation")
    return all(scores[which]["gains"][arm]["supported"]
               for which in ("raw", "clean") for arm in MODES[:-1])


def run(folder, out, smoke=False):
    start = perf_counter()
    if not MODES == audit150.MODES == score150.MODES == sheet150.METHODS:
        raise RuntimeError("method order mismatch")
    config = settings(smoke)
    train, unused = load(folder, smoke)
    pages, activity = generate(train, config)
    generated = perf_counter()
    scores, audit, rejected = evaluate(pages, train, unused, judge146.make_judge(folder, smoke))
    sheet150.render(out/"drawings.png", pages[0, :, :, :2],
                    scores["raw"]["right"], scores["attempts_per_method"])
    decision = "development" if smoke else ("supported" if verdict(scores) else "inconclusive")
    return dict(smoke=smoke, settings=config, decision=decision, local_replay=True,
                scores=scores, audit=audit, rejected=rejected, activity=activity,
                digest=sha256(pages).hexdigest(), python=platform.python_version(),
                numpy=np.__version__, pillow=PIL.__version__,
                peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                generation_seconds=round(generated-start, 3), seconds=round(perf_counter()-start, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    result = run(args.folder, args.out, args.smoke)
    result["revision"] = git.stdout.strip() if git.returncode == 0 else None
    (args.out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["decision"], json.dumps(result["scores"]["raw"]["right"]))


if __name__ == "__main__":
    main()
