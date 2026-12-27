"""Build a private blind session from the original 100-style picture memory."""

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

from binary import audit151, judge146, session151, stats151, strokes146, styles151


def settings(smoke=False):
    return dict(smoke=smoke, train=[1400, 1912] if smoke else [1400, 71400],
                human=[1000, 1003] if smoke else [82244, 82247],
                unused=[1912, 2168] if smoke else [82247, 117247],
                judge=[1040, 1072] if smoke else [71656, 75752],
                styles=8 if smoke else 100, attempts=8 if smoke else 80,
                seed=151501 if smoke else 151001, firm=1.4, sort_seed=0,
                rounds=12, ink_threshold=100, neighbors=judge146.K)


def datasets(folder, config):
    """Keep the permutation halves for overlap and sort indices only for fitting."""
    spans = [config[name] for name in ("train", "unused", "human", "judge")]
    if any(a < 0 or b <= a for a, b in spans) or any(
            max(a, c) < min(b, d) for i, (a, b) in enumerate(spans) for c, d in spans[:i]):
        raise ValueError("invalid or overlapping rows")
    (a, b), (c, d), (e, f), (_, last) = spans
    if b-a != 2*(d-c) or f-e != 3:
        raise ValueError("incorrect bank sizes")
    train = np.empty((10, b-a, 28, 28), np.uint8)
    sorted_train = np.empty_like(train)
    humans = np.empty((10, 3, 28, 28), np.uint8)
    unused = np.empty((10, d-c, 28, 28), np.uint8)
    for i, animal in enumerate(strokes146.ANIMALS):
        x = np.load(folder/f"{animal}.npy", mmap_mode="r", allow_pickle=False)
        if (x.dtype != np.uint8 or x.shape[1:] not in ((784,), (28, 28))
                or len(x) < max(b, d, f, last)):
            raise ValueError(f"wrong dimensions for {animal}")
        r = np.random.default_rng(i).permutation(len(x))
        for target, lo, hi in ((train, a, b), (unused, c, d), (humans, e, f)):
            target[i] = x[r[lo:hi]].reshape(-1, 28, 28) >= config["ink_threshold"]
        sorted_train[i] = train[i, np.argsort(r[a:b])]
    return train, sorted_train, humans, unused


def fit_and_draw(sorted_train, config):
    import torch
    from binary.picture_memory import Memory

    if not torch.cuda.is_available():
        raise RuntimeError("151 preparation requires the picture GPU environment")
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        x = torch.from_numpy(sorted_train.reshape(-1, 28, 28)).to("cuda")
        y = torch.arange(10, device="cuda").repeat_interleave(sorted_train.shape[1])
        m = Memory(10, config["styles"]).learn(x, y)
        del x, y
        kinds = torch.arange(10, device="cuda").repeat_interleave(config["attempts"])
        images, checks = styles151.draw(m, kinds, seed=config["seed"], firm=config["firm"])
        checks.update(torch=str(torch.__version__), peak_cuda_bytes=int(torch.cuda.max_memory_allocated()))
        if checks["peak_cuda_bytes"] > 20*2**30:
            raise RuntimeError("GPU limit exceeded")
        del m
    torch.cuda.empty_cache()
    return images.reshape(3, 10, config["attempts"], 28, 28), checks


def run(folder, out, smoke=False):
    if out.exists():
        raise FileExistsError("Session already exists. Do not overwrite it.")
    if stats151.ANIMALS != strokes146.ANIMALS or styles151.MODES != audit151.MODES:
        raise RuntimeError("class or arm order mismatch")
    start = perf_counter()
    config = settings(smoke)
    key = session151.plan(config["attempts"])
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    train, ordered, humans, unused = datasets(folder, config)
    images, checks = fit_and_draw(ordered, config)
    del ordered
    generated = perf_counter()
    judge = judge146.make_judge(folder, smoke)
    features = audit151.extract(images, humans, train, unused, judge)
    metadata = dict(revision=git.stdout.strip() if git.returncode == 0 else None,
                    settings=config, checks=checks, python=platform.python_version(),
                    numpy=np.__version__, pillow=PIL.__version__,
                    image_digest=sha256(images.tobytes()).hexdigest(),
                    generation_seconds=round(generated-start, 3),
                    seconds=round(perf_counter()-start, 3),
                    peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    session151.create(out, key, images, humans, features, metadata)
    if session151.Session(out).state()["completed"] != 0:
        raise RuntimeError("unexpected nonempty session")
    # Nothing that reveals a class, order, source or score in the prep receipt.
    receipt = dict(smoke=smoke, revision=metadata["revision"], cards=100,
                   replay=checks["local_replay"], zero_mix=checks["zero_mix_replay"],
                   first_band=checks["first_band_match"], peak_cuda_bytes=checks["peak_cuda_bytes"],
                   peak_rss_kib_linux=metadata["peak_rss_kib_linux"], seconds=metadata["seconds"],
                   python=metadata["python"], torch=checks["torch"], numpy=metadata["numpy"],
                   pillow=metadata["pillow"])
    session151._save(out/"ready.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.out, args.smoke)))
