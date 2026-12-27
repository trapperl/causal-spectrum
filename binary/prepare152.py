"""Experiment 152. Test repair on old material before drawing any new test cards."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import shutil
import subprocess
from time import perf_counter

import numpy as np
import PIL

from binary import audit152, judge146, metrics152, prepare151, repair152, session151
from binary.strokes146 import ANIMALS


def settings(smoke=False):
    c = prepare151.settings(smoke)
    del c["human"]
    c.update(development=[1000, 1040], seed=152501 if smoke else 151001,
             training_damage=152600 if smoke else 152100,
             development_damage=152700 if smoke else 152200,
             passes=2, rules=list(repair152.RULES))
    return c


def _load(folder, i, cfg):
    x = np.load(folder/f"{ANIMALS[i]}.npy", mmap_mode="r", allow_pickle=False)
    if (x.dtype != np.uint8 or x.shape[1:] not in ((784,), (28, 28))
            or len(x) < max(cfg[key][1] for key in ("development", "train", "unused", "judge"))):
        raise ValueError(f"Invalid data for {ANIMALS[i]}")
    return x, np.random.default_rng(i).permutation(len(x))


def _read(x, ids):
    return (x[ids].reshape(-1, 28, 28) >= 100).astype(np.uint8)


def training(folder, cfg):
    """Load only the training and development slices. Preserve 151's fitting order."""
    a, b = cfg["train"]
    c, d = cfg["development"]
    ordered = np.empty((10, b-a, 28, 28), np.uint8)
    targets = np.empty((10, d-c, 28, 28), np.uint8)
    for i in range(10):
        x, ids = _load(folder, i, cfg)
        ordered[i] = _read(x, np.sort(ids[a:b]))
        targets[i] = _read(x, ids[c:d])
    return ordered, targets


def banks(folder, cfg):
    """The two training halves for the audit use permutation order, not fit order."""
    a, b = cfg["train"]
    c, d = cfg["unused"]
    train = np.empty((10, b-a, 28, 28), np.uint8)
    unused = np.empty((10, d-c, 28, 28), np.uint8)
    for i in range(10):
        x, ids = _load(folder, i, cfg)
        train[i] = _read(x, ids[a:b])
        unused[i] = _read(x, ids[c:d])
    return train, unused


def nearest_styles(damaged, counts, ink):
    """Infer each example's style once. No clean target is available here."""
    if (damaged.ndim != 4 or damaged.shape[0] != 10 or damaged.shape[2:] != (28, 28)
            or counts.ndim != 2 or counts.shape[0] != 10 or ink.shape != (*counts.shape, 28, 28)):
        raise ValueError("Incompatible prototype shapes")
    styles = np.empty(damaged.shape[:2], dtype=np.int64)
    for i, batch in enumerate(damaged):
        ids = np.flatnonzero(counts[i] > 0)
        if not len(ids):
            raise ValueError("No populated style")
        n = counts[i, ids].astype(np.int64)
        # Sum rational squared distances as integers before division. Stable
        # first minimum among ascending populated IDs gives the required tie rule.
        diff = batch[:, None] * n[None, :, None, None] - ink[i, ids][None]
        squared = (diff*diff).sum(axis=(2, 3)) / (n*n)
        styles[i] = ids[np.argmin(squared, axis=1)]
    return styles


def replay(memory, attempts, seed):
    """Recover style IDs by independently replaying the original random stream."""
    import torch
    from binary.picture_memory import NEAR

    if NEAR[:8] != repair152.OFFSETS["earlier"][:8]:
        raise RuntimeError("Earlier neighborhood drifted")
    dev, size = memory.device, memory.size
    kinds = torch.arange(10, device=dev).repeat_interleave(attempts)
    original = memory.draw(kinds, seed=seed, firm=1.4)
    g = torch.Generator(device=dev).manual_seed(seed)
    weights = memory.often.reshape(10, memory.styles)[kinds].float()
    style = torch.multinomial(weights, 1, generator=g)[:, 0]
    unit = kinds*memory.styles+style
    pad = torch.zeros((len(kinds), size+3, size+6), device=dev, dtype=torch.int32)
    places = torch.arange(size*size, device=dev).reshape(size, size)
    for r in range(size):
        for c in range(size):
            code = sum(pad[:, r+3+y, c+3+x] << b for b, (y, x) in enumerate(NEAR))
            p = torch.sigmoid(torch.logit(memory.chance(unit, places[r, c], code))*1.4)
            pad[:, r+3, c+3] = torch.rand(len(kinds), generator=g, device=dev) < p
    if not torch.equal(original, pad[:, 3:, 3:-3]):
        raise RuntimeError("Original generator replay mismatch")
    return (original.to(torch.uint8).cpu().numpy().reshape(10, attempts, size, size),
            style.cpu().numpy().reshape(10, attempts))


class Generator:
    """One frozen model, including training assignment and zero-context ink counts."""

    def __init__(self, ordered, nstyles):
        import torch
        from binary.picture_memory import Memory
        if not torch.cuda.is_available():
            raise RuntimeError("Preparation requires the CUDA picture environment")
        self.version = str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            x = torch.from_numpy(ordered.reshape(-1, 28, 28)).to("cuda")
            y = torch.arange(10, device="cuda").repeat_interleave(ordered.shape[1])
            m = Memory(10, nstyles).learn(x, y)
            self.styles = m.style.cpu().numpy().reshape(10, -1)
            self.counts = m.often.cpu().numpy().reshape(10, nstyles)
            self.ink = m.ink[0].cpu().numpy().reshape(10, nstyles, 28, 28)
            self.memory = m
        self._check_peak()

    def _check_peak(self):
        import torch
        self.peak = int(torch.cuda.max_memory_allocated())
        if self.peak > 20*2**30:
            raise RuntimeError("GPU limit exceeded")

    def draw(self, attempts, seed):
        import torch
        with torch.no_grad():
            drafts, ids = replay(self.memory, attempts, seed)
        self._check_peak()
        return drafts, ids

    def release(self):
        import torch
        self.memory = None
        torch.cuda.empty_cache()


def _frozen(tables):
    # The manifest itself contains digests of all 40 individual count tables.
    return sha256((tables/"counts.npz").read_bytes()).hexdigest()


def _revise(tables, digest, pages, ids):
    if _frozen(tables) != digest:
        raise ValueError("Count manifest changed")
    pages.setflags(write=False)
    ids.setflags(write=False)
    return repair152.apply(tables, pages, ids)


def development(out, cfg, model, clean, digest):
    """Only old drafts and damaged development sketches enter this stage."""
    drafts, sampled = model.draw(cfg["attempts"], cfg["seed"])
    damaged = np.stack([repair152.damage(x, cfg["development_damage"]+i)
                        for i, x in enumerate(clean)])
    inferred = nearest_styles(damaged, model.counts, model.ink)
    pages = np.concatenate([drafts, damaged], axis=1)
    styles = np.concatenate([sampled, inferred], axis=1)
    revisions = _revise(out/"tables", digest, pages, styles)
    old, fixed = np.split(revisions, [cfg["attempts"]], axis=3)
    result = metrics152.development(drafts, old, clean, damaged, fixed)
    np.savez(out/"development-local.npz", drafts=drafts, repaired=old, damaged=damaged, fixed=fixed)
    session151._save(out/"development.json", result)
    return result


def prepare_deck(folder, out, cfg, model, digest, check):
    """Read the saved gate again and verify full counts before drawing or judging."""
    from binary import session152
    gate = session151._read(out/"development.json")
    if (cfg != settings(False) or gate != check or not metrics152.validate_gate(gate)
            or _frozen(out/"tables") != digest):
        raise ValueError("Fresh generation requires both saved full checks and frozen counts")
    key = session152.plan(80)
    drafts, styles = model.draw(80, 152001)
    model.release()
    repaired = _revise(out/"tables", digest, drafts, styles)
    np.savez(out/"fresh-local.npz", drafts=drafts, repaired=repaired)
    train, unused = banks(folder, cfg)
    features = audit152.extract(drafts, repaired, train, unused, judge146.make_judge(folder))
    details = dict(settings=cfg, final_seed=152001, final_replay=True,
                   diagnostics=metrics152.inspect_drafts(drafts, repaired))
    session152.create(out/"session", key, drafts, repaired, features, details)
    if session152.Session(out/"session").state()["completed"] != 0:
        raise RuntimeError("Unexpected nonempty session")


def run(folder, out, smoke=False):
    """One preparation. A failed scientific check is a completed result."""
    start = perf_counter()
    cfg = settings(smoke)
    if repair152.RULES != audit152.FINAL[1:] or repair152.RULES != metrics152.RULES:
        raise RuntimeError("Rule order drifted")
    if out.exists():
        raise FileExistsError("Refusing to replace any prior study")
    out.mkdir(mode=0o700, parents=True)
    if not smoke and shutil.disk_usage(out).free < 8*2**30:
        raise RuntimeError("Insufficient local disk space")
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    revision = git.stdout.strip() if not git.returncode else None
    ordered, clean = training(folder, cfg)
    model = Generator(ordered, cfg["styles"])
    try:
        tables = out/"tables"
        repair152.fit(tables, ordered, model.styles, cfg["styles"], cfg["training_damage"])
        del ordered
        digest = _frozen(tables)
        check = development(out, cfg, model, clean, digest)
        elapsed = round(perf_counter()-start, 3)
        status = "smoke" if smoke else "stopped"
        if not smoke and check["passed"]:
            prepare_deck(folder, out, cfg, model, digest, check)
            status = "ready"
    finally:
        model.release()

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak > 16*2**20:
        raise RuntimeError("Host limit exceeded")
    receipt = dict(revision=revision, status=status, settings=cfg, replay=True,
                   activity_passed=check["activity_passed"], recovery_passed=check["recovery_passed"],
                   cards=140 if status == "ready" else 0,
                   final_seed_used=152001 if status == "ready" else None,
                   python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                   torch=model.version, peak_cuda_bytes=model.peak, peak_rss_kib_linux=peak,
                   development_seconds=elapsed, seconds=round(perf_counter()-start, 3))
    session151._save(out/"receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.out, args.smoke), allow_nan=False))
