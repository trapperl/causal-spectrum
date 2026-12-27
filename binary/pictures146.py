"""Experiment 146. Run from the checkout root with python -m binary.pictures146.

Without --folder use only the public rabbit fixture. A full study requires
the owner's existing Quick, Draw! data and original GPU picture environment.
The new transfer study in strokes146 runs on CPU with integer probabilities.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

import numpy as np

from binary import counts146 as counts, draw146, strokes146 as strokes


def host(a):
    return a if isinstance(a, np.ndarray) else a.detach().cpu().numpy()


def byte_digest(a):
    return sha256(np.ascontiguousarray(host(a)).tobytes()).hexdigest()


def archive(out, parts, get, restore=None):
    """get(label, first, count, bits) returns priors, seen and inked arrays.

    Check both formats against the original before overwriting each level
    with the verified dictionary reconstruction. Never need a second model.
    """
    start = perf_counter()
    formats = ("sparse", "shared")
    stats = {key: dict(bytes=0, uncompressed=0, entries=0) for key in formats}
    dense = occupied = leaves = priors = 0
    with ExitStack() as stack:
        files = {key: stack.enter_context((out/f"{key}.cs14").open("xb")) for key in formats}
        for label, first, number in parts:
            often, seen, ink = get(label, first, number, 10)
            priors += often.nbytes
            for key, payload, record in counts.encode(seen, ink, often, label, first):
                files[key].write(payload)
                for field in stats[key]:
                    stats[key][field] += record[field]
            leaves += record["leaves"]
    encoded = perf_counter()
    with ExitStack() as stack:
        files = {key: stack.enter_context((out/f"{key}.cs14").open("rb")) for key in formats}
        for label, first, number in parts:
            frequent, seen, ink = get(label, first, number, 10)
            for key, f in files.items():
                la, fi, often, n, k = counts.decode(f)
                if ((la, fi) != (label, first) or not np.array_equal(frequent, often)
                        or not np.array_equal(n, seen) or not np.array_equal(k, ink)):
                    raise ValueError(f"{key} leaf count mismatch")
            # Both decoders returned exactly the same leaves.
            for bits, a, b in counts.levels(n, k):
                if bits != 10:
                    _, seen, ink = get(label, first, number, bits)
                    if not np.array_equal(a, seen) or not np.array_equal(b, ink):
                        raise ValueError(f"incorrect marginal at {bits} bits")
                dense += seen.nbytes + ink.nbytes
                occupied += int(np.count_nonzero(seen))
                if restore:
                    restore(label, first, number, bits, often, a, b)
        for key, f in files.items():
            if counts.decode(f) is not None or f.tell() != stats[key]["bytes"]:
                raise ValueError("extra block or byte count mismatch")
    return dict(dense_count_bytes=dense, original_prior_bytes=priors, occupied=occupied,
                leaves=leaves, blocks=len(parts), **stats, equal_counts=True,
                encode_seconds=round(encoded-start, 3), verify_seconds=round(perf_counter()-encoded, 3))


def rabbits(out):
    """A recount of generated drawings. No original training examples here."""
    path = Path(__file__).resolve().parents[1]/"results/pictures/rabbit-attempts.json"
    data = json.loads(path.read_text())["attempts"]
    a = np.array([np.frombuffer(bytes.fromhex(row["dots"]), np.uint8) for row in data])
    x = np.unpackbits(a, axis=1).reshape(-1, 28, 28)
    if len(x) != 80 or not np.array_equal(x.sum((1, 2)), [row["ink"] for row in data]):
        raise ValueError("broken rabbit fixture")
    style = np.array([row["style"] for row in data])
    codes = strokes.contexts(x).reshape(len(x), -1)
    parts = [(0, i, 10) for i in range(0, 100, 10)]

    def get(label, first, number, bits):
        pick = (style >= first) & (style < first+number)
        ids = style[pick]-first
        shape = (number*784, 1 << bits)
        obs = (ids[:, None]*784+np.arange(784), codes[pick] % (1 << bits))
        n, k = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
        np.add.at(n, obs, 1)
        np.add.at(k, obs, x.reshape(len(x), -1)[pick])
        return np.bincount(ids, minlength=number), n, k

    return dict(generated_drawings=len(x), occupied_styles=len(np.unique(style)),
                storage=archive(out, parts, get))


def legacy(folder, out, smoke):
    """CUDA reference only. All table encoding and reconstruction is integer CPU."""
    import torch
    from binary.picture_memory import Memory, NEAR, LEVELS, contexts
    if tuple(NEAR) != tuple(strokes.NEAR) or tuple(LEVELS) != counts.LEVELS:
        raise ValueError("picture representation changed")
    per, test, styles = (128, 8, 4) if smoke else (70000, 1000, 100)
    train, held = [], []
    for i, name in enumerate(strokes.ANIMALS):
        source = np.load(folder/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        r = np.random.default_rng(i).permutation(len(source))
        select = lambda rows: (source[np.sort(rows)] >= 100).astype(np.uint8).reshape(-1, 28, 28)
        train.append(select(r[1400:1400+per]))
        held.append(select(r[1000:1000+test] if smoke else r[:test]))
    t = torch.arange(len(train), device="cuda")
    x = torch.as_tensor(np.concatenate(train), device="cuda")
    tx = torch.as_tensor(np.concatenate(held), device="cuda")
    if not np.array_equal(strokes.contexts(held[0][:8]), host(contexts(tx[:8]))):
        raise ValueError("CPU/GPU context mismatch")
    del train, held
    start = perf_counter()
    m = Memory(len(t), styles).learn(x, t.repeat_interleave(per))
    if tuple(m.trust) != tuple(strokes.TRUST):
        raise ValueError("unsupported smoothing")
    torch.cuda.synchronize()
    fit = perf_counter()-start
    del x
    draws = 8 if smoke else 80
    moves = ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0))

    def check():
        samples = m.draw(t.repeat_interleave(draws), seed=5, firm=1.4)
        read = [m.read(torch.roll(tx, move, (1, 2)), 1000) for move in moves]
        guess = torch.stack(read).max(0).values.argmax(1)
        if not all(bool(torch.isfinite(v).all()) for v in read):
            raise ValueError("nonfinite prediction")
        return dict(right=int((guess == t.repeat_interleave(test)).sum()), tested=len(tx),
                    samples=len(samples), drawing_digest=byte_digest(samples),
                    scores=[byte_digest(row) for row in read])

    before = check()
    parts = [(i, j, min(styles-j, 10)) for i in range(len(t)) for j in range(0, styles, 10)]

    def views(label, first, number, bits):
        idx = label*styles+first
        sl = slice(idx, idx+number)
        def view(arr):
            return arr[LEVELS.index(bits)].view(m.units, 784, -1)[sl].reshape(number*784, 1 << bits)
        return m.often[sl], view(m.all), view(m.ink)

    def get(*args):
        return tuple(host(a) for a in views(*args))

    def restore(label, first, number, bits, often, n, k):
        freq, seen, ink = views(label, first, number, bits)
        for target, a in ((seen, n), (ink, k)):
            target.copy_(torch.from_numpy(a))
        if bits == 10:
            freq.copy_(torch.from_numpy(often.astype(np.int64)))

    storage = archive(out, parts, get, restore)
    if check() != before:
        raise ValueError("changed logits or seeded draws")
    return dict(torch=str(torch.__version__), fit_seconds=round(fit, 3), styles=styles, training=len(t)*per,
                storage=storage, cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                packed_input_and_style_payload=len(t)*per*(98+1), verified=before)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    args.out.mkdir(exist_ok=False, parents=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    record = dict(revision=git.stdout.strip() if git.returncode == 0 else None,
                  python=platform.python_version(), numpy=np.__version__, smoke=args.smoke)
    if args.folder:
        record["transfer"] = strokes.run(args.folder, smoke=args.smoke)
        record["drawings"] = draw146.run(args.folder, args.out, smoke=args.smoke)
        gains = record["transfer"]["by_size"]["32"]["gains"]
        record["transfer"]["at_32"] = strokes.decision(gains, "bits_saved")
        (args.out/"transfer.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        record["legacy"] = legacy(args.folder, args.out, args.smoke)
    else:
        record["public_recount"] = rabbits(args.out)
    record.update(seconds=round(perf_counter()-start, 3),
                  peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.out/"summary.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print(json.dumps(record.get("legacy", record.get("public_recount")), indent=2))


if __name__ == "__main__":
    main()
