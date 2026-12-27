"""Experiment 149. Does stroke evidence transfer to a new place on a page?"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import numpy as np
import PIL

from binary import continue149, draw149, remote149, replay148, score149
from binary import strokes146 as s
from binary.translate149 import Model


def queries(folder, smoke):
    """Apply the same per-species permutation and ink threshold as 146."""
    lo, hi = (1384, 1400) if smoke else (77892, 78148)
    for i, name in enumerate(s.ANIMALS):
        x = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if len(x) < hi or x.shape[1:] not in ((784,), (28, 28)) or x.dtype != np.uint8:
            raise ValueError(f"Invalid 149 input for {name}")
        order = np.random.default_rng(i).permutation(len(x))
        yield name, (x[order[lo:hi]].reshape(-1, 28, 28) >= 100).astype(np.uint8)


def summarize_deletions(rows):
    out = {}
    for key in ("all", "gate_off", "retained"):
        parts = [x[key] for x in rows.values() if x[key]["dots"]]
        out[key] = dict(animals=len(parts), dots=sum(x["dots"] for x in parts))
        for metric in ("bits_lost", "mean_absolute_shift"):
            out[key][metric] = sum(x[metric] for x in parts)/len(parts) if parts else None
    return out


def run(folder, out, smoke=False):
    start = perf_counter()
    # Verify the old batch before touching the new rows on the full pass.
    train, _, _, original = replay148.replay(folder, smoke)
    scores, endings, deletions, counts = {}, {}, {}, {}
    digest = sha256()
    seed = 149000 if smoke else 149200
    for i, (name, pages) in enumerate(queries(folder, smoke)):
        model = Model(train[i])
        codes = s.contexts(pages).reshape(len(pages), 784)
        truth = pages.reshape(len(pages), 784)
        predictions, gate, support, parent = model.forecast(codes)
        for mode in score149.METHODS:
            digest.update(predictions[mode].astype("<i8", copy=False).tobytes())
        digest.update(gate.tobytes())
        scores[name] = score149.measure(predictions, truth, gate, support)
        endings[name] = continue149.measure(model, codes, truth, gate, seed+i)
        deletions[name] = model.ablate(codes, truth, predictions, gate, parent)
        rows, sites = np.nonzero(gate)
        idx = (sites, codes[rows, sites])
        if (np.any(model.remote.near[idx]) or not remote149.FULL[sites].all()
                or np.any(model.remote.group_n[idx] <= support[gate])):
            raise RuntimeError("invalid translation geometry")
        def median(x):
            return float(np.median(x)) if len(x) else None
        counts[name] = dict(full_footprint=int(len(pages)*remote149.FULL.sum()),
                            with_probes=int(gate.any(axis=1).sum()),
                            median_exact=median(support[gate]),
                            median_group=median(model.remote.group_n[idx]),
                            patterns=len(np.unique(codes[gate])))
        del model

    summary = score149.summarize(scores)
    continuation = continue149.summarize(endings)
    omitted = summarize_deletions(deletions)
    if (summary["all"]["dots"] != 784*(160 if smoke else 2560)
            or summary["eligible"]["dots"] != omitted["all"]["dots"]
            or any(x["eligible_by_step"][0] != continuation["starts"]
                   for x in continuation["each"].values())):
        raise RuntimeError("inconsistent counts")
    drawings = draw149.run(folder, out, train, smoke)
    return dict(smoke=smoke, baseline=original, pillow=PIL.__version__,
                settings=dict(test_rows=[1384, 1400] if smoke else [77892, 78148],
                              train_rows=[1400, 1408], radius=6, weight=4,
                              continuation_seed_base=seed, modes=list(score149.METHODS)),
                prediction_digest=digest.hexdigest(), summary=summary, each=scores,
                coverage=counts, continuations=dict(**continuation, by_animal=endings),
                omission=dict(**omitted, by_animal=deletions), drawings=drawings,
                peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=round(perf_counter()-start, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    result = run(args.folder, args.out, args.smoke)
    result["revision"] = revision.stdout.strip() if revision.returncode == 0 else None
    (args.out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Development smoke" if args.smoke else "Verified replay and full evaluation")
    print(json.dumps(result["summary"]["eligible"]["bits_per_dot"]))
    print(json.dumps(result["drawings"]["right"]))


if __name__ == "__main__":
    main()
