"""Audit the 146 drawings for training-set resemblance without changing the learner.

Only totals and distributions leave this process. The output contains no
sketches, nearest-neighbor identities or individual similarity scores.
Run from the project root with python -m binary.copies147 --help.
"""

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

import numpy as np

from binary import replay147, tracer147
from binary.overlap147 import nearest, SCALE
from binary.strokes146 import ANIMALS, MODES, sign_p

BANKS = 8
DONOR_MODES = ("aligned", "shuffled")
CUTS = (40, 50, 60, 80, 90, 100)
NEAR = 50*SCALE//100


def ranges(smoke):
    return (1080, 1086, 1342, 1374) if smoke else (75752, 75832, 76856, 77880)


def controls(folder, smoke):
    """Use the same permutation as 146, strictly disjoint new reference sets."""
    a, b, c, d = ranges(smoke)
    humans, banks, donors = [], [], []
    for i, name in enumerate(ANIMALS):
        raw = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if raw.dtype != np.uint8 or raw.shape[1:] not in ((784,), (28, 28)) or len(raw) < d:
            raise ValueError(f"Incomplete sketch file for {name}")
        order = np.random.default_rng(i).permutation(len(raw))
        rows = raw[order[a:d]].reshape(-1, 28, 28) >= 100
        humans.append(rows[:b-a])
        banks.append(rows[b-a:c-a].reshape(BANKS, -1, 28, 28))
        donors.append(rows[c-a:])
    return humans, banks, donors


def measure(train, batches, control):
    """For each bank score the same queries in place and up to a one-dot shift.

    Target shape: species, method (human last), bank (train first), view, attempt.
    Donors use the same layout with two methods and one unused bank.
    """
    humans, banks, unused = control
    target, donor = {}, {}
    for size, batch in batches.items():
        n = batch.shape[2]
        target[size] = np.empty((len(train), len(MODES)+1, BANKS+1, 2, n), np.int32)
        donor[size] = np.empty((len(train), len(DONOR_MODES), 2, 2, n), np.int32)
        for i, x in enumerate(batch):
            questions = np.concatenate((*x, humans[i]))
            refs = [train[i][:size], *banks[i][:, :size]]
            for j, bank in enumerate(refs):
                if len(bank) != size:
                    raise ValueError("mismatched target reference size")
                values = np.stack(nearest(questions, bank))
                target[size][i, :, j] = values.reshape(2, -1, n).transpose(1, 0, 2)
            questions = np.concatenate([x[MODES.index(k)] for k in DONOR_MODES])
            for j, group in enumerate((train, unused)):
                bank = np.concatenate([y for label, y in enumerate(group) if label != i])
                if len(bank) != (len(train)-1)*len(train[i]):
                    raise ValueError("mismatched donor reference size")
                values = np.stack(nearest(questions, bank))
                donor[size][i, :, j] = values.reshape(2, -1, n).transpose(1, 0, 2)
    return target, donor


def _excess(values):
    """Exact numerator by animal. Avoid rounding ties in the sign test."""
    return (values[:, 0].sum(1, dtype=np.int64)*(values.shape[1]-1)
            - values[:, 1:].sum((1, 2), dtype=np.int64))


def _distribution(values):
    # values: animal x reference bank x attempts for a single alignment
    seen, fresh = values[:, 0], values[:, 1:]
    rates = {str(p): dict(train=int((seen >= p*SCALE//100).sum()),
                           unused=int((fresh >= p*SCALE//100).sum())) for p in CUTS}
    return dict(train_mean=float(seen.mean()/SCALE), unused_mean=float(fresh.mean()/SCALE),
                excess=float((seen.mean()-fresh.mean())/SCALE),
                train_max=float(seen.max()/SCALE), train_median=float(np.median(seen)/SCALE),
                train_n=seen.size, unused_n=fresh.size, at_least_percent=rates)


def _preference(values, human):
    differences = _excess(values) - _excess(human)
    den = (values.shape[1]-1)*values.shape[-1]*SCALE
    plus, minus = int((differences > 0).sum()), int((differences < 0).sum())
    p = sign_p(plus, minus)
    return dict(adjusted_mean=float(differences.mean()/den), positive=plus, negative=minus,
                sign_p=p, supported=bool(differences.sum() > 0 and plus > minus and p <= .05),
                by_animal={name: int(v)/den for name, v in zip(ANIMALS, differences, strict=True)})


def _recognition(hit, similarity):
    """Apply the same penalty to each method, first real, then unused banks."""
    out = {}
    for p in CUTS:
        flags = similarity >= p*SCALE//100
        flag = flags[:, 0]
        keep = int((~flag).sum())
        retained = int((hit & ~flag).sum())
        lost = int((hit & flag).sum())
        chance = (hit[:, None] & flags[:, 1:]).sum((0, 2))
        out[str(p)] = dict(flagged=int(flag.sum()), flagged_right=lost,
                           retained_right=retained, retained_n=keep,
                           rate_if_retained=retained/keep if keep else None,
                           unused_flagged_right=chance.tolist(),
                           chance_loss=float(chance.mean()),
                           excess_loss=lost-float(chance.mean()))
    return dict(attempts=hit.size, right=int(hit.sum()), by_cut=out)


def _paired(left, right, a, b):
    """Apply the target-bank rule symmetrically on matched attempts."""
    keep = (a[:, 0] < NEAR) & (b[:, 0] < NEAR)
    l = (left[:, None] & (a < NEAR)).sum((0, 2))
    r = (right[:, None] & (b < NEAR)).sum((0, 2))
    return dict(total=left.size, original_lead=int(left.sum()-right.sum()),
                symmetric_lead=int(l[0]-r[0]), unused_symmetric_lead=float((l[1:]-r[1:]).mean()),
                local_clean_minus_other_all=int(l[0]-right.sum()), neither_flagged=int(keep.sum()),
                only_local_right=int((left & ~right & keep).sum()),
                only_other_right=int((right & ~left & keep).sum()))


def summarize(target, donor, hits):
    by_size, clean = {}, {}
    for size, all_scores in target.items():
        human = all_scores[:, -1]
        row = dict(human=dict(fixed=_distribution(human[:, :, 0]),
                              shifted=_distribution(human[:, :, 1])))
        clean[size] = {}
        for j, label in enumerate(MODES):
            v, hit = all_scores[:, j], hits[size][:, j]
            fixed, shifted = v[:, :, 0], v[:, :, 1]
            method = dict(fixed=_distribution(fixed), shifted=_distribution(shifted),
                          preference=_preference(fixed, human[:, :, 0]),
                          shifted_preference=_preference(shifted, human[:, :, 1]),
                          target_recognition=_recognition(hit, shifted))
            if label in DONOR_MODES:
                other = donor[size][:, DONOR_MODES.index(label)]
                method["donor"] = dict(fixed=_distribution(other[:, :, 0]),
                                       shifted=_distribution(other[:, :, 1]))
                # Reuse the single unused donor bank for each matched unused target bank.
                combined = shifted.copy()
                combined[:, 0] = np.maximum(shifted[:, 0], other[:, 0, 1])
                combined[:, 1:] = np.maximum(shifted[:, 1:], other[:, 1:2, 1])
                method["all_sources_recognition"] = _recognition(hit, combined)
            method["each"] = {
                name: dict(train_mean=float(fixed[i, 0].mean()/SCALE),
                           unused_mean=float(fixed[i, 1:].mean()/SCALE),
                           target_flagged=int((shifted[i, 0] >= NEAR).sum()),
                           right=int(hit[i].sum()), retained_right=int((hit[i] & (shifted[i, 0] < NEAR)).sum()))
                for i, name in enumerate(ANIMALS)}
            clean[size][label] = shifted
            row[label] = method
        by_size[str(size)] = row

    def contrast(size, label):
        return _paired(hits[8][:, MODES.index("local")], hits[size][:, MODES.index(label)],
                       clean[8]["local"], clean[size][label])

    stress = {"local8_vs_aligned8": contrast(8, "aligned")}
    if 128 in hits:
        stress["local8_vs_local128"] = contrast(128, "local")
    return dict(by_size=by_size, stress=stress)


def run(folder, smoke=False):
    start = perf_counter()
    train, batches, hits, verification = replay147.replay(folder, smoke)
    replay_time = perf_counter()-start
    control = controls(folder, smoke)
    target, donor = measure(train, batches, control)
    tracer = tracer147.trace(folder, control[1], smoke=smoke)
    results = summarize(target, donor, hits)
    return dict(smoke=smoke, replay=verification, **results, control_boundaries=ranges(smoke),
                matched_banks=BANKS, scale=SCALE, threshold_percent=50,
                tracer=dict(fixed=_distribution(tracer[:, :, 0]), shifted=_distribution(tracer[:, :, 1]),
                            source_start=3016 if smoke else 3000, seed=147100 if smoke else 147300),
                primary="local 8 fixed overlap adjusted by fresh human queries",
                replay_seconds=round(replay_time, 3), seconds=round(perf_counter()-start, 3),
                peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    result = run(args.folder, args.smoke)
    result.update(revision=git.stdout.strip() if git.returncode == 0 else None,
                  python=platform.python_version(), numpy=np.__version__)
    (args.out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Smoke completed. Full verification is separate." if args.smoke else "Full replay verified.")
    print(json.dumps(result["by_size"]["8"]["local"]["preference"]))
    print(json.dumps(result["stress"]))


if __name__ == "__main__":
    main()
