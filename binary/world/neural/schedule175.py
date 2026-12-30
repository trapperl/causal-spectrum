"""Training-only sampling and deterministic within-round source slots."""
import numpy as np

if __package__:
    from . import data175 as data, refresh
    from .guard import check
else:
    import data175 as data
    import refresh
    from guard import check


N = refresh.TRAIN
B = refresh.GROUP
GROUPS = N//B
WARM = 128
REPEATS = refresh.WINDOWS
WARM_SAMPLES = 8
STEPS = REPEATS*len(data.HORIZONS)
CALIBRATION = WARM//B * WARM_SAMPLES * len(data.HORIZONS)
SEED = 175


def sources(epoch, count):
    """Rotate each slot over its own disjoint list; no drift between folds.

    A fixed permutation avoids grouping by manifest order. Every recording
    is visited within ceil(count/N) rounds. If count is not a multiple of N,
    shorter lists cycle earlier. A round never repeats a recording.
    """
    check(type(epoch) is int and epoch >= 0 and type(count) is int and count >= N)
    order = np.random.default_rng([SEED, count]).permutation(count)
    slot = np.arange(N)
    size = 1 + (count-1-slot)//N
    return order[slot + (epoch % size)*N]


def calibration(tape):
    # Reserve training-only text samples for probes on sparsely captioned
    # corpora. No caption labels or artificial targets for AV-only sources.
    count = tape.train_count
    order = np.random.default_rng([SEED, count, 1]).permutation(count)
    selected = [int(i) for i in order if tape.captions[i]][:WARM//2]
    seen = set(selected)
    selected += [int(i) for i in order if i not in seen][:WARM-len(selected)]
    check(len(selected) == WARM)
    return selected


def batches(records, first, epoch, warm=False, batch=B):
    check(len(records) == B and first % B == 0 and batch in (8, 16, 32))
    stride = batch//B
    n = WARM_SAMPLES if warm else REPEATS
    for h in data.HORIZONS:
        rng = np.random.default_rng([SEED, int(warm), epoch, first, h])
        starts = np.stack([rng.choice(len(r[0])-data.PAST+1-h, n, replace=False)
                           for r in records])
        for j in range(0, n, stride):
            parts = [data.windows(r, start, np.full(stride, h))
                     for r, start in zip(records, starts[:, j:j+stride])]
            yield h, j, tuple(np.concatenate(column) for column in zip(*parts))


def steps(epoch, group, batch=B):
    check(batch in (8, 16, 32))
    return CALIBRATION + (epoch*GROUPS+group)*(STEPS//(batch//B))
