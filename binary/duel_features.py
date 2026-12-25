"""One token per candidate prefix. Inputs are shared, sampled continuations."""
import numpy as np


def tokens(outcomes, goal, remaining):
    """Summaries of the 64 candidate futures. No seed or demonstration needed."""
    # [576 cells, candidates] uint64, one bit per sampled continuation.
    hits = np.bitwise_count(outcomes.T).astype(np.float32)
    wrong = np.where(goal.ravel(), 64-hits, hits)
    err = ((hits - 64*goal.ravel())/64).reshape(-1, 24, 24).astype('f')
    miss = wrong/64
    parts = [miss.mean(1), (miss**2).mean(1), (miss**4).mean(1),
             (-np.log(1.01-miss)).mean(1), (miss*goal.ravel()).mean(1)]
    for threshold in (1, 8, 16, 32, 48, 56, 62, 64):
        parts.append((wrong >= threshold).mean(1))
    for _ in range(3):
        err = .5*err + .125*sum(np.roll(err, d, axis=a) for a in (1, 2) for d in (-1, 1))
        parts.extend((np.abs(err).mean((1, 2)), (err**2).mean((1, 2)),
                      (err**4).mean((1, 2)), np.abs(err).max((1, 2))))
    mask = np.where(goal.reshape(-1,1), ~outcomes, outcomes)
    bits = np.ascontiguousarray(mask, dtype='<u8').view('u1')
    distances = np.unpackbits(bits, axis=1, bitorder='little').sum(0, dtype=np.uint16)
    distances = distances.reshape(-1, 64).astype('f') / 576
    parts.extend([distances.min(1), distances.std(1), distances.max(1),
                  np.partition(distances, 3, axis=1)[:, 3]])
    x = np.array(parts, dtype='f').T
    # Relative evidence within this specific frontier, plus absolute context.
    z = (x-x.mean(0))/(x.std(0)+1e-5)
    context = np.column_stack((np.full(len(z), remaining/32), x[:,0]*4, x[:,2]*8))
    return np.column_stack((z, context)).astype('f')
