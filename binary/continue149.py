"""Seven-dot free continuations from the same held-out prefix, experiment 149."""

import numpy as np

from binary import strokes146 as s
from binary.translate149 import METHODS


LENGTH = 7
LATER = [(bit, -dx) for bit, (dy, dx) in enumerate(s.NEAR) if dy == 0]


def generate(model, codes, rows, starts, uniforms):
    """Replace every human dot at or after the start before it enters a query.

    Reading horizontally means only offsets on this row need substitution.
    All earlier rows and the prefix on this row are shared.
    """
    if (uniforms.shape != (len(starts), LENGTH) or np.any(starts % 28 > 28-LENGTH)
            or np.any(uniforms < 0) or np.any(uniforms >= s.SCALE)):
        raise ValueError("invalid thresholds or continuation crossing row boundary")
    out = np.empty((3, len(rows), LENGTH), np.uint8)
    active = np.zeros((3, LENGTH), np.int64)
    for t in range(LENGTH):
        place = starts+t
        query = np.broadcast_to(codes[rows, place], (3, len(rows))).astype(np.int64)
        for bit, offset in LATER:
            if t >= offset:
                query &= ~(1 << bit)
                query |= out[:, :, t-offset].astype(np.int64) << bit
        p, gate = model.step(place, query)
        if t == 0 and not gate.all():
            raise ValueError("ineligible continuation")
        active[:, t] = gate.sum(1)
        out[:, :, t] = p > uniforms[:, t]
    return out, active


def measure(model, codes, truth, eligible, seed):
    rows, starts = np.nonzero(eligible & (np.arange(784) % 28 <= 28-LENGTH))
    uniforms = np.random.default_rng(seed).integers(s.SCALE, size=(len(rows), LENGTH), dtype=np.int64)
    out, active = generate(model, codes, rows, starts, uniforms)
    answers = truth[rows[:, None], starts[:, None]+np.arange(LENGTH)]
    errors = out != answers
    each = {}
    for mode, e, used in zip(METHODS, errors, active, strict=True):
        each[mode] = dict(eligible_by_step=used.tolist(),
                          errors_by_step=e.sum(0).tolist(), exact_runs=int((~e.any(1)).sum()),
                          exact_ink_runs=int((~e.any(1) & answers.any(1)).sum()))
    return dict(starts=len(starts), ink_runs=int(answers.any(1).sum()), each=each)


def summarize(results):
    rows = list(results.values())
    summary = dict(starts=sum(x["starts"] for x in rows),
                   ink_runs=sum(x["ink_runs"] for x in rows), each={})
    for name in METHODS:
        records = [x["each"][name] for x in rows]
        counts = np.sum([v["errors_by_step"] for v in records], axis=0)
        active = np.sum([v["eligible_by_step"] for v in records], axis=0)
        summary["each"][name] = dict(eligible_by_step=active.tolist(), later_eligible=int(active[1:].sum()),
                                     errors_by_step=counts.tolist(), errors=int(counts.sum()),
                                     later_errors=int(counts[1:].sum()),
                                     exact_runs=sum(v["exact_runs"] for v in records),
                                     exact_ink_runs=sum(v["exact_ink_runs"] for v in records))
    for start in (0, 1):
        gains = {}
        for key in ("local", "coarse"):
            deltas = []
            for row in rows:
                if row["starts"]:
                    a, b = (sum(row["each"][k]["errors_by_step"][start:]) for k in (key, "exact"))
                    deltas.append((a-b)/((LENGTH-start)*row["starts"]))
            helped = sum(d > 0 for d in deltas)
            hurt = sum(d < 0 for d in deltas)
            gains[key] = dict(error_reduction=sum(deltas)/len(deltas) if deltas else None,
                              helped=helped, hurt=hurt, animals=len(deltas),
                              sign_p=s.sign_p(helped, hurt))
        summary["later_gains" if start else "gains"] = gains
    return summary
