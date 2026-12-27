"""Blind-independent diagnostics and the two development checks for 152.

All image batches use (animal, example, row, column). Revisions add the
axes (rule, pass) in front. The only gate inputs are old drafts and known
damage. Neither a recognition judge nor a sample of final cards is needed.
"""

import numpy as np

from binary.strokes146 import ANIMALS


RULES = ("surrounding", "earlier")
PASSES = ("pass1", "pass2")


def _binary(images):
    x = np.asarray(images)
    if x.dtype.kind not in "biu" or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected binary drawings")
    return x.astype(bool, copy=False)


def _batches(pages, repairs):
    x, y = _binary(pages), _binary(repairs)
    if (x.ndim != 4 or x.shape[0] != len(ANIMALS) or not x.shape[1]
            or x.shape[2:] != (28, 28) or y.shape != (2, 2, *x.shape)):
        raise ValueError("Need ten animals and two passes per rule on the same 28 by 28 pages")
    return x, y


def _isolated(x):
    """Original ink with no other ink in its eight-neighbor ring."""
    pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    single = x.copy()
    for i, j in np.ndindex(3, 3):
        if (i, j) != (1, 1):
            single &= ~pad[..., i:i+28, j:j+28]
    return single


def _gaps(x, repairs):
    """Count original gaps and closures per page, keeping both endpoints.

    A rightward or downward scan visits each possible run exactly once.
    Only starts with an in-bounds endpoint are included, even on diagonals.
    """
    found = np.zeros(x.shape[:2], np.int64)
    closed = np.zeros(repairs.shape[:4], np.int64)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for end in (2, 3, 4):
            h, w = 28-end*dy, 28-end*abs(dx)
            # Each slice visits the same set of lines, at a different offset.
            cuts = []
            for j in range(end+1):
                r, c = dy*j, max(0, -dx*end)+dx*j
                cuts.append((Ellipsis, slice(r, r+h), slice(c, c+w)))
            gap = x[cuts[0]] & x[cuts[-1]]
            for cut in cuts[1:-1]:
                gap &= ~x[cut]
            found += gap.sum(axis=(-2, -1))
            if gap.any():
                filled = gap & repairs[cuts[0]]
                for cut in cuts[1:]:
                    filled &= repairs[cut]
                closed += filled.sum(axis=(-2, -1))
    return found, closed


def _shape(x):
    animals, n = x.shape[:2]
    pages = animals*n
    ink = x.sum(axis=(-2, -1))
    # Each dot with k inked copies differs in k*(n-k) unordered pairs.
    # Pool only within-animal pairs, even for the all-animal aggregate.
    k = x.sum(axis=1, dtype=np.int64)
    pairs = animals*n*(n-1)//2
    distance = int((k*(n-k)).sum())
    return dict(pages=pages, ink=int(ink.sum()), ink_fraction=float(x.mean()),
                blank=int((ink == 0).sum()), full=int((ink == 784).sum()),
                horizontal_pairs=int((x[..., 1:] & x[..., :-1]).sum()),
                vertical_pairs=int((x[..., 1:, :] & x[..., :-1, :]).sum()),
                unique_grids=len(np.unique(np.packbits(x.reshape(pages, -1), axis=1), axis=0)),
                within_animal_pairs=pairs, mean_pairwise_hamming=distance/pairs if pairs else None)


def _changes(start, previous, now, closed, isolated):
    """Count net edits from the draft, and separately edits in this pass."""
    row = _shape(now)
    changed = (start != now).sum(axis=(-2, -1))
    row.update(additions=int((now & ~start).sum()), erasures=int((start & ~now).sum()),
               changed_dots=int(changed.sum()), unchanged_drawings=int((changed == 0).sum()),
               changed_at_least_8=int((changed >= 8).sum()),
               step_additions=int((now & ~previous).sum()), step_erasures=int((previous & ~now).sum()),
               reversals=int(((start != previous) & (start == now)).sum()),
               closed_gaps=int(closed.sum()), pages_closing_gaps=int((closed > 0).sum()),
               share_closing_gaps=float((closed > 0).mean()), isolated_removed=int((isolated & ~now).sum()))
    return row


def _grouped(group):
    return dict(totals=group(slice(None)),
                by_animal={a: group(slice(i, i+1)) for i, a in enumerate(ANIMALS)})


def inspect_drafts(drafts, repaired):
    """Measure both trajectories without obtaining any recognition scores."""
    x, y = _batches(drafts, repaired)
    isolated = _isolated(x)
    gaps, closed = _gaps(x, y)

    def group(rows):
        draft = x[rows]
        base = _shape(draft)
        base.update(gaps=int(gaps[rows].sum()), pages_with_gap=int((gaps[rows] > 0).sum()),
                    isolated=int(isolated[rows].sum()))
        out = dict(draft=base)
        for i, rule in enumerate(RULES):
            out[rule] = {}
            previous = draft
            for j, step in enumerate(PASSES):
                now = y[i, j, rows]
                out[rule][step] = _changes(draft, previous, now, closed[i, j, rows], isolated[rows])
                previous = now
        return out

    return _grouped(group)


def _damage(clean, damaged, fixed):
    damaged, fixed = _batches(damaged, fixed)
    clean = _binary(clean)
    if clean.shape != damaged.shape:
        raise ValueError("Clean targets must match damaged pages")

    def group(rows):
        truth, start = clean[rows], damaged[rows]
        missing, stray = truth & ~start, ~truth & start
        before = int((truth != start).sum())
        out = dict(pages=truth.size//784, missing_ink=int(missing.sum()), stray_ink=int(stray.sum()),
                   before_wrong=before)
        for i, rule in enumerate(RULES):
            out[rule] = {}
            for j, step in enumerate(PASSES):
                now = fixed[i, j, rows]
                wrong = int((truth != now).sum())
                out[rule][step] = dict(recovered_missing=int((missing & now).sum()),
                                       removed_stray=int((stray & ~now).sum()),
                                       new_errors=int(((truth == start) & (truth != now)).sum()),
                                       wrong=wrong, net_fixed=before-wrong)
        return out

    return _grouped(group)


def _checks(drafts, damage):
    """Rebuild both decisions from per-animal pass-two counts."""
    if any(set(table["by_animal"]) != set(ANIMALS) for table in (drafts, damage)):
        raise ValueError("Incomplete animal counts")
    activity, recovery = {}, {}
    n = drafts["by_animal"][ANIMALS[0]]["draft"]["pages"]
    m = damage["by_animal"][ANIMALS[0]]["pages"]
    for name in ANIMALS:
        d, c = drafts["by_animal"][name], damage["by_animal"][name]
        final = d["surrounding"]["pass2"]
        active = final["changed_at_least_8"]
        scored = c["surrounding"]["pass2"]
        before, after = c["before_wrong"], scored["wrong"]
        if (any(type(i) is not int for i in (n, m, active, before, after))
                or min(n, m) <= 0 or d["draft"]["pages"] != n or c["pages"] != m
                or final["pages"] != n or not 0 <= active <= n-final["unchanged_drawings"] <= n
                or not 0 <= before <= m*784 or not 0 <= after <= m*784
                or c["missing_ink"]+c["stray_ink"] != before or scored["net_fixed"] != before-after
                or scored["recovered_missing"]+scored["removed_stray"]-scored["new_errors"] != before-after
                or final["changed_dots"] != final["additions"]+final["erasures"]
                or not active*8 <= final["changed_dots"] <= active*784 + (n-active)*7):
            raise ValueError("Inconsistent saved counts")
        activity[name] = active
        recovery[name] = dict(before_wrong=before, after_wrong=after)
    total = drafts["totals"]["surrounding"]["pass2"]
    known = damage["totals"]
    count = sum(activity.values())
    wrong = sum(x["before_wrong"] for x in recovery.values())
    left = sum(x["after_wrong"] for x in recovery.values())
    if (total["pages"] != len(ANIMALS)*n or known["pages"] != len(ANIMALS)*m
            or total["changed_at_least_8"] != count or known["before_wrong"] != wrong
            or known["surrounding"]["pass2"]["wrong"] != left):
        raise ValueError("Inconsistent totals")
    enough = sum(2*v >= n for v in activity.values())
    improved = sum(v["after_wrong"] < v["before_wrong"] for v in recovery.values())
    active_ok = 2*count >= total["pages"] and enough >= 6
    recovery_ok = left < wrong and improved >= 6
    return dict(activity_passed=active_ok, recovery_passed=recovery_ok, passed=active_ok and recovery_ok,
                activity=dict(pages=total["pages"], changed_at_least_8=count, animals_at_half=enough,
                              by_animal=activity),
                recovery=dict(pages=known["pages"], before_wrong=wrong, after_wrong=left,
                              improved_animals=improved, by_animal=recovery))


def development(drafts, repaired, clean, damaged, fixed):
    """Smoke sizes use the same proportions. Only full counts can unlock a deck."""
    drawings = inspect_drafts(drafts, repaired)
    damage = _damage(clean, damaged, fixed)
    return dict(drafts=drawings, damage=damage, **_checks(drawings, damage))


def validate_gate(result):
    """Refuse a failed check, a smoke run or inconsistent saved results."""
    try:
        checks = _checks(result["drafts"], result["damage"])
        return (checks["activity"]["pages"] == 800 and checks["recovery"]["pages"] == 400
                and checks["passed"] and result["activity"] == checks["activity"]
                and result["recovery"] == checks["recovery"]
                and all(result[k] is True for k in ("activity_passed", "recovery_passed", "passed")))
    except (KeyError, TypeError, ValueError):
        return False
