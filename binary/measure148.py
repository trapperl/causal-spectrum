"""Paired effects in experiment 148. All image operations use integer pixels."""

import numpy as np

from binary.strokes146 import sign_p


def contrast(source, redraws, check_order=False):
    """Compare dropping a blank vs dropping ink at the same varying position.

    Sum within positions before pooling. 420 is divisible by each possible
    group size (1..7), so every position has equal weight without roundoff.
    """
    masks = source.astype(bool).reshape(8, -1)
    positions = masks.any(0) & ~masks.all(0)
    if not positions.any():
        raise ValueError("no varying positions for the contrast")
    x = masks[:, positions].astype(np.int64)
    y = redraws.reshape(8, -1, 784)[:, :, positions]
    m = x.sum(axis=0)
    if check_order:
        # With a shared prefix, adding an ink example to the seven-input
        # comparison cannot reduce its ink probability, and vice versa.
        after_ink = (y & x[:, None, :].astype(np.uint8)).any(0)
        after_blank = (y | x[:, None, :].astype(np.uint8)).all(0)
        if np.any(after_ink & ~after_blank):
            raise ValueError("fixed-prefix ink ordering violated")
    ink = (y.sum(axis=1, dtype=np.int64)*x).sum(0)
    blank = y.sum(axis=(0, 1), dtype=np.int64)-ink
    a, b = int((blank*(420//(8-m))).sum()), int((ink*(420//m)).sum())
    den = 420*y.shape[1]*len(m)
    return dict(positions=len(m), blank_removed=a/den, ink_removed=b/den,
                difference=(a-b)/den, numerator=a-b, denominator=den)


def _tiles(x):
    # Flatten each of the sixteen disjoint tiles in reading order.
    return x.reshape(*x.shape[:-2], 4, 7, 4, 7).swapaxes(-2, -3).reshape(*x.shape[:-2], 16, 49)


def regions(templates, original, flips, source, replacements):
    """Measure source-specific shape effects at unchanged-count dots.

    The templates select the comparison and direction only. Real and decoy
    comparisons both use actual source/replacement agreement for the mask.
    """
    x, base = _tiles(templates).astype(np.int32), _tiles(original)
    real, incoming, changed = _tiles(source), _tiles(replacements), _tiles(flips)
    support = x.sum(-1)
    n = len(base)
    pairs = nonblank = wins = losses = ties = opportunities = changes = 0
    closer_sum = farther_sum = off_diagonal = 0
    covered = np.zeros((n, 16), bool)
    for i, j in zip(*np.triu_indices(8, 1)):
        use = ((support[i] == support[j]) & (support[i] > 0)
               & (x[i] != x[j]).any(-1))
        if not np.any(use):
            continue
        pairs += int(use.sum())
        nonblank += int((base[:, use].sum(-1) > 0).sum())
        # For equal-size ink sets, larger intersection means higher Jaccard.
        order = np.sign((base[:, use]*(x[i, use]-x[j, use])).sum(-1))
        valid = order != 0
        covered[:, use] |= valid
        mask = ((real[i, use] == real[j, use]) &
                (real[i, use] == incoming[:, use]))
        # Axes after slicing are replacement, draw, tile, pixel.
        def counts(slot):
            return (changed[slot][:, :, use] & mask[:, None]).sum((0, 3), dtype=np.int64)
        a, b = counts(i), counts(j)
        opportunities += int((valid*mask.sum((0, 2))).sum())
        changes += int(((a+b)*valid).sum())
        score = order*(a-b)
        wins += int((score > 0).sum())
        losses += int((score < 0).sum())
        ties += int((valid & (score == 0)).sum())
        closer_sum += int((a*(order > 0)+b*(order < 0)).sum())
        farther_sum += int((a*(order < 0)+b*(order > 0)).sum())
        # Diagnostic: same template pair, location and interventions, but
        # match each ordering to all other draws' responses at that tile.
        off_diagonal += int((order.sum(0)*np.sign(a-b).sum(0)).sum()
                            - np.sign(score).sum())
    total = wins+losses+ties
    if changes != closer_sum+farther_sum or total > nonblank:
        raise ValueError("inconsistent regional totals")
    return dict(tile_pairs=pairs, nonblank=nonblank, comparisons=total,
                covered_draw_tiles=int(covered.sum()), covered_draws=int(covered.any(1).sum()),
                wins=wins, losses=losses, ties=ties, opportunities=opportunities,
                closer_changes=closer_sum, farther_changes=farther_sum,
                score=(wins-losses)/total if total else None,
                mismatched_draw_score=off_diagonal/((n-1)*total) if total and n > 1 else None)


def response(base, original, replacements, decoy, redraws, forced=False):
    flip = redraws != base
    counts = flip.sum(axis=1, dtype=np.int32)
    tiles = _tiles(counts).sum(-1)
    # Count the number of different slots with a unique largest response
    # in at least one nonempty original tile of each baseline drawing.
    winners = tiles == tiles.max(0)
    unique = (winners.sum(0) == 1) & (_tiles(base).sum(-1) > 0)
    leaders = (winners & unique).any(-1).sum(0)
    matched = contrast(original, redraws, check_order=forced)
    control = contrast(decoy, redraws)
    num = (matched["numerator"]*control["denominator"]
           - control["numerator"]*matched["denominator"])
    den = matched["denominator"]*control["denominator"]
    rates = [regions(ref, base, flip, original, replacements)
             for ref in (original, decoy)]
    return dict(actual=matched, unused=control, adjusted=num/den,
                attempts=int(np.prod(flip.shape[:3])), changed_dots=int(flip.sum()),
                unchanged=int((~flip.any(axis=(-1, -2))).sum()),
                changed_by_slot=counts.sum(axis=(1, 2, 3)).tolist(),
                leader_histogram=np.bincount(leaders, minlength=9).tolist(),
                regions=rates[0], unused_regions=rates[1])


def compare(train, replacements, decoy, base, free, forced, point_base, point):
    a, b = free != base, forced != base
    control = response(point_base, train, replacements, decoy, point, forced=True)
    for name in ("regions", "unused_regions"):
        if control[name]["closer_changes"] or control[name]["farther_changes"]:
            raise ValueError("position-only output changed on an unchanged-count dot")
    return dict(free=response(base, train, replacements, decoy, free), position=control,
                fixed=response(base, train, replacements, decoy, forced, forced=True),
                both=int((a & b).sum()), free_only=int((a & ~b).sum()),
                fixed_only=int((~a & b).sum()))


def _direction(values):
    valid = [v for v in values if v is not None]
    positive = sum(v > 0 for v in valid)
    negative = sum(v < 0 for v in valid)
    p = sign_p(positive, negative)
    avg = sum(valid)/len(valid) if valid else None
    return dict(mean=avg, positive=positive, negative=negative, animals=len(valid), sign_p=p,
                supported=bool(len(valid) == 10 and avg > 0 and positive > negative and p <= .05))


def _gap(row):
    a, b = row["regions"], row["unused_regions"]
    n, m = a["comparisons"], b["comparisons"]
    if n*m == 0:
        return None
    return ((a["wins"]-a["losses"])*m - (b["wins"]-b["losses"])*n)/(n*m)


def summarize(rows):
    totals = {key: sum(r[key] for r in rows.values()) for key in ("both", "free_only", "fixed_only")}
    for mode in ("free", "fixed", "position"):
        stats = [r[mode] for r in rows.values()]
        combined = {key: sum(s[key] for s in stats) for key in ("attempts", "changed_dots", "unchanged")}
        for key in ("regions", "unused_regions"):
            metrics = ("tile_pairs", "nonblank", "comparisons", "covered_draw_tiles",
                       "covered_draws", "wins", "losses", "ties", "opportunities",
                       "closer_changes", "farther_changes")
            combined[key] = {k: sum(s[key][k] for s in stats) for k in metrics}
            combined[key]["score"] = _direction([s[key]["score"] for s in stats])
            combined[key]["mismatched_draw"] = _direction([s[key]["mismatched_draw_score"] for s in stats])
        combined["leader_histogram"] = np.sum([s["leader_histogram"] for s in stats], axis=0).tolist()
        combined["contrast"] = _direction([s["actual"]["difference"] for s in stats])
        combined["decoy"] = _direction([s["unused"]["difference"] for s in stats])
        combined["adjusted"] = _direction([s["adjusted"] for s in stats])
        combined["regional_gap"] = _direction([_gap(s) for s in stats])
        totals[mode] = combined
    totals["supported"] = (totals["free"]["regions"]["score"]["supported"]
                           and totals["free"]["regional_gap"]["supported"])
    return totals
