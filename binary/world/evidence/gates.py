"""166 §§5–6. Discover on old emissions, count on separate articles, calibrate last.

No inference function consumes outcomes or article keys. All learned objects
except the 165 Partition are plain JSON. Prices, probabilities and thresholds
use integers. The variance check uses exact fractions before display.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import struct
import subprocess


M = 1_000_000
TREES = ("decision", "impurity", "single", "no_views")
ARMS = (*TREES, "cutoff", "forest", "constant")
MAX_ROWS = 150_000  # More than the entire cached training set.
PRICES = (1, 2, 4, 8, 16)


def _check(rows, outcomes):
    if len(rows) > MAX_ROWS:
        raise ValueError("166 row limit")
    for r in rows:
        if (not isinstance(r["x"], bytes) or len(r["x"]) != 40
                or not isinstance(r["support"], int) or not 0 <= r["support"] <= 65536):
            raise ValueError("bad 166 trace")
        if outcomes:
            u, g, h, x = r["u"], r["g"], r["h"], r["xloss"]
            if (not all(isinstance(v, int) for v in (u, g, h, x))
                    or u not in (0, 1) or g not in (0, M * u)
                    or not 0 <= h <= M * (1 - u) or x not in (0, M) or x > h):
                raise ValueError("bad 166 accounts")


def _masks(values, n):
    """Packed row masks for a byte histogram or for the source articles."""
    buckets = {}
    for i, v in enumerate(values):
        if v not in buckets:
            buckets[v] = bytearray((n + 7) // 8)
        buckets[v][i // 8] |= 1 << (i % 8)
    return {v: int.from_bytes(b, "little") for v, b in buckets.items()}


def _cuts(rows, width):
    """Yield (field, cut, <= mask) in tie order. Never propose an empty side."""
    n = len(rows)
    for j in range(width):
        buckets = _masks((r["x"][j] for r in rows), n)
        left = 0
        quartile = 1
        for v, mask in sorted(buckets.items()):
            left |= mask
            size = left.bit_count()
            if size == n:
                break
            if 4 * size >= quartile * n:
                yield j, v, left
                quartile = 4 * size // n + 1


def _proposals(cuts, full, single):
    # Child index is the string of test outcomes, 0 for <= and 1 for >.
    for j, v, a in cuts:
        yield [[j, v]], (a, full ^ a)
    if not single:
        for (j, v, a), (k, w, b) in combinations(cuts, 2):
            if j != k:
                yield [[j, v], [k, w]], (a & b, a & ~b, b & ~a, full ^ (a | b))


def _histogram(rows):
    """Exact sums by bit counts. G and X are binary in units of M."""
    n = len(rows)
    articles = _masks((r["article"] for r in rows), n)
    source = [articles[r["article"]] for r in rows]

    def plane(field, bit):
        return _masks((bool(r[field] & bit) for r in rows), n).get(True, 0)

    gains, exact = plane("g", M), plane("xloss", M)
    partial = [plane("h", 1 << b) for b in range(M.bit_length())]

    def totals(mask):
        size = mask.bit_count()
        if size < 24:
            return None
        # Removing two whole articles must still leave at least one row.
        tail = mask
        for _ in range(2):
            tail &= ~source[(tail & -tail).bit_length() - 1]
            if not tail:
                return None
        h = sum((mask & bits).bit_count() << b for b, bits in enumerate(partial))
        return size, (mask & gains).bit_count() * M, h, (mask & exact).bit_count() * M

    return totals


def _value(cell, impurity):
    n, g, h, x = cell
    if impurity:
        return (g * g + h * h + x * x) // n
    return sum((16 // p) * max(0, 2 * g - p * (h + x)) for p in PRICES)


def _best(rows, arm):
    """At most 120 singles and 7,020 pairs. Discard all masks before recursion."""
    if len(rows) < 48:
        return []
    totals = _histogram(rows)
    full = (1 << len(rows)) - 1
    parent = totals(full)
    if not parent:
        return []
    impurity = arm == "impurity"
    before = _value(parent, impurity)
    cuts = list(_cuts(rows, 24 if arm == "no_views" else 40))
    best, gain, cost = [], 0, 1
    seen = set()
    for tests, masks in _proposals(cuts, full, arm == "single"):
        # Compare the exact unordered partitions, never only their scores.
        partition = tuple(sorted(m for m in masks if m))
        if len(partition) < 2 or partition in seen:
            continue
        seen.add(partition)
        value = -before
        for m in partition:
            cell = totals(m)
            if cell is None:
                break
            value += _value(cell, impurity)
        else:
            # Singles first, then pairs in lexicographic order. Ties stay put.
            if value * cost > gain * len(tests):
                best, gain, cost = tests, value, len(tests)
    return best


def _outcome(tests, x):
    return "".join("1" if x[j] > v else "0" for j, v in tests)


def _discover(rows, arm, cell="c", depth=0):
    tests = _best(rows, arm) if depth < 4 else []
    if not tests:
        return {"cell": cell}
    groups = defaultdict(list)
    for r in rows:
        groups[_outcome(tests, r["x"])].append(r)
    return {"tests": tests,
            "children": {b: _discover(group, arm, cell + b, depth + 1)
                         for b, group in sorted(groups.items())}}


def _route(tree, x):
    while "tests" in tree:
        branch = _outcome(tree["tests"], x)
        if branch not in tree["children"]:
            return "unresolved"
        tree = tree["children"][branch]
    return tree["cell"]


def _paths(tree, path=()):
    if "cell" in tree:
        yield tree["cell"], list(path)
    else:
        for branch, child in tree["children"].items():
            description = " & ".join(f"x[{j}]{'>' if b == '1' else '<='}{v}"
                                     for b, (j, v) in zip(branch, tree["tests"]))
            yield from _paths(child, (*path, description))


def _counts(rows):
    return dict(n=len(rows), g=sum(r["g"] for r in rows), h=sum(r["h"] for r in rows),
                xloss=sum(r["xloss"] for r in rows), u=sum(r["u"] for r in rows))


def _rate(c, key):
    return Fraction(c[key], c["n"] * (M if key == "xloss" else 1))


def _forecast(global_counts, local=None):
    k = min(16, local["n"] - 1) if local else 0

    def blend(key):
        weighted = 8 * _rate(global_counts, key)
        if k:
            weighted += k * _rate(local, key)
        return (M * weighted) // (8 + k)

    return {"pu": blend("u"), "px": blend("xloss")}


def _risk(c):
    return 2 * M * c["g"] // (c["h"] + c["xloss"] + 2 * M)


def _leaf(cell, rows, global_counts):
    groups = defaultdict(list)
    for r in rows:
        groups[r["article"]].append(r)
    counts = _counts(rows)
    # Anonymous per-article totals stay in the local lock, never the report.
    by_source = [_counts(group) for group in groups.values()]
    status = "OK"
    if cell == "unresolved":
        status = "UNRESOLVED"
    elif len(rows) < 16 or len(groups) < 4:
        status = "NO_SUPPORT"
    limiting = None
    if status == "OK":
        limiting = counts
        for source in by_source:
            remaining = {k: v - source[k] for k, v in counts.items()}
            if _risk(remaining) < _risk(limiting):
                limiting = remaining
    pred = dict(cell=cell, status=status, score=_risk(limiting) if limiting else 0,
                **_forecast(global_counts, counts if limiting else None))
    return dict(counts=counts, by_source=by_source, limiting=limiting, pred=pred)


def _variance(cells, total, key):
    s = _rate(total, key)
    within = between = Fraction(0)
    observed = 0
    for c in cells:
        if c["n"]:
            observed += 1
            w = Fraction(c["n"], total["n"])
            local = _rate(c, key)
            within += w * local * (1 - local)
            between += w * (local - s) ** 2
    variance = s * (1 - s)
    if within + between != variance:
        raise ValueError("variance identity")
    # Only the reported quantities are floored to millionths.
    return dict(n=total["n"], nonempty=observed, total=int(M * variance),
                within=int(M * within), between=int(M * between))


def _tree(discover, count, arm, total):
    shape = _discover(discover, arm)
    groups = {cell: [] for cell, _ in _paths(shape)}
    groups["unresolved"] = []
    for r in count:
        groups[_route(shape, r["x"])].append(r)
    leaves = {cell: _leaf(cell, rows, total) for cell, rows in groups.items()}
    cells = [leaf["counts"] for leaf in leaves.values()]
    if any(sum(c[k] for c in cells) != total[k] for k in total):
        raise ValueError("counting partition mismatch")
    variance = {k: _variance(cells, total, k) for k in ("u", "xloss")}
    return dict(shape=shape, leaves=leaves, variance=variance)


def _label(r):
    if r["u"]:
        return 0 if r["g"] else 1
    if r["xloss"]:
        return 2
    return 3 if r["h"] else 4


def _fit_forest(rows, exe, path):
    labels = [_label(r) for r in rows]
    data = struct.pack("<I", len(rows)) + b"".join(
        r["x"] + bytes([y]) for r, y in zip(rows, labels))
    output = subprocess.run([exe, "fit"], input=data, stdout=subprocess.PIPE, check=True)
    with Path(path).open("xb") as stream:
        stream.write(output.stdout)
    partial = [r["h"] for r, y in zip(rows, labels) if y == 3]
    return {"classes": [labels.count(i) for i in range(5)],
            "mean_partial": sum(partial) // len(partial) if partial else 0}


def _forest_pred(raw, mean_partial):
    v0, v1, v2, v3, _ = raw
    if sum(raw) > 65536:
        raise ValueError("bad forest votes")
    score = (2 * M * M * v0) // ((2 * v2 + 1) * M + mean_partial * v3)
    return dict(cell="forest", status="OK", score=score,
                pu=M * (v0 + v1) // 65536, px=M * v2 // 65536)


def _predict_forest(rows, exe, path, mean_partial):
    data = (Path(path).read_bytes() + struct.pack("<I", len(rows))
            + b"".join(r["x"] for r in rows))
    output = subprocess.run([exe, "predict"], input=data, stdout=subprocess.PIPE, check=True)
    if len(output.stdout) != 20 * len(rows):
        raise ValueError("forest vote count")
    return [_forest_pred(raw, mean_partial) for raw in struct.iter_unpack("<5I", output.stdout)]


def fit(discover, count, forest_exe, forest_path):
    """Fit the four trees and the matched Partition. All rows are old emissions."""
    _check(discover, True)
    _check(count, True)
    if not discover or not count or len(discover) + len(count) > MAX_ROWS:
        raise ValueError("bad fitting sizes")
    if {r["article"] for r in discover} & {r["article"] for r in count}:
        raise ValueError("discovery/count overlap")
    total = _counts(count)
    trees = {arm: _tree(discover, count, arm, total) for arm in TREES}
    return dict(discovery_n=len(discover), counting=total, trees=trees,
                constant=_forecast(total), forest=_fit_forest(discover + count, forest_exe, forest_path))


def predict(rankings, rows, forest_exe, forest_path):
    """One prediction per old emission. The constant arm is forecast-only."""
    _check(rows, False)
    predictions = {}
    for arm, tree in rankings["trees"].items():
        predictions[arm] = [tree["leaves"][_route(tree["shape"], r["x"])]["pred"].copy()
                            for r in rows]
    predictions["cutoff"] = [dict(cell="cutoff", status="OK", score=65536 - r["support"])
                             for r in rows]
    predictions["forest"] = _predict_forest(rows, forest_exe, forest_path,
                                            rankings["forest"]["mean_partial"])
    predictions["constant"] = [dict(cell="constant", status="OK", score=0, **rankings["constant"])
                               for _ in rows]
    return predictions


def calibrate(rows, preds, na):
    """Fit one policy pair. na includes previous refusals on answerable questions."""
    by_score = defaultdict(list)
    maxima = defaultdict(int)
    k = 0
    for r, pred in zip(rows, preds, strict=True):
        score = pred["score"]
        if score < 0 or (pred["status"] != "OK" and score):
            raise ValueError("bad calibration score")
        k += int(r["xloss"] == M)
        if r["h"] + r["xloss"] > 0:
            maxima[r["article"]] = max(maxima[r["article"]], score)
        if score:
            by_score[score].append(r)
    # Articles with no useful answer have maximum zero, including articles
    # without any old emission. Only their joint maximum is needed here.
    threshold = max(maxima.values(), default=0)
    best, budgeted = (0, 0, 0, 0), None
    g = h = x = n = 0
    for score in sorted(by_score, reverse=True):
        tied = _counts(by_score[score])
        g += tied["g"]
        h += tied["h"]
        x += tied["xloss"]
        n += tied["n"]
        if 100 * x > M * k or 400 * h > 3 * M * na:
            break  # Every larger prefix costs at least as much.
        key = (g, -x, -h, -n)
        if key > best:
            best, budgeted = key, score
    return {"strict": threshold, "budgeted": budgeted}


def veto(calibration, pred, mode):
    if mode not in ("strict", "budgeted"):
        raise ValueError("unknown policy")
    if pred["status"] != "OK" or pred["score"] <= 0:
        return False
    threshold = calibration[mode]
    if threshold is None:
        return False
    return pred["score"] > threshold if mode == "strict" else pred["score"] >= threshold


def paths(rankings):
    """Readable, zero-based test paths for the primary cells."""
    return {**dict(_paths(rankings["trees"]["decision"]["shape"])), "unresolved": []}


def summary(rankings):
    """Aggregate training diagnostics. No per-article totals or identifiers."""
    out = {k: rankings[k] for k in ("discovery_n", "counting", "constant", "forest")}
    out["variance_scale"] = M
    out["trees"] = {}
    for arm, tree in rankings["trees"].items():
        cells = list(tree["leaves"].values())
        out["trees"][arm] = {
            "discovered_cells": len(cells) - 1,
            "supported_cells": sum(c["pred"]["status"] == "OK" for c in cells),
            "positive_scores": sum(c["pred"]["score"] > 0 for c in cells),
            "counting_rows": {state: sum(c["counts"]["n"] for c in cells
                                         if c["pred"]["status"] == state)
                              for state in ("OK", "NO_SUPPORT", "UNRESOLVED")},
            "variance": tree["variance"],
        }
    # Do not export the fitted release table. Only the largest conflicts
    # selected by the locked scorer carry paths and limiting totals.
    return out
