"""159. Reuse 158's verified membership and tie order, never its fitted state.

The only source reads are exact 4096-byte records for this rotation. The
158 digest covers the entire learning cut, including now-closed records.
Check its format only. Recomputing it here would violate the access rule.
"""

from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO, FileIO
import json
import os
from pathlib import Path
from random import Random
import re
import stat
from time import perf_counter_ns

import distill158_data as data
from distill158_deploy import require
import distill158_run as prior


# Public 158 rehearsal coverage. The nine linked pairs were thumbnail links.
_SIZES = (2573, 2573, 2572, 2572)
_KEYS = {"component", "links", "folds", "confirmation", "order", "source_digest"}


def _expected(representatives):
    """Reproduce the public permutations only as a check, never repair a manifest."""
    reps = sorted(representatives)
    Random(prior.SEEDS["split"]).shuffle(reps)
    k = 3 * len(reps) // 4
    fit = reps[:k]
    order = [2 * i + side for i in fit for side in range(2)]
    Random(prior.SEEDS["bank"]).shuffle(order)
    return tuple(tuple(fit[f::4]) for f in range(4)), tuple(reps[k:]), tuple(order)


@dataclass(frozen=True, slots=True, repr=False)
class Manifest:
    component: tuple
    folds: tuple
    confirmation: tuple
    order: tuple
    synthetic: bool = field(default=False)

    @property
    def n(self):
        return len(self.component)

    def __post_init__(self):
        require(type(self.synthetic) is bool and type(self.folds) is tuple and
                len(self.folds) == 4, "expected four saved folds")
        for v in (self.component, *self.folds, self.confirmation, self.order):
            require(type(v) is tuple and all(type(i) is int for i in v), "invalid indices")
        require(all(0 <= r <= i and self.component[r] == r
                    for i, r in enumerate(self.component)), "invalid component index")
        weights = Counter(self.component)
        if not self.synthetic:
            require(self.n == prior.N and Counter(weights.values()) == {1: 13712, 2: 9}
                    and tuple(map(len, self.folds)) == _SIZES and len(self.confirmation) == 3431,
                    "coverage differs from study 158")
        assigned = [i for f in (*self.folds, self.confirmation) for i in f]
        require(len(assigned) == len(weights) and set(assigned) == set(weights),
                "missing, repeated or nonrepresentative original")
        require((self.folds, self.confirmation, self.order) == _expected(weights),
                "saved folds, window membership or tie order differ from study 158")


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate manifest field")
    return obj


def _parse(obj):
    require(type(obj) is dict and set(obj) == _KEYS, "wrong 158 membership schema")
    require(type(obj["source_digest"]) is str and
            re.fullmatch("[0-9a-f]{64}", obj["source_digest"]), "invalid 158 digest format")
    require(obj["links"] == [], "unexpected external source links in study 158")
    require(all(type(obj[k]) is list for k in ("folds", "confirmation", "order", "component"))
            and all(type(f) is list for f in obj["folds"]), "invalid membership format")
    return Manifest(tuple(obj["component"]), tuple(map(tuple, obj["folds"])),
                    tuple(obj["confirmation"]), tuple(obj["order"]))


def load_manifest(path):
    """Read the private membership JSON only. Never reconstruct thumbnails."""
    return _parse(json.loads(Path(path).read_bytes(), object_pairs_hook=_unique))


def synthetic_manifest(n):
    """An independent artificial cut with n unique originals, for BytesIO only."""
    require(type(n) is int and n >= 43, "need at least 31 windows per synthetic bank")
    ids = tuple(range(n))
    return Manifest(ids, *_expected(ids), synthetic=True)


def _guard(stream, manifest, fold):
    require(isinstance(manifest, Manifest) and type(fold) is int and 0 <= fold < 4,
            "invalid rotation")
    if manifest.synthetic:
        require(isinstance(stream, BytesIO), "synthetic membership requires synthetic memory")
        length = stream.seek(0, os.SEEK_END)
    else:
        require(isinstance(stream, FileIO) and stream.readable() and not stream.writable()
                and stream.seekable(), "need unbuffered read-only source")
        fd = stream.fileno()
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode), "expected regular training cut")
        length = info.st_size
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    require(length == manifest.n * prior.PHOTO, "incorrect learning cut size")


def _read(stream, manifest, fold, indices, fitting):
    _guard(stream, manifest, fold)
    allowed = tuple(i for f, group in enumerate(manifest.folds) if (f != fold) == fitting
                    for i in group)
    require(tuple(indices) == allowed and not set(allowed).intersection(manifest.confirmation),
            "unauthorized source selection")
    # read_photos seeks separately to each selected original. No buffered read-ahead.
    return prior.read_photos(stream, allowed)


def _plan(manifest, fold):
    others = [f for f in range(4) if f != fold]
    folds = [list(manifest.folds[f]) for f in others]
    test = list(manifest.folds[fold])
    train, _, calls = prior.plan(folds, test, manifest.order)
    require(len(calls) == 3 and train == [i for group in folds for i in group],
            "training order changed")
    components = manifest.component
    closed = {components[i] for i in (*test, *manifest.confirmation)}
    windows = [2*i + side for i in train for side in range(2)]
    for f, (queries, bank) in zip(others, calls, strict=True):
        expected = [2*i + side for i in manifest.folds[f] for side in range(2)]
        available = {i for g in others if g != f for i in manifest.folds[g]}
        require([windows[j] for j in queries] == expected and
                [windows[j] for j in bank] == [w for w in manifest.order if w//2 in available],
                "OOF query membership or reference order mismatch")
        q_ids = {components[train[j//2]] for j in queries}
        b_ids = {components[train[j//2]] for j in bank}
        require(not (q_ids & b_ids or (q_ids | b_ids) & closed),
                "query, reference or closed components overlap")
    return train, others, calls


def training(stream, manifest, fold):
    """Fresh three-fold teacher. The same local answers go to all three T maps."""
    start = perf_counter_ns()
    require(type(fold) is int and 0 <= fold < 4, "invalid rotation")
    indices, others, calls = _plan(manifest, fold)
    raw = _read(stream, manifest, fold, indices, True)
    masked, words, addresses = prior.visible_checked(raw)
    actual = data.targets(raw)
    del raw, masked
    require(len(words) == len(addresses) == len(actual) == 2*len(indices), "window count")
    ready = perf_counter_ns()
    soft = [None] * len(words)
    for queries, bank in calls:
        hist = data.nearest([words[j] for j in bank], [actual[j] for j in bank],
                            [words[j] for j in queries])
        for j, row in zip(queries, hist, strict=True):
            require(soft[j] is None and len(row) == 16 and min(row) >= 1 and sum(row) == 47,
                    "duplicate teacher exposure or invalid answer")
            soft[j] = row
    require(all(soft), "missing teacher answer")
    stats = dict(training_folds=others, training_originals=len(indices), oof_queries=len(words),
                 query_windows_by_fold=[len(q) for q, _ in calls],
                 bank_windows_by_fold=[len(b) for _, b in calls],
                 teacher_comparisons=sum(len(q)*len(b) for q, b in calls),
                 prepare_ns=ready-start, out_of_fold_ns=perf_counter_ns()-ready)
    return addresses, soft, actual, stats


def _scoring_read(stream, manifest, fold):
    require(type(fold) is int and 0 <= fold < 4, "invalid rotation")
    return _read(stream, manifest, fold, manifest.folds[fold], False)


def evaluation(stream, manifest, fold):
    """Prediction phase. Never emit a scoring target or an unmasked image."""
    masked, _, addresses = prior.visible_checked(_scoring_read(stream, manifest, fold))
    return masked, addresses


def truth(stream, manifest, fold):
    """Scorer only. The stage driver must seal all required forecasts first."""
    return data.targets(_scoring_read(stream, manifest, fold))


def checks():
    """Synthetic tie-order, isolation, masking and malformed-input checks."""
    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("accepted invalid study 159 input")

    # Validate a constructed manifest with exactly the public aggregate counts.
    component = list(range(prior.N - 9)) + list(range(9))
    folds, closed, order = _expected(set(component))
    obj = dict(component=component, links=[], folds=list(map(list, folds)),
               confirmation=list(closed), order=list(order), source_digest="0"*64)
    real_shape = _parse(obj)
    reject(_parse, {**obj, "source_digest": "bad"})
    reject(_parse, {**obj, "links": [[0, 1]]})
    reject(_parse, {**obj, "order": [order[1], order[0], *order[2:]]})
    reject(_parse, {**obj, "component": [False, *component[1:]]})
    reject(_parse, {**obj, "component": [prior.N, *component[1:]]})
    reject(_parse, {**obj, "folds": [[closed[0], *folds[0][1:]], *obj["folds"][1:]]})
    reject(_parse, {**obj, "confirmation": [folds[0][0], *closed[1:]]})
    reject(_unique, [("order", []), ("order", [])])
    reject(evaluation, BytesIO(), real_shape, 0)

    class Audit(BytesIO):
        def __init__(self, source, allowed):
            super().__init__(source)
            self.allowed = iter(allowed)

        def read(self, size=-1):
            expected = next(self.allowed, None)
            require(expected is not None and size == prior.PHOTO and
                    self.tell() == prior.PHOTO*expected, "wrong record read")
            return super().read(size)

        def done(self):
            require(next(self.allowed, None) is None, "skipped record")

    m = synthetic_manifest(64)
    source = bytearray(m.n * prior.PHOTO)
    # Every visible word is zero. Ties must be resolved strictly by saved order.
    # Write an independently predictable code in the four hidden tiles.
    for w in range(2*m.n):
        for t in range(4):
            if (w >> t) & 1:
                col = 51-4*(t % 2) if w % 2 else 12+4*(t % 2)
                source[(w//2)*prior.PHOTO + 64*(28 + 4*(t//2)) + col] = 255
    for f in range(4):
        other = [g for g in range(4) if g != f]
        indices = [i for g in other for i in m.folds[g]]
        reader = Audit(source, indices)
        addresses, soft, actual, stats = training(reader, m, f)
        reader.done()
        expected = []
        for g in other:
            bank = {i for h in other if h != g for i in m.folds[h]}
            top = [w % 16 for w in m.order if w//2 in bank][:31]
            expected.extend([tuple(1+top.count(k) for k in range(16))]*(2*len(m.folds[g])))
        require(soft == expected and stats["oof_queries"] == len(expected) and not any(addresses),
                "wrong teacher order or masking")
        require(actual == [(2*i+s) % 16 for i in indices for s in range(2)], "fit window order")
        reader = Audit(source, m.folds[f])
        covered, codes = evaluation(reader, m, f)
        reader.done()
        require(not any(covered) and not any(codes), "hidden pixels in prediction input")
        reader = Audit(source, m.folds[f])
        require(truth(reader, m, f) == [(2*i+s) % 16 for i in m.folds[f] for s in range(2)],
                "scoring window order")
        reader.done()
    reject(evaluation, Audit(source[:-1], ()), m, 2)
    reject(evaluation, Audit(source, ()), m, 4)
    reject(_read, Audit(source, ()), m, 1, [m.confirmation[0]], True)
    reject(_read, Audit(source, ()), m, 1, m.folds[1], True)
