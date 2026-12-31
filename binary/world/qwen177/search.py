"""Rank from calibration only. The oracle always tests the cumulative model."""
from collections import Counter
from dataclasses import asdict
from itertools import zip_longest

import numpy as np

from .discover import contrasts
from .structure import DOWN, O, Edit, Plan


def _array(x):
    return x if isinstance(x, np.ndarray) else x.float().cpu().numpy()


def _power(x):
    return x.astype(np.float32)**2 if isinstance(x, np.ndarray) else x.float().square()


def _energy(w, acts):
    # Separate squared norms estimate a *ranking*, never equivalence.
    col = _array(_power(w).sum(0))
    return col * _array(_power(acts.reshape(-1, len(col))).mean(0))


class Ranking:
    """Observe only the first half of a calibration batch. Freeze before testing."""

    def __init__(self, plan, rows):
        self.plan, self.rows = plan, rows
        self.profiles, self.signs = [], []
        self.neurons, self.heads, self.layers = [], [], []

    def __call__(self, i, w, x, y, heads, neurons):
        if i != len(self.layers) or self.rows > len(x):
            raise ValueError("unordered calibration")
        n = self.rows
        self.neurons.append(_energy(w[DOWN], neurons[:n]))
        h = _energy(w[O], heads[:n]).reshape(self.plan.q, -1).sum(1)
        self.heads.append(h)
        self.layers.append(float(_power(y[:n] - x[:n]).mean()))
        # Each context is a prompt, a depth boundary and a sign. Sample
        # every eighth stream and always the last. Do not mix in confirmation.
        if i % 8 == 7 or i == self.plan.layers[-1]:
            a = _array(y[:n])
            self.profiles.extend((a.clip(min=0).mean(1), (-a).clip(min=0).mean(1)))
            self.signs.append(a.reshape(-1, self.plan.width) > 0)

    def finish(self):
        p = self.plan
        if len(self.layers) != len(p.layers) or p.edits:
            raise ValueError("need all original layers")
        pairs = contrasts(np.concatenate(self.profiles).T, np.concatenate(self.signs))
        heads = np.array(self.heads)
        groups = heads.reshape(len(heads), p.k, p.group).sum(-1)

        def order(values):
            v = np.asarray(values)
            if not np.isfinite(v).all():
                raise ValueError("nonfinite rank")
            return np.argsort(v, axis=None, kind="stable")

        def units(kind, values):
            stride = len(values[0])
            return (Edit(kind, *divmod(int(j), stride)) for j in order(values))

        # Fixed round-robin lets every family have a turn if its predecessors
        # survive. A changed forecast ends the entire search, even mid-round.
        streams = (units("neuron", self.neurons), units("head", heads), units("kv", groups),
                   (Edit("residual", drop=j, keep=k) for j, k in pairs),
                   (Edit("layer", int(i)) for i in order(self.layers)))
        return len(pairs), (e for row in zip_longest(*streams) for e in row if e is not None)


def recipe(plan):
    return [asdict(e) for e in plan.edits]


def restore(config, edits):
    return Plan(config, [Edit(**e) for e in edits])


def _available(plan, edit):
    i, j = edit.layer, edit.drop
    if i in plan.skip:
        return False
    if edit.kind == "neuron":
        return len(plan.neurons[i]) < plan.m-1 and j not in plan.neurons[i]
    if edit.kind in ("head", "kv"):
        ids = {j} if edit.kind == "head" else set(range(j*plan.group, (j+1)*plan.group))
        return len(plan.heads[i]) < len(plan.heads[i] | ids) < plan.q
    return True


def prune(original, proposals, oracle, save):
    """R136. Store every failed prefix index into the immutable local tape.

    On conflict replay every admitted cumulative version in original order
    (including all ancestors of all witnesses). Revoke the earliest broken
    version and its dependents together. Never try another proposal.
    """
    plan = original
    memory, replayed = set(), 0

    def report(state, failed=None, revoked=0):
        m = dict(status=state, admitted=len(plan.edits), by_kind=dict(Counter(
            e.kind for e in plan.edits)), tensor_bytes=plan.nbytes, replayed=replayed,
            revoked=revoked, witnesses=len(memory), failed_kind=failed.kind if failed else None)
        save(plan, sorted(memory), failed, m)
        return m

    report("searching")
    for edit in proposals:
        if not _available(plan, edit):
            continue
        trial = Plan(plan.config, (*plan.edits, edit))
        if trial.nbytes >= plan.nbytes:
            raise ValueError("non-shrinking candidate")
        broken = oracle(trial)
        if np.any(broken):
            memory.update(map(int, np.flatnonzero(broken)))
            report("replaying", edit)
            earliest = len(plan.edits)
            for end in range(1, len(plan.edits) + 1):
                prefix = Plan(plan.config, plan.edits[:end])
                conflicts = np.flatnonzero(oracle(prefix))
                replayed += 1
                if len(conflicts):
                    memory.update(map(int, conflicts))
                    earliest = min(earliest, end-1)
                report("replaying", edit)
            revoked = len(plan.edits) - earliest
            plan = Plan(plan.config, plan.edits[:earliest])
            return plan, report("first_change", edit, revoked)
        plan = trial
        report("searching")
    return plan, report("exhausted")
