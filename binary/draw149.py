"""Free drawing and held-out recognition for experiment 149."""

from hashlib import sha256

import numpy as np

from binary import judge146, sheet149, strokes146 as strokes


MODES = ("local", "coarse", "exact")


def draw(model, uniforms):
    """Share thresholds between methods. Each method reads only its own past."""
    if (uniforms.ndim != 3 or uniforms.shape[1:] != (28, 28) or not len(uniforms)
            or uniforms.dtype != np.int64 or np.any((uniforms < 0) | (uniforms >= strokes.SCALE))):
        raise ValueError("Expected int64 threshold grids with values below SCALE")
    shape = (len(MODES), len(uniforms))
    pad = np.zeros((*shape, 31, 34), dtype=np.int64)
    gates = np.empty((*shape, 28, 28), dtype=bool)
    for y, x in np.ndindex(28, 28):
        query = sum(pad[:, :, 3+y+dy, 3+x+dx] << bit
                    for bit, (dy, dx) in enumerate(strokes.NEAR))
        p, active = model.step(28*y+x, query)
        if (p.shape != shape or p.dtype.kind not in "iu" or np.any((p < 0) | (p > strokes.SCALE))
                or active.shape != shape or active.dtype != np.bool_):
            raise ValueError("Invalid drawing probabilities or eligibility mask")
        gates[:, :, y, x] = active
        pad[:, :, 3+y, 3+x] = uniforms[:, y, x] < p
    return pad[:, :, 3:, 3:-3].astype(np.uint8), gates


def _score(images, gates, hits, rejected, across=True):
    """Arrays have animal, method, and attempt axes, then any spatial axes."""
    right, blank, rejects, changes, gains = {}, {}, {}, {}, {}
    exact = hits[:, 2]
    for j, name in enumerate(MODES):
        arm = hits[:, j]
        right[name] = int(arm.sum())
        rejects[name] = int(rejected[:, j].sum())
        blank[name] = int((~images[:, j].any(axis=(-2, -1))).sum())
        changed = images[:, j] != images[:, 0]
        eligible = gates[:, j]
        eligible_dots = int(eligible.sum())
        eligible_drawings = int(eligible.any(axis=(-2, -1)).sum())
        # Eligibility on the local path is counterfactual. After divergence,
        # a changed dot can also reflect different earlier dots on the page.
        changes[name] = dict(eligible_dots=eligible_dots, eligible_drawings=eligible_drawings,
                             distant_dots=eligible_dots if j else 0,
                             distant_drawings=eligible_drawings if j else 0,
                             changed_dots=int(changed.sum()),
                             changed_drawings=int(changed.any(axis=(-2, -1)).sum()))
        if name == "exact":
            continue
        gained, lost = int((exact & ~arm).sum()), int((arm & ~exact).sum())
        gains[name] = dict(gained=gained, lost=lost, net=gained-lost)
        if across:
            delta = exact.sum(axis=1) - arm.sum(axis=1)
            helped, hurt = int((delta > 0).sum()), int((delta < 0).sum())
            gains[name].update(animals_helped=helped, animals_hurt=hurt,
                               animals_tied=len(delta)-helped-hurt,
                               animal_sign_p=strokes.sign_p(helped, hurt))
    return dict(attempts_per_method=exact.size, right=right, blank=blank, rejected=rejects,
                changes=changes, gains=gains)


def run(folder, out, train, smoke=False):
    """Generate every attempt before judging. Return aggregate results only."""
    from binary.translate149 import Model

    names = strokes.ANIMALS
    train = np.asarray(train)
    if (train.shape != (len(names), 8, 28, 28) or train.dtype.kind not in "biu"
            or np.any((train < 0) | (train > 1))):
        raise ValueError("Expected eight binary training sketches for each animal")
    n, seed = (6, 149100) if smoke else (80, 149300)
    drawings = np.empty((len(names), len(MODES), n, 28, 28), dtype=np.uint8)
    gates = np.empty_like(drawings, dtype=bool)
    # The original local arm ignores all donors.
    donor = np.zeros((2, strokes.CODES), dtype=np.int64)
    for i, images in enumerate(train):
        rng = np.random.default_rng(seed+i)
        uniforms = rng.integers(strokes.SCALE, size=(n, 28, 28), dtype=np.int64)
        drawings[i], gates[i] = draw(Model(images), uniforms)
        reference = strokes.draw(images, donor, uniforms)[strokes.MODES.index("local")]
        if not np.array_equal(reference, drawings[i, 0]):
            raise ValueError(f"146 local drawing replay mismatch for {names[i]}")

    judge = judge146.make_judge(folder, smoke)
    labels = judge.predict(drawings.reshape(-1, 28, 28)).reshape(drawings.shape[:3])
    hits = labels == np.arange(len(names))[:, None, None]
    rejected = labels < 0
    result = _score(drawings, gates, hits, rejected)
    each = {}
    for i, name in enumerate(names):
        row = slice(i, i+1)
        each[name] = _score(drawings[row], gates[row], hits[row], rejected[row], across=False)
    sheet149.render(out/"drawings.png", drawings, hits)
    return dict(**result, each=each, seed_base=seed, modes=list(MODES),
                neighbors=judge146.K, judge_indices=[1040, 1072] if smoke else [71656, 75752],
                local_replay=True, digest=sha256(drawings).hexdigest(),
                eligibility_digest=sha256(gates).hexdigest())
