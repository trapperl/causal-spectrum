"""Select a Walsh transition model per lamp and button with four-fold validation.

No simulator, JEPA, evaluation contexts or clean labels are needed. The resulting
dictionary can be consumed directly by world_model.py and world_cli.py.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import world_model as wm


DEGREES = (1, 2, 3)
NAMES = tuple(f'd{d}k{k}' for d in DEGREES for k in (1, 4))
BITS = 1 << np.arange(4)
FOLDS = 4


def comparisons(t):
    # Per degree: masks + weights on each fold and refit, plus predictions
    # at both truncations on t held-out inputs and all 256 refit inputs.
    return len(DEGREES)*((FOLDS+1)*2*4*4*4 + (t+256)*2*4)


def _truncate(model):
    return dict(model, k=1, masks=model['masks'][..., :1], weights=model['weights'][..., :1])


def _combine(models, choice):
    """Embed the selected rules in one ordinary 010 model, zero-padding k=1."""
    keys = np.indices(choice.shape)
    indices = (choice // 2, *keys)
    masks = np.stack([m['masks'] for m in models])[indices]
    weights = np.stack([m['weights'] for m in models])[indices]
    weights[..., 1:] *= (choice % 2)[..., None]
    return dict(degree=3, k=4, samples=models[0]['samples'], masks=masks, weights=weights)


def _compose(tables, choice):
    out = np.zeros_like(tables[0])
    for i, bit in enumerate(BITS):
        index = np.broadcast_to(choice[..., i, None], out.shape)
        out |= np.take_along_axis(tables, index[None], axis=0)[0] & bit
    return out


def _folds(a):
    # Inputs arrive in recorded order, split without looking at responses.
    chunk = np.split(a, FOLDS, axis=-1)
    return (np.concatenate([np.concatenate(chunk[:i]+chunk[i+1:], axis=-1)
                            for i in range(FOLDS)]), np.concatenate(chunk))


def select(x, y, torch=None, verify=False, guard=lambda: None):
    """Fit from balanced (worlds,4,T) contexts and observed next lamp masks.

    T must be a positive multiple of eight, up to 256. The sample counts
    stay even, so an unused term can be represented by an exact zero weight.
    """
    x, y = np.asarray(x), np.asarray(y)
    if (x.shape != y.shape or x.ndim != 3 or x.shape[1] != 4 or not x.size
            or x.shape[-1] % 8 or x.shape[-1] > 256):
        raise ValueError('Expected matching (worlds,4,T), T a multiple of 8 up to 256')
    n, _, t = x.shape
    train, validation = _folds(x)
    observed, held = _folds(y)
    grid = np.broadcast_to(np.arange(256), (n, 4, 256)).copy()
    times, models, tables, losses = {}, [], [], []
    count = 0

    def timed(label, fn, *args):
        guard()
        if torch is not None:
            torch.cuda.synchronize()
        start = perf_counter()
        value = fn(*args)
        if torch is not None:
            torch.cuda.synchronize()
        times[label] = times.get(label, 0.) + perf_counter()-start
        return value

    def run(a, b, q, d):
        nonlocal count
        m = timed(f'fit_d{d}', wm.fit, a, b, d, 4, torch)
        pred = [timed(f'inference_d{d}', wm.predict, rule, q, torch)
                for rule in (_truncate(m), m)]
        if torch is not None and verify:
            ref = wm.fit(a, b, d, 4)
            for key in ('masks', 'weights'):
                np.testing.assert_array_equal(m[key], ref[key], strict=True, err_msg=key)
            for v, rule in zip(pred, (_truncate(ref), ref)):
                np.testing.assert_array_equal(v, wm.predict(rule, q), strict=True)
        count += m['masks'].size+m['weights'].size+sum(v.size for v in pred)
        return m, pred

    for d in DEGREES:
        _, cv = run(train, observed, validation, d)
        for p in cv:
            mistakes = (p ^ held).reshape(FOLDS, n, 4, t//FOLDS)
            losses.append(((mistakes[..., None] & BITS) != 0).sum(axis=(0, 3)))
        m, full = run(x, y, grid, d)
        models.append(m)
        tables.extend(full)

    start = perf_counter()
    errors, fixed = np.stack(losses), np.stack(tables)
    # np.argmin selects the lowest degree, then fewest terms on a tie.
    choice = errors.argmin(axis=0)
    pooled = errors.sum(axis=(2, 3)).argmin(axis=0)
    model = _combine(models, choice)
    forecast = _compose(fixed, choice)
    if count != comparisons(t)*n:
        raise AssertionError('Partial candidate evaluation')
    # The model returned to a standalone caller must reproduce the forecasts.
    np.testing.assert_array_equal(wm.predict(model, grid), forecast, strict=True)
    times['selection'] = perf_counter()-start
    return dict(model=model, choice=choice, pooled=pooled, errors=errors, comparisons=count,
                tables=dict(zip(NAMES, fixed), pooled=fixed[pooled, np.arange(n)],
                            adaptive=forecast)), times


def main():
    from world_cli import transitions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations', type=Path)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    if args.model.exists() or args.model.is_symlink():
        parser.error('Choose a new output path')
    try:
        rows = json.loads(args.observations.read_text(encoding='utf-8'))
        result, _ = select(*transitions(rows))
        with args.model.open('x', encoding='utf-8') as f:
            f.write(wm.dumps(result['model'])+'\n')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(choices=np.array(NAMES)[result['choice'][0]].tolist(),
                          pooled=NAMES[result['pooled'][0]])))


if __name__ == '__main__':
    main()
