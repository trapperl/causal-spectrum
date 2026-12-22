"""Evaluate saved checkpoints. No fitting on validation or test observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .model import ARMS, JEPA
from .world import STATES, panel, split_layouts

PANEL_SEEDS = dict(train=1729, validation=1730, test=1731)


def percent(margins):
    """Ties receive half a point, including numerically ambiguous scores."""
    return float(100 * ((margins > 1e-7).mean() + 0.5 * (np.abs(margins) <= 1e-7).mean()))


def ridge(x, y):
    """Mean squared loss plus .001 times the squared norm, with an intercept."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = np.linalg.solve(xc.T @ xc + 0.001 * len(x) * np.eye(x.shape[1]), xc.T @ (y - my))
    return w, my - mx @ w


def calibrate(model, train):
    hist, candidates = train
    z, _ = model.encode(hist)
    labels = np.tile(STATES, (len(candidates), 1))
    context_probe = ridge(z, labels)
    prototypes = model.targets(candidates)
    y = np.tile([-1., 1.], len(candidates))
    heads = [ridge(prototypes[:, :, a].reshape(-1, prototypes.shape[-1]), y) for a in range(4)]
    return context_probe, heads


def effective_rank(z):
    centered = z.astype(np.float64) - z.mean(0, dtype=np.float64)
    spectrum = np.maximum(0., np.linalg.eigvalsh(centered.T @ centered / len(z)))
    energy = spectrum.sum()
    p = spectrum[spectrum > 0] / max(energy, 1e-15)
    return float(np.exp(-p @ np.log(p))) if p.size else 0., float(energy)


def score(model, data, probes):
    hist, candidates = data
    n = len(candidates)
    z, _ = model.encode(hist)
    pred = model.predict(z)[0].reshape(n, 16, 4, -1)
    # The context encoder and predictor never see the response candidates.
    # Only the evaluator uses this same-scene reference pair for retrieval.
    teacher = model.targets(candidates)
    gap = teacher[:, 1] - teacher[:, 0]
    labels = np.broadcast_to(STATES, (n, 16, 4))
    margins = (pred * gap[:, None]).sum(-1) * labels
    true_targets = np.where(labels[..., None] > 0, teacher[:, 1:2], teacher[:, :1])
    # Replace all four observations by the neutral final observation.
    hidden = np.repeat(hist[:, -1:], 4, axis=1)
    blind = model.predict(model.encode(hidden)[0])[0].reshape(pred.shape)
    blind_pct = percent((blind * gap[:, None]).sum(-1) * labels)
    if not np.isclose(blind_pct, 50.):
        raise AssertionError('Cue removal should leave balanced identical inputs')
    (w, b), heads = probes
    readout = np.stack([pred[:, :, a] @ wa + ba for a, (wa, ba) in enumerate(heads)], axis=2)
    teacher_readout = np.stack([teacher[:, :, a] @ wa + ba
                                for a, (wa, ba) in enumerate(heads)], axis=2)
    rank, energy = effective_rank(z)
    report = dict(
        retrieval_pct=percent(margins),
        no_cue_pct=blind_pct,
        per_action_pct=[percent(margins[:, :, a]) for a in range(4)],
        calibrated_prediction_pct=percent(readout * labels),
        teacher_readout_pct=percent(teacher_readout * np.array([-1., 1.])[None, :, None]),
        history_probe_pct=percent((z @ w + b) * labels.reshape(-1, 4)),
        teacher_gap=float(np.linalg.norm(gap, axis=2).mean()),
        effective_rank=rank, centered_energy=energy,
        prediction_loss=float(((true_targets - pred)**2).sum(-1).mean()))
    if not all(np.all(np.isfinite(v)) for v in report.values()):
        raise FloatingPointError('Invalid evaluation')
    return report


def dimmed_scores(model, data, probes):
    """Exploratory paired test. Change cue strength alone, with fixed probes."""
    hist, cand = data
    neutral = hist[:, -1:, :]
    results = {}
    for gain in (0.5, 0.25):
        records = score(model, (neutral + gain * (hist - neutral), cand), probes)
        results[str(gain)] = {k: records[k] for k in ('retrieval_pct',
                              'calibrated_prediction_pct', 'history_probe_pct')}
    return results


def summarize(runs):
    results = {}
    for step in runs[0]['checkpoints']:
        key = str(step)
        table = {}
        for arm in ARMS:
            rows = [r['scores'][key]['test'] for r in runs if r['arm'] == arm]
            table[arm] = {metric: np.mean([r[metric] for r in rows], axis=0).tolist()
                          for metric in rows[0]}
            for gain in ('0.5', '0.25'):
                stress = [r['scores'][key]['dimmed'][gain] for r in runs if r['arm'] == arm]
                table[arm]['gain_'+gain] = {k: float(np.mean([s[k] for s in stress]))
                                             for k in stress[0]}
        for control in ('baseline', 'exact'):
            values = {arm: [r['scores'][key]['test']['retrieval_pct']
                            for r in runs if r['arm'] == arm] for arm in ('spectral', control)}
            diff = np.subtract(values['spectral'], values[control])
            table['spectral_minus_'+control] = dict(
                paired_points=diff.tolist(), mean_points=float(diff.mean()),
                seed_sd_points=float(diff.std(ddof=1)) if len(diff) > 1 else None)
        results[key] = table
    return results


def evaluate(directory, seeds):
    layouts = split_layouts()
    panels = {k: panel(v, PANEL_SEEDS[k]) for k, v in layouts.items()}
    runs = []
    for seed in seeds:
        group = []
        for arm in ARMS:
            path = directory / f'{seed}-{arm}'
            run = json.loads((path / 'training.json').read_text())
            if run['arm'] != arm or run['seed'] != seed:
                raise ValueError('Checkpoint metadata mismatch')
            group.append(run)
        for field in ('input_sha256', 'init_sha256', 'steps', 'batch', 'lr', 'ema', 'trainable'):
            if len({r[field] for r in group}) != 1:
                raise ValueError(f'Unmatched {field} in seed {seed}')
        for run in group:
            run['scores'] = {}
            for step in run['checkpoints']:
                model = JEPA.load(directory / f"{seed}-{run['arm']}" / f'step-{step}.npz')
                probes = calibrate(model, panels['train'])
                run['scores'][str(step)] = {k: score(model, panels[k], probes)
                                            for k in ('validation', 'test')}
                run['scores'][str(step)]['dimmed'] = dimmed_scores(model, panels['test'], probes)
            runs.append(run)
    if len({r['steps'] for r in runs}) > 1:
        raise ValueError('Mixed step budgets')
    return dict(seeds=seeds, panel_seeds=PANEL_SEEDS, test_decisions=len(layouts['test'])*16*4,
                mean_test=summarize(runs), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/switches'))
    parser.add_argument('--seeds', nargs='+', type=int)
    args = parser.parse_args()
    seeds = args.seeds or sorted({int(p.parent.name.split('-')[0])
                                 for p in args.out.glob('*-*/training.json')})
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error('Supply distinct seeds with completed training runs.')
    results = evaluate(args.out, seeds)
    (args.out / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(json.dumps(results['mean_test'], indent=2))


if __name__ == '__main__':
    main()
