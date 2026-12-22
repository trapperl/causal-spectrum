"""Score the stored three-action checkpoints without updating any weights."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import PANEL_SEEDS, effective_rank, percent, ridge
from .model import ARMS
from .relay import (ARCHITECTURES, MATCHED_PATHS, PAIRS, TEST_PATHS, TRAIN_PATHS,
                    Relay, outcomes)
from .world import STATES, panel, split_layouts


def probe_labels():
    pair = STATES[:, PAIRS[:, 0]] * STATES[:, PAIRS[:, 1]]
    return np.column_stack([pair, STATES.prod(axis=1)])


def fit_probes(model, data):
    hist, candidates = data
    z, _ = model.encode(hist)
    probes = ridge(z, np.tile(probe_labels(), (len(candidates), 1)))
    teacher = model.targets(candidates)
    heads = []
    for k in range(4):
        vals = teacher[:, :, k].reshape(-1, teacher.shape[-1])
        heads.append(ridge(vals, np.tile([-1., 1.], len(candidates))))
    return probes, heads


def margins(model, architecture, z, paths, gap, heads=None):
    """The predictor consumes only the initial encoding and ordered actions."""
    pred = model.rollout(z, paths, architecture)[0]
    pred = pred.reshape(len(gap), len(STATES), len(paths), -1)
    signed = np.einsum('nsad,nad->nsa', pred, gap[:, paths[:, 2]])
    labels = outcomes(STATES, paths)
    decoded = None
    if heads is not None:
        weights = np.stack([heads[k][0] for k in paths[:, 2]])
        bias = np.array([heads[k][1] for k in paths[:, 2]])
        decoded = percent((np.einsum('nsad,ad->nsa', pred, weights) + bias) * labels)
    return signed * labels, decoded


def controls(model, architecture, hist, gap):
    """Ablate cues, never outcomes. Balance every layout over all sign states."""
    rest = np.repeat(hist[:, -1:], 4, axis=1)
    hidden = model.encode(rest)[0]
    blind = percent(margins(model, architecture, hidden, TEST_PATHS, gap)[0])
    first_removed = []
    for i in range(4):
        partial = hist.copy()
        region = partial.reshape(-1, 4, 2, 8, 2, 8)[:, :, i//2, :, i%2, :]
        region[:, :3] = region[:, 3:]
        paths = TEST_PATHS[TEST_PATHS[:, 0] == i]
        z = model.encode(partial)[0]
        first_removed.append(margins(model, architecture, z, paths, gap)[0])
    masked = percent(np.concatenate(first_removed, axis=-1))
    if not (np.isclose(blind, 50.) and np.isclose(masked, 50.)):
        raise ValueError('Unbalanced masked condition or information leakage')
    dim = rest + 0.25 * (hist - rest)
    dim_z = model.encode(dim)[0]
    dim_score = percent(margins(model, architecture, dim_z, TEST_PATHS, gap)[0])
    return dict(no_cues_pct=blind, first_cue_removed_pct=masked, quarter_cue_pct=dim_score)


def score(model, architecture, data, probes, diagnostics=True):
    hist, candidates = data
    z = model.encode(hist)[0]
    teacher = model.targets(candidates)
    gap = teacher[:, 1] - teacher[:, 0]
    (w, b), heads = probes
    primary, decoded = margins(model, architecture, z, TEST_PATHS, gap, heads)
    seen = margins(model, architecture, z, MATCHED_PATHS, gap)[0]
    report = dict(held_out_pct=percent(primary), seen_pct=percent(seen),
                  calibrated_pct=decoded, teacher_gap=float(np.linalg.norm(gap, axis=-1).mean()))
    if diagnostics:
        proj = (z @ w + b).reshape(len(gap), len(STATES), -1) * probe_labels()
        rank, energy = effective_rank(z)
        report.update(pair_probe_pct=percent(proj[..., :6]), four_way_probe_pct=percent(proj[..., 6]),
                      rank=rank, energy=energy, paths_pct=[percent(a) for a in primary.transpose(2, 0, 1)])
        report.update(controls(model, architecture, hist, gap))
    if not all(np.all(np.isfinite(v)) for v in report.values()):
        raise FloatingPointError('Evaluation is non-finite')
    return report


def _one(job):
    path, run = job
    panels = {name: panel(layouts, PANEL_SEEDS[name])
              for name, layouts in split_layouts().items()}
    run['scores'] = {}
    for step in run['checkpoints']:
        model = Relay.load(path / f'step-{step}.npz')
        probes = fit_probes(model, panels['train'])
        run['scores'][str(step)] = {
            k: score(model, run['architecture'], panels[k], probes, diagnostics=(k == 'test'))
            for k in ('validation', 'test')}
    print('Evaluated', run['seed'], run['architecture'], run['arm'], flush=True)
    return run


def jobs_for(root, seeds):
    jobs = []
    for seed in seeds:
        group = []
        for architecture in ARCHITECTURES:
            for arm in ARMS:
                path = root / architecture / f'{seed}-{arm}'
                run = json.loads((path / 'training.json').read_text())
                if (run['seed'], run['architecture'], run['arm']) != (seed, architecture, arm):
                    raise ValueError(f'Incorrect metadata at {path}')
                group.append(run)
                jobs.append((path, run))
        for key in ('input_sha256', 'init_sha256', 'steps', 'batch', 'lr', 'ema', 'trainable'):
            if len({r[key] for r in group}) != 1:
                raise ValueError(f'Unmatched {key} in seed {seed}')
    if len({run['steps'] for _, run in jobs}) != 1:
        raise ValueError('Mixed step budgets')
    return jobs


def summarize(runs):
    summary = {}
    for step in runs[0]['checkpoints']:
        table = {}
        for arch in ARCHITECTURES:
            by_arm = {}
            data = {}
            for arm in ARMS:
                data[arm] = [r['scores'][str(step)]['test'] for r in runs
                             if r['architecture'] == arch and r['arm'] == arm]
                by_arm[arm] = {k: np.mean([d[k] for d in data[arm]], axis=0).tolist()
                               for k in data[arm][0]}
            for control in ('baseline', 'exact'):
                delta = np.array([s['held_out_pct'] - c['held_out_pct']
                                  for s, c in zip(data['spectral'], data[control])])
                by_arm['spectral_minus_'+control] = dict(
                    paired_points=delta.tolist(), mean_points=float(delta.mean()),
                    sd_points=float(delta.std(ddof=1)) if len(delta) > 1 else None)
            table[arch] = by_arm
        summary[str(step)] = table
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/relay'))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    seeds = args.seeds or sorted({int(p.parent.name.split('-')[0])
                                 for p in args.out.glob('*/*-*/training.json')})
    if not seeds or len(set(seeds)) != len(seeds) or args.workers < 1:
        parser.error('Supply distinct seeds and positive worker count')
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(_one, jobs_for(args.out, seeds)))
    summary = summarize(runs)
    report = dict(seeds=seeds, panel_seeds=PANEL_SEEDS,
                  decisions=len(split_layouts()['test'])*len(STATES)*len(TEST_PATHS),
                  train_paths=TRAIN_PATHS.tolist(), matched_paths=MATCHED_PATHS.tolist(),
                  test_paths=TEST_PATHS.tolist(), mean_test=summary, runs=runs)
    (args.out / 'relay.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key, table in summary.items():
        for arch, arms in table.items():
            print(key, arch, {a: round(arms[a]['held_out_pct'], 3) for a in ARMS})


if __name__ == '__main__':
    main()
