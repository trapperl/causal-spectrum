"""Replay anonymous matching and check learned operators and archived forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .assoc_experiment import arrays
from .assoc_match import FIELDS
from .model import JEPA
from .motion_experiment import evaluate, feature_sets
from .motion_train import ALL
from .motion_update import evaluate as updating
from .train import SEEDS


def compare(source, recomputed):
    if isinstance(source, dict):
        assert source.keys() == recomputed.keys()
        for k, v in source.items():
            compare(v, recomputed[k])
    elif isinstance(source, float):
        np.testing.assert_allclose(source, recomputed, atol=1.e-9, rtol=1.e-8)
    else:
        assert source == recomputed, (source, recomputed)


def check(switches, association, out, workers):
    report = json.loads((out/'motion.json').read_text())
    archived = json.loads((Path(__file__).parent/'results'/'motion.json').read_text())
    compare(archived, report)
    before = json.loads((out/'predictions.json').read_text())
    assert len(before) == 400
    for seed in SEEDS:
        teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
        for name, (model, _, ids, raw_ids) in feature_sets(teacher, out, seed).items():
            summary = report['learning'][str(seed)][name]
            assert sorted(ids.tolist()) == list(range(len(ALL)))
            assert sorted(raw_ids.tolist()) == [0, 1, 2, 4]
            assert model.repeats.tolist() == summary['sizes'] == [6]*4
            assert model.projection.shape[1] == 60
            assert not model.capped and summary['shuffled_groups'] == 0
            for q in model.operators:
                np.testing.assert_allclose(q.T @ q, np.eye(len(q)), atol=1.e-10)
        folder = out/'spatial'
        old = arrays(folder/f'{seed}-store.npz')
        queries = arrays(folder/f'{seed}-queries.npz')
        truth = arrays(folder/f'{seed}-truth.npz')
        assert set(old) == set(FIELDS) | {'tokens'}
        assert set(queries) == set(FIELDS) | {'strength','count','pixel_count','pixel_strength'}
        assert len(set(old['tokens'])) == 48
        assert set(truth['target']) <= set(old['tokens'])
        assert all(len(x) == 80 and np.isfinite(x).all() for x in queries.values())
        for target in set(truth['target']):
            ix = truth['target'] == target
            assert sorted(truth['kind'][ix]) == ['both','conflict','move','same','turn']
    after = []
    replay = evaluate(switches, association, out, workers, after)
    compare(report, replay)
    compare({str(i): r for i, r in enumerate(before)},
            {str(i): r for i, r in enumerate(after)})
    for tag in ('queue','transfer'):
        prior = json.loads((Path(__file__).parent/'results'/'association-shift.json').read_text())
        for group in ('moved','conflict'):
            for key in ('n','correct','false','withheld'):
                assert replay[tag]['shift'][group][key] == prior[tag]['shift'][group][key]
    dynamic = json.loads((out/'update.json').read_text())
    assert dynamic == updating(switches, out)
    assert dynamic == json.loads((Path(__file__).parent/'results'/'motion-update.json').read_text())
    print('Verified the online updates, all ten operator banks, the archived forecasts, prior translation controls,')
    print('and fresh rankings, thresholds and decisions for 400 incoming panels.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--switches', type=Path, default=Path('runs/switches'))
    p.add_argument('--association', type=Path, default=Path('runs/association'))
    p.add_argument('--out', type=Path, default=Path('runs/motion'))
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    check(args.switches, args.association, args.out, args.workers)
