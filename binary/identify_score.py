"""Train payload response from images and compare hidden rig interventions on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

import gravity_check as reference
import identify_check as check
import identify_load
import identify_model as model


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False)+'\n')


def train(out):
    raw = reference.MODEL.read_bytes()
    checkpoint = json.loads(raw)
    calibration = identify_load.fit(checkpoint)
    bank = model.Bank(checkpoint, calibration)
    save(out/'model.json', dict(base_sha256=sha256(raw).hexdigest(), load=calibration,
                                templates=bank.taps.tolist()))


def load(out):
    raw = reference.MODEL.read_bytes()
    data = json.loads((out/'model.json').read_bytes())
    if data['base_sha256'] != sha256(raw).hexdigest():
        raise ValueError('Original calibration has changed')
    checkpoint = json.loads(raw)
    bank = model.Bank(checkpoint, data['load'])
    if not np.array_equal(bank.taps, data['templates']):
        raise ValueError('Probe plan differs from the saved templates')
    return checkpoint, bank


def trace(log, last, j):
    return log[:last[j]+1, j].round(7).tolist()


def pair(study, j, recordings, label, text):
    s = study.schedule
    return dict(label=label, notes=text, change=int(s.change[j]), back=int(s.back[j]),
                hit=int(s.hit[j]), end=check.END, truth=int(study.truth[j]), index=int(j),
                adaptive=recordings['selected'][j], previous=recordings['previous'][j])


def score(out):
    checkpoint, bank = load(out)
    old = json.loads((reference.BASE/'gravity/scores.json').read_bytes())['rows']
    failure = next(i for i, reason in enumerate(old['drag']['fail']) if reason)
    runs = []
    studies = {}
    start = process_time()
    for case in ['drag', 'fresh', 'motor', 'reverse', 'normal']:
        study = check.fresh() if case == 'fresh' else check.previous(case)
        s = study.schedule
        ids = {'drag': [failure], 'fresh': [0, check.PER*2, check.PER*2+check.PER//2],
               'reverse': [0]}.get(case, [])
        modes = ['selected']
        if ids:
            modes.append('previous')
        if case == 'fresh':
            modes.extend(['fixed', 'none'])
        rows, clips = {}, {}
        for name in modes:
            clock = process_time()
            result = check.run(checkpoint, bank, study, name)
            log, diagnoses, last, reason = result
            metrics = check.measure(study, *result)
            if case == 'reverse':
                # Gravity Lab expects only the field scale in column 6.
                old_format = log.copy()
                old_format[:, :, 6] = np.where(log[:, :, 6] == 1, log[:, :, 8], 1.)
                scores = reference.measures('reverse', s, old_format, diagnoses, last, reason)
                for field in ['flip', 'match', 'positive', 'recall', 'retained']:
                    metrics['gravity_'+field] = scores[field]
            if name == 'previous' and case != 'fresh':
                for key in ('fail', 'end'):
                    np.testing.assert_array_equal(metrics[key], old[case][key])
            if name != 'none':
                np.testing.assert_array_equal(metrics['taps'][reason == 0], 101.25)
            rows[name] = {k: v.tolist() for k, v in metrics.items()}
            clips[name] = {j: trace(log, last, j) for j in ids}
            print(case, name, 'holds', sum(reason == 0), 'clean', sum(metrics['clean']),
                  'false gravity', sum(metrics['false_field']), 'seconds',
                  round(process_time()-clock, 2), flush=True)
            if name == 'previous':
                if case == 'drag':
                    runs.append(pair(study, failure, clips, 'Extra drag',
                                     'First original drag failure. Both joints resist rotation 2.1 times as strongly.'))
                elif case == 'fresh':
                    for j, title in zip(ids, ['Weaker motor', 'Lighter tip', 'Heavier tip'], strict=True):
                        effect = (f'Motor output falls to {100*study.value[j]:.1f}%.'
                                  if j == 0 else f'Tip mass changes from 0.45 to {study.value[j]:.2f} kg.')
                        runs.append(pair(study, j, clips, title, effect+
                            f' A silent push at {study.disturbance[j]/50:.2f} s tests the changed rig.'))
                else:
                    runs.append(pair(study, 0, clips, 'Gravity reversal',
                                     'Original reversal run 1. The goal stays above the shoulder.'))
                save(out/'replay.json', dict(runs=runs))
        studies[case] = dict(seed=study.seed, truth=study.truth.tolist(), value=study.value.tolist(),
                             change=s.change.tolist(), back=s.back.tolist(), hit=s.hit.tolist(),
                             disturbance=study.disturbance.tolist(), impulse=study.impulse.tolist(), rows=rows)
        save(out/'scores.json', dict(sha256=sha256((out/'model.json').read_bytes()).hexdigest(),
                                     studies=studies))
    if checkpoint != json.loads(reference.MODEL.read_bytes()):
        raise AssertionError('Scoring changed the original checkpoint')
    print('Total score CPU seconds', round(process_time()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=check.OUT)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--score', action='store_true')
    options = parser.parse_args()
    if not (options.train or options.score):
        parser.error('Choose --train and/or --score')
    options.out.mkdir(exist_ok=True, parents=True)
    if options.train:
        start = process_time()
        train(options.out)
        print('Training CPU seconds', round(process_time()-start, 2), flush=True)
    if options.score:
        score(options.out)
