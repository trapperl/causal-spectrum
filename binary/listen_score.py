"""Reproducible CPU calibration, evaluation, retention and replay export."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from time import process_time

import av_check
import av_train
from identify_score import save
import listen_check as check


def inputs():
    return {name: sha256((check.BASE/name/'model.json').read_bytes()).hexdigest()
            for name in ('av', 'identify')}


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    seed = check.SEED
    rigs = check.layouts(seed, check.SETTINGS)
    model, load = check.load()
    hashes = inputs()
    start = process_time()
    slots = check.train(model, load, rigs, seed)
    path = out/'model.json'
    save(path, dict(base=hashes, slots=slots))
    print('Training CPU seconds', round(process_time()-start, 3), flush=True)
    start = process_time()
    stored = json.loads(path.read_bytes())
    if stored['base'] != inputs():
        raise ValueError('Calibration inputs changed')
    records = dict(seed=seed, practice=check.PRACTICE, per=check.PER,
                   rigs=[asdict(r) for r in rigs], sha256=sha256(path.read_bytes()).hexdigest())
    rows, traces = {}, {}
    for mode in check.MODES:
        capture = mode in ('adaptive', 'frozen')
        metrics, trace = check.run(model, stored['slots'], mode, rigs, seed, capture)
        rows[mode] = dict(summary=check.summary(metrics, mode), **check.pack(metrics))
        print(mode, rows[mode]['summary'], flush=True)
        if capture:
            traces[mode] = trace
    records['rows'] = rows
    records['comparison'] = check.paired(rows['adaptive'], rows['frozen'])
    print('Paired', records['comparison'], flush=True)
    # No return flag goes to the learner. Contrast carrying over the latest
    # calibration with showing it twelve visible clips before control resumes.
    restored = check.recall(model, load, stored['slots'], seed)
    records['recognized'] = [m['original'] for m in restored]
    records['original'] = {}
    _, site, _, strength, _, hit, *_ = av_check.setup(av_train.N, av_train.SEED)
    old = json.loads((check.BASE/'av/scores.json').read_bytes())
    if old['sha256'] != hashes['av']:
        raise ValueError('Original model differs from its AV benchmark')
    for key, memories in [('carry', stored['slots']), ('probe', restored)]:
        metrics, _ = check.run(model, memories, 'adaptive')
        result = av_train.summarize(metrics, site, strength, hit)
        records['original'][key] = dict(summary=result, **check.pack(metrics))
        print('Original', key, result['hits'], flush=True)
    records['match'] = result == old['rows']['stereo_20']
    print('Returned', sum(records['recognized']), 'of', len(restored),
          'published summary reproduced', records['match'], flush=True)
    if inputs() != hashes or check.load() != (model, load):
        raise AssertionError('Overwrote an original model')
    save(out/'scores.json', records)
    save(out/'replay.json', check.replay(seed, rigs, rows, traces, result['hits']))
    print('Scoring CPU seconds', round(process_time()-start, 3), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=check.Path, default=check.OUT)
    run(parser.parse_args().out)
