"""Train the two-machine controller and score matched held-out sessions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time

import numpy as np

import bridge_model as m
import bridge_rig
import bridge_sessions as sim


BLOCKS, N = 16, 32
SEED = 9142000
TEST = 9351000
PROFILES = ('matched', 'shifted', 'clean', 'sparse')
ROOT = Path(__file__).resolve().parents[1]/'results/spectrum/bridge'


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, separators=(',', ':'))
        f.write('\n')


def brier(cp, truth, sw, seed, pattern, kind):
    """Fixed independent actions per domain to separate forecasting from feedback."""
    symbols, labels = sim.practice(cp, truth, sw, kind, seed, pattern, 6, length=512)
    context = m.BASE-1
    lookups = m.tables(cp['memory'], kind)
    total = dict.fromkeys(lookups, 0)
    prior = 0
    for observed, label in zip(symbols, labels, strict=True):
        for key, values in lookups.items():
            p = prior*m.Q if key == 'persist' else values[context]
            total[key] += int(p-label*m.Q)**2
        if observed != m.UNKNOWN:
            prior = int(observed)
        context = m.advance(context, observed)
    return {k: value/(len(labels)*m.Q**2) for k, value in total.items()}


def summarize(records):
    out = {}
    for profile in PROFILES:
        out[profile] = {}
        for kind, max_hits in (('rig', 1), ('lamps', 32)):
            data = np.asarray([b[profile][kind]['hits'] for b in records], dtype=int)
            scores = {}
            for j, method in enumerate(m.MODES):
                row = data[:, j]
                scores[method] = dict(hits=int(row.sum()), possible=row.size*max_hits,
                                      blocks=row.sum(1).tolist())
                if kind == 'rig':
                    for metric in ('fast', 'held'):
                        scores[method][metric] = int(sum(sum(b[profile][kind][metric][j]) for b in records))
                if profile == 'matched' and method != 'oracle':
                    scores[method]['brier'] = float(np.mean([b['brier'][kind][method] for b in records]))
            comparisons = {}
            for lhs, rhs in [('other', 'none'), ('other', 'persist'), ('other', 'rate'),
                             ('other', 'shuffle'), ('other', 'local'), ('shared', 'local'),
                             ('shared', 'more'), ('shared', 'none')]:
                diff = data[:, m.MODES.index(lhs)]-data[:, m.MODES.index(rhs)]
                paired = diff.sum(1)
                comparisons[lhs+'-'+rhs] = dict(delta=int(diff.sum()), better=int((diff > 0).sum()),
                                                 worse=int((diff < 0).sum()), tied=int((diff == 0).sum()),
                                                 positive_blocks=int((paired > 0).sum()),
                                                 negative_blocks=int((paired < 0).sum()),
                                                 se_pp=float(100*paired.std(ddof=1)/np.sqrt(len(paired))
                                                             /(diff.shape[1]*max_hits)))
            out[profile][kind] = dict(scores=scores, paired=comparisons)
    return out


def block(dynamics, index):
    pattern = index % len(sim.SHAPES)
    cp, truth, switches = sim.train(dynamics, SEED+index, pattern)
    test = TEST+index
    raw = m.Controller(cp).dumps().encode()
    record = dict(index=index, pattern=pattern, checkpoint_sha256=sha256(raw).hexdigest(),
                  brier={k: brier(cp, truth, switches, test, pattern, k) for k in ('lamps', 'rig')})
    for name, shape in zip(PROFILES, (pattern, (pattern+1)%4, None, pattern), strict=True):
        values = sim.evaluate(cp, truth, switches, test, shape, N, gap=2 if name == 'sparse' else 1)
        record[name] = {kind: {k: v.tolist() for k, v in measurements.items()}
                        for kind, measurements in values.items()}
    if m.Controller(cp).dumps().encode() != raw:
        raise RuntimeError('A test episode changed trained counts or dynamics')
    return cp, record


def score(folder):
    folder.mkdir(exist_ok=True, parents=True)
    start = process_time()
    dynamics = bridge_rig.train(4021)
    training = process_time()-start
    records = []
    for i in range(BLOCKS):
        cp, record = block(dynamics, i)
        if i == 0:
            write(folder/'model.json', cp)
        records.append(record)
        print(i, record['checkpoint_sha256'][:12], round(process_time()-start, 2), flush=True)
    write(folder/'sessions.json', dict(modes=m.MODES, blocks=records))
    write(folder/'scores.json', summarize(records))
    write(folder/'timing.json', dict(plant_fit_s=training, total_s=process_time()-start,
                                     peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    args = cli.parse_args()
    score(args.directory)
