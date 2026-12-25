"""Fit from simulated observations, freeze, and score the saved checkpoint on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

import av_camera
import av_check
import av_dynamics
import av_world

OUT = Path(__file__).resolve().parents[1]/'results/spectrum/av'
N = 256
SEED = 84271601


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False)+'\n')


def train():
    camera = av_camera.fit()
    return dict(camera=camera, ear=av_world.fit_audio(camera), rig=av_dynamics.fit(camera))


def summarize(run, site, strength, impact):
    reason, last, error = (run[k] for k in ('reason', 'last', 'error'))
    ok = reason == 0
    finite = np.isfinite(error)
    def degrees(a):
        return np.rad2deg(np.quantile(a, [.5, .95])).round(5).tolist() if a.size else None
    return dict(hits=int(ok.sum()), before_hit=int((last >= impact).sum()),
                failures=np.bincount(reason, minlength=4)[1:].tolist(),
                by_site=[int(ok[site == i].sum()) for i in (0, 1)],
                by_strength=[int(ok[(4*strength).astype(int) == i].sum()) for i in range(4)],
                peak_deg=degrees(run['peak']), dark_n=int(finite.sum()),
                dark_deg=degrees(error[finite]), outcome=''.join(map(str, reason)),
                ticks=last.tolist())


def paired(a, b):
    first, second = (np.fromiter((c == '0' for c in x['outcome']), bool) for x in (a, b))
    wins, losses = int(sum(first & ~second)), int(sum(second & ~first))
    n = wins+losses
    p = 2*sum(math.comb(n, i) for i in range(min(wins, losses)+1))/2**n
    return dict(wins=wins, losses=losses, ties=len(first)-n, p=min(1., p))


def score(path, n=N, seed=SEED):
    raw = path.read_bytes()
    model = json.loads(raw)
    _, site, _, strength, start, impact, *_ = av_check.setup(n, seed)
    rows = {}
    for mode, gap in av_check.ARMS:
        key = f'{mode}_{gap}'
        result = av_check.run(model, n, seed, mode, gap)
        rows[key] = summarize(result, site, strength, impact)
        print(key, rows[key]['hits'], flush=True)
    comparison = paired(rows[f'stereo_{av_check.PRIMARY}'], rows[f'muted_{av_check.PRIMARY}'])
    return dict(sha256=hashlib.sha256(raw).hexdigest(), n=n, seed=seed,
                strength_bins=np.bincount((4*strength).astype(int), minlength=4).tolist(),
                primary=comparison, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--out', type=Path, default=OUT)
    options = parser.parse_args()
    if not options.train and not options.score:
        parser.error('Choose --train and/or --score')
    options.out.mkdir(exist_ok=True, parents=True)
    path = options.out/'model.json'
    print(sys.version.split()[0], 'NumPy', np.__version__)
    for name, work in [('model', train if options.train else None),
                       ('scores', (lambda: score(path)) if options.score else None)]:
        if work is not None:
            start = time.process_time()
            save(options.out/(name+'.json'), work())
            print(name, 'CPU seconds', round(time.process_time()-start, 3), flush=True)


if __name__ == '__main__':
    main()
