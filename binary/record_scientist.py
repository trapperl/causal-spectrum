"""Rebuild the 024 replay after checking the published result and seeded block.

    python binary/record_scientist.py --out runs/scientist.html
    python binary/record_scientist.py --all --out runs/scientist-full.html
"""
import argparse
import json
from pathlib import Path
import numpy as np

import scientist_experiment as ex
import scientist_verify as verify


HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent/'results'/'024-autonomous-scientist'
REVIEW = '93384e2152f9ff9526ccfcb44a90c07ff1a3d728'
MARKER = '<script type="application/json" id="tape">'
LABELS = {
    'early_precise': 'Early · singles and mixtures · 0.025 px',
    'mix_precise': 'Probe 2 · mixtures · 0.025 px',
    'after1': 'Probe 1 · all targets · 0.10 px',
    'after2': 'Probe 2 · all targets · 0.10 px',
    'after3': 'Probe 3 · all targets · 0.10 px',
    'after4': 'Probe 4 · all targets · 0.10 px',
    'alien2': 'Probe 2 · unfamiliar · 0.10 px',
    'goals': 'Goals after probe 2 · all targets · 0.10 px',
}


def read():
    data, model, smoke = [verify._read(FOLDER/(name+'.json'))
                          for name in ('summary', 'model', 'smoke')]
    count, n, base = verify._validate(data)
    verify.check_smoke(data, smoke)
    if (data['identity']['commit'] != REVIEW or count != 16 or n != 32
            or 'RTX 4090' not in data['identity']['versions']['device']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError('Unexpected 024 result provenance')
    return data, model, count, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    ns = verify.denominators(record)
    if (record['study'] != '024' or record['base'] != cfg['base']+cfg['stride']*i
            or record['per_condition'] != cfg['machines']
            or record['comparisons'] != cfg['machines']*ex.comparisons('024')
            or ex.fingerprint(record['core']) != data['block_digests'][i]
            or ns != data['block_denominators'][i]
            or any(100*abs(x-y)>n for x, y, n in zip(record['scores'], data['block_scores'][i], ns))):
        raise ValueError(f'Block {i} outside the declared tolerances')
    if i == 0:
        return verify.model_difference(model, record['model'])


def render(trace, data):
    # Recover coefficients from the displayed fitted curve alone. This is
    # presentation-only and takes place after scoring. A failed reconstruction
    # is a replay error, never a reason to change which model won.
    z = np.arange(33)/32
    for world in trace['worlds']:
        for p in world['probes']:
            if not p['winner'].startswith('G'):
                continue
            names = p['winner'].split(' + ')
            design = np.stack([trace['operators'][int(k[1:])-1]['curve'] for k in names], axis=1)
            w = np.linalg.lstsq(design, p['after']-z, rcond=None)[0]
            np.testing.assert_allclose(z+design @ w, p['after'], atol=1e-8)
            p['weights'] = dict(zip(names, w.tolist()))
    for t in range(4):
        hits = sum(w['probes'][t]['hits'] for w in trace['worlds'])
        pos = data['score_columns'].index(f'after{t+1}/active')
        if hits != data['block_scores'][0][pos]:
            raise ValueError('Replay and publication disagree on the displayed hits')
    scores = [dict(metric=title, rates=data['rates'][group]) for group, title in LABELS.items()]
    payload = json.dumps(dict(trace, scores=scores), separators=(',', ':'), allow_nan=False)
    page = (HERE/'scientist-lab.html').read_text(encoding='utf-8')
    head, tail = page.split(MARKER)
    return head + MARKER + payload.replace('<', r'\u003c') + '</script>' + tail.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--all', action='store_true', help='Verify all 16 blocks before writing')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Please use a new output path')
    data, model, count, n, base = read()
    trace = {}
    for i in range(count if args.all else 1):
        record, _ = ex.block('024', base+i*100, n, trace=trace if i == 0 else None)
        compare(data, model, i, record)
        print('Checked block', i, flush=True)
    html = render(trace, data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(html)


if __name__ == '__main__':
    main()
