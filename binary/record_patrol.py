"""Inspect the five confirmed studies and optionally rebuild the dashboard on CPU.

    python binary/record_patrol.py
    python binary/record_patrol.py --out runs/patrol.html
"""
import argparse
import json
from pathlib import Path

import patrol_experiment as ex
import patrol_verify as verify


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'results'
SLUGS = {'014': 'autonomous-patrol', '015': 'probe-cost', '016': 'regime-memory',
         '017': 'false-recall', '018': 'visual-patrol'}
REVIEW = '0056c069b75333095ac8aa23f6478eed0c4dc9de'
MARKER = '<script type="application/json" id="tape">'


def read(study):
    folder = ROOT / (study+'-'+SLUGS[study])
    data, smoke, model = [verify._read(folder / (key+'.json'))
                          for key in ('summary', 'smoke', 'model')]
    count, n, base = verify._validate(data)
    identity = data['identity']
    if (identity['settings']['study'] != study or count != 16 or identity['commit'] != REVIEW
            or smoke['identity'] != identity or smoke['status'] != 'ready'
            or smoke['cuda_cpu_comparisons'] != 4*ex.COMPARISONS
            or smoke['smoke_digest'] != verify._read(HERE/'patrol-results'/'cpu.json')['digest']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError(f'Invalid provenance for study {study}')
    return data, model, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    ns = verify.denominators(record)
    if (record['study'] != cfg['study'] or record['base'] != cfg['base']+cfg['stride']*i
            or record['per_condition'] != cfg['machines']
            or record['comparisons'] != cfg['machines']*ex.COMPARISONS
            or ex.fingerprint(record['core']) != data['block_digests'][i]
            or ns != data['block_denominators'][i]
            or any(100*abs(x-y)>n for x,y,n in zip(record['scores'], data['block_scores'][i], ns))):
        raise ValueError(f'CPU block {i} outside the declared tolerances')
    if i == 0:
        return verify.model_difference(model, record['model'])


def show(data):
    study, r = data['identity']['settings']['study'], data['rates']
    print(study, '  Changed%   Probes%   Reached%   Forecast%   Last three%')
    for arm in ex.ARMS:
        print(f" {arm:9} {100*r['changed'][arm]:6.2f}   {100*(1-r['free'][arm]):6.2f}"
              f"    {100*r['reached'][arm]:6.2f}      {100*r['forecast'][arm]:6.2f}"
              f"        {100*r['last_three'][arm]:6.2f}")
    print('  Reached includes all goals. Other columns cover changing worlds.')
    print('  Memory', r['bank'])
    for key in ('changed/adaptive-frozen', 'changed/adaptive-clock', 'changed/adaptive-full',
                'free/adaptive-full', 'changed/adaptive-passive', 'changed/memory-adaptive',
                'changed/memory-passive', 'last_three/memory-adaptive',
                'last_free/memory-adaptive', 'forecast/memory-frozen'):
        pair = data['paired'][key]
        print(f"  {key} {100*pair['gain']:+.2f} ± {100*pair['se']:.2f} pp")


def render(tape):
    page = (HERE/'patrol-lab.html').read_text(encoding='utf-8')
    head, tail = page.split(MARKER)
    payload = json.dumps(tape, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return head + MARKER + payload + '</script>' + tail.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write an offline HTML player to a new path')
    out = parser.parse_args().out
    if out and out.exists():
        parser.error('Choose a new output file')
    tape = {}
    for study, slug in SLUGS.items():
        data, model, n, base = read(study)
        show(data)
        if out:
            trace = {}
            record, _ = ex.block(study, base, n, trace=trace)
            compare(data, model, 0, record)
            tape[study] = dict(trace=trace, slug=slug, rates=data['rates'])
    if out:
        html = render(tape)
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open('x', encoding='utf-8') as f:
            f.write(html)


if __name__ == '__main__':
    main()
