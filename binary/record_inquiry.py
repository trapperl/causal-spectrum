"""Check published 019–023 scores and optionally replay the equation explorer.

    python binary/record_inquiry.py
    python binary/record_inquiry.py --out runs/equations.html
    python binary/record_inquiry.py --all
"""
import argparse
import json
from pathlib import Path

import inquiry_experiment as ex
import inquiry_verify as verify


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'results'
SLUGS = {'019': 'hybrid-memory', '020': 'learned-curiosity', '021': 'equation-discovery',
         '022': 'structure-transfer', '023': 'jepa-attachment'}
REVIEW = 'cfdc1c9900b079d2ef85d2c49812e56d1571fc74'
PANELS = {
    '019': ('Learning during pursuit', 'last_three', 'Within one pixel during the first 14 commands of each of the last three changes.'),
    '020': ('Learning when to probe', 'changed', 'Time within one pixel of the goal in changing worlds.'),
    '021': ('Hidden equations', 'supported', 'Within one pixel after eight commands in the 384 worlds with representable added forces.'),
    '022': ('Transfer to related worlds', 'supported', 'Eight-step accuracy within one pixel on representable additions, with 28 target commands.'),
    '023': ('JEPA attachment', 'precise', 'Four-step endpoints within a quarter pixel over all four thrust options.'),
}
MARKER = '<script type="application/json" id="tape">'


def read(study):
    folder = ROOT / (study+'-'+SLUGS[study])
    data, smoke, model = [verify._read(folder / (key+'.json'))
                          for key in ('summary', 'smoke', 'model')]
    count, n, base = verify._validate(data)
    identity = data['identity']
    if (identity['settings']['study'] != study or count != 16 or identity['commit'] != REVIEW
            or smoke['identity'] != identity or smoke['status'] != 'ready'
            or smoke['cuda_cpu_comparisons'] != 8*ex.comparisons(study)
            or smoke['parity_comparisons'] != smoke['cuda_cpu_comparisons']
            or identity['settings']['profile'] != 'overnight'
            or 'RTX 4090' not in identity['versions']['device']
            or smoke['smoke_digest'] != verify._read(HERE/'inquiry-results'/'cpu.json')['digest']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError(f'Invalid provenance for study {study}')
    return data, model, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    ns = verify.denominators(record)
    if (record['study'] != cfg['study'] or record['base'] != cfg['base']+cfg['stride']*i
            or record['per_condition'] != cfg['machines']
            or record['comparisons'] != cfg['machines']*ex.comparisons(cfg['study'])
            or ex.fingerprint(record['core']) != data['block_digests'][i]
            or ns != data['block_denominators'][i]
            or any(100*abs(x-y)>n for x,y,n in zip(record['scores'], data['block_scores'][i], ns))):
        raise ValueError(f'CPU block {i} outside the declared tolerances')
    if i == 0:
        return verify.model_difference(model, record['model'])



def panel(study, data):
    title, key, metric = PANELS[study]
    return dict(study=study, title=title, metric=metric, scores=data['rates'][key])


def render(tape):
    page = (HERE/'inquiry-lab.html').read_text(encoding='utf-8')
    head, tail = page.split(MARKER)
    payload = json.dumps(tape, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return head + MARKER + payload + '</script>' + tail.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Rebuild all 512 equations and save a new HTML file')
    parser.add_argument('--all', action='store_true', help='Recompute every block in all studies')
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error('Choose a new output file')
    tape = dict(equations=[], studies=[])
    for study in SLUGS:
        data, model, n, base = read(study)
        p = panel(study, data)
        print(study, p['metric'], p['scores'], flush=True)
        tape['studies'].append(p)
        if args.all or (args.out and study == '021'):
            for i in range(16):
                trace = {} if study == '021' else None
                record, _ = ex.block(study, base+100*i, n, trace=trace)
                compare(data, model, i, record)
                if trace is not None:
                    tape['equations'].extend(trace['equations'])
                print(study, 'verified block', i, flush=True)
    if args.out:
        html = render(tape)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf-8') as f:
            f.write(html)


if __name__ == '__main__':
    main()
