"""Rebuild the 025 replay after checking the published result and seeded block.

    python binary/record_cumulative.py --out runs/cumulative.html
    python binary/record_cumulative.py --all --out runs/cumulative-full.html
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from cumulative_memory import restore

import cumulative_experiment as ex
import cumulative_verify as verify


HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent/'results'/'025-cumulative-library'
REVIEW = '911e2e73da1d9ef6f8b975d04279b0af708102fc'
MARKER = '<script type="application/json" id="tape">'
LABELS = {
    'panel4': 'Transfer at 128',
    'mix4': 'Unseen mixtures at 128',
    'stream5': 'New worlds · changed response',
    'late': 'New worlds · second half',
    'original7': 'First family before return',
    'returned': 'First two worlds on return',
    'recovery': 'Last 16 worlds on return',
    'original8': 'First family after return',
    'panel8': 'Transfer at 256',
    'unknown8': 'Unfamiliar family at 256',
}


def read():
    data, model, smoke = [verify._read(FOLDER/(name+'.json'))
                          for name in ('summary', 'model', 'smoke')]
    count, n, base = verify._validate(data)
    verify.check_smoke(data, smoke)
    if (data['identity']['commit'] != REVIEW or count != 16 or n != 256
            or 'RTX 4090' not in data['identity']['versions']['device']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError('Unexpected 025 result provenance')
    restore(model)
    return data, model, count, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    ns = verify.denominators(record)
    if (record['study'] != '025' or record['base'] != cfg['base']+cfg['stride']*i
            or record['per_condition'] != cfg['machines']
            or record['comparisons'] != cfg['machines']*ex.comparisons('025')
            or ex.fingerprint(record['core']) != data['block_digests'][i]
            or ns != data['block_denominators'][i]
            or any(100*abs(x-y)>n for x, y, n in zip(record['scores'], data['block_scores'][i], ns))):
        raise ValueError(f'Block {i} outside the declared tolerances')
    if i == 0:
        return verify.model_difference(model, record['model'])


def render(trace, data):
    events = trace['events']
    if [e['t'] for e in events] != list(range(1, 257)):
        raise ValueError('Incomplete replay')
    counts = dict(zip(data['score_columns'], data['block_scores'][0]))
    actions = Counter(e['action'] for e in events)
    if any(counts['events/'+a] != actions[a] for a in ex.GROUPS['events']):
        raise ValueError('Replay disagrees with recorded decisions')
    for j in range(8):
        stage = events[32*j:32*(j+1)]
        for arm in ex.ARMS:
            if sum(e['hits'][arm] for e in stage) != counts[f'stream{j+1}/{arm}']:
                raise ValueError('Replay disagrees with recorded forecasts')
    rates = data['rates']
    points = [dict(t=32*j, rates=rates[f'panel{j}'], mix=rates[f'mix{j}'],
                   original=rates[f'original{j}'],
                   speed={k: round(5-4*v, 7) for k, v in rates[f'saved{j}'].items()})
              for j in range(9)]
    summary = [dict(metric=title, rates=rates[group]) for group, title in LABELS.items()]
    details = verify._read(HERE/'cumulative-results'/'decomposition.json')
    curves = details['curves']
    for k, key in [('live', 'panel'), ('mixtures', 'mix')]:
        if curves[k]['rates'] != [rates[key+str(j)]['live'] for j in (0, 2, 4)]:
            raise ValueError('Follow-up data does not match the main experiment')
    payload = json.dumps(dict(events=events, checkpoints=points, summary=summary, curves=curves),
                         separators=(',', ':'), allow_nan=False)
    page = (HERE/'cumulative-lab.html').read_text(encoding='utf-8')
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
        record, _ = ex.block('025', base+i*100, n, trace=trace if i == 0 else None)
        compare(data, model, i, record)
        print('Checked block', i, flush=True)
    html = render(trace, data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(html)


if __name__ == '__main__':
    main()
