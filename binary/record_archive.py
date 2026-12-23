"""Rebuild the 026 replay after checking the published result and seeded block.

    python binary/record_archive.py --out runs/archive.html
    python binary/record_archive.py --all --out runs/archive-full.html
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from archive_memory import Archive

import archive_experiment as ex
import archive_verify as verify


HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent/'results'/'026-equation-archive'
REVIEW = '757a444d3a04435a8e33ac1c0187bcbd0f56a165'
MARKER = '<script type="application/json" id="tape">'
LABELS = {
    'first_return': 'First probe · returning',
    'first_changed': 'First probe · changed',
    'first_active': 'First probe · current',
    'first_novel': 'First probe · unfamiliar',
    'first_all': 'First probe · all',
    'second_return': 'Second probe · returning',
    'second_changed': 'Second probe · changed',
    'goal_return': 'Goal · returning',
    'goal_changed': 'Goal · changed',
    'goal_active': 'Goal · current',
    'goal_novel': 'Goal · unfamiliar',
    'goal_all': 'Goal · all',
    'precise_return': 'Goal within 0.025 px · returning',
}


def read():
    data, model, smoke = [verify._read(FOLDER/(name+'.json'))
                          for name in ('summary', 'model', 'smoke')]
    count, n, base = verify._validate(data)
    verify.check_smoke(data, smoke)
    if (data['identity']['commit'] != REVIEW or count != 16 or n != 256
            or 'RTX 4090' not in data['identity']['versions']['device']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError('Unexpected 026 result provenance')
    Archive.restore(model)
    return data, model, count, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    ns = verify.denominators(record)
    if (record['study'] != '026' or record['base'] != cfg['base']+cfg['stride']*i
            or record['per_condition'] != cfg['machines']
            or record['comparisons'] != cfg['machines']*ex.comparisons('026')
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
    tests = trace['tests']
    if [t['t'] for t in tests] != list(range(1, 257)):
        raise ValueError('Incomplete tests')

    def check(key, values):
        if counts[key] != sum(values):
            raise ValueError('Replay disagrees on '+key)

    for kind in ex.scene.KINDS:
        rows = [row for row in tests if row['kind'] == kind]
        if len(rows) != 64:
            raise ValueError('Incomplete group')
        for a in ex.ARMS:
            check('first_'+kind+'/'+a, (row['hits'][a] for row in rows))
        check('use1_'+kind+'/gate', (row['accepted'] for row in rows))
        check('use2_'+kind+'/gate', (row['second'] for row in rows))
        check('harm1_'+kind+'/gate', (row['hits']['gate']+7 <= row['hits']['active']
                                      for row in rows))
        for name, tol in [('goal', .10), ('precise', .025)]:
            check(name+'_'+kind+'/gate', (abs(row['actual']-row['target']) <= tol for row in rows))

    summary = [dict(metric=title, rates=data['rates'][group]) for group, title in LABELS.items()]
    payload = json.dumps(dict(events=events, tests=tests, summary=summary),
                         separators=(',', ':'), allow_nan=False)
    page = (HERE/'archive-lab.html').read_text(encoding='utf-8')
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
        record, _ = ex.block('026', base+i*100, n, trace=trace if i == 0 else None)
        compare(data, model, i, record)
        print('Checked block', i, flush=True)
    html = render(trace, data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(html)


if __name__ == '__main__':
    main()
