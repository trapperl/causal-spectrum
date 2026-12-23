"""Verify two study batches and regenerate the self-contained 027–034 viewer."""
import argparse
import json
from pathlib import Path

import batch_experiment as ex
import batch_math
import batch_verify as check


HERE = Path(__file__).resolve().parent
PIN = 'a72a3a4a6eeab89e770906f501736038e8255194'
SLUGS = ('027-composition', '028-joint-dynamics', '029-invariants', '030-identity-check',
         '031-arm-jepa', '032-joint-memory', '033-probe-budget', '034-directional-probes')
ARM = ('028', '032', '033')
MARKER = '<script type="application/json" id="tape">'
CONTENT = {
    '027': ('Learning a combination rule',
            'Infer how two response curves interact, then try fresh pairs. Simple measures how often an additive control stayed additive.',
            [('transfer', 'New pairs'), ('support', 'Correct terms'), ('simple', 'Simple controls')]),
    '028': ('Identifying the arm',
            'Learn three coefficients from 0.64 seconds of motion. Compare with the same planner using other assumptions. Lower is better for large misses.',
            [('goal', 'Goal success'), ('precise', 'Precise stop'), ('large_miss', 'Large miss')]),
    '029': ('Finding an invariant',
            'Look for a quantity that stays constant on new trajectories. Reject a matched system with damping. Joint requires both decisions.',
            [('joint', 'Joint success'), ('shape', 'Correct shape'), ('compact', 'Compact on rotations')]),
    '030': ('Checking exact identities',
            'Generate a quadratic from observations. Check every coefficient using the given motion rule. Compare with sampling on near misses.',
            [('proved', 'Certified'), ('reject', 'Reject altered motion'),
             ('changed_coefficient', 'Reject edited law')]),
    '031': ('Physics and a JEPA',
            'Predict four possible terminal angles. Extreme loads are lighter or heavier than any training arm. Residual predicts a correction to the fitted physical model.',
            [('extreme', 'Extreme · 0.025 rad'), ('tight', 'All · 0.005 rad'), ('choose', 'Best action')]),
    '032': ('Testing motor memory',
            'Compare a stored law with new readings. Harm means a fresh fit would have succeeded and recall missed. Lower harm is better.',
            [('goal_return', 'Goal on returns'), ('goal_changed', 'Goal after change'),
             ('harm_changed', 'Harm after change')]),
    '033': ('Paying for evidence',
            'The adaptive controller asks for an extra measurement when memory disagrees. Random gets exactly the same total budget.',
            [('goal', 'Goal success'), ('extra', 'Extra probe'), ('utility', 'Utility')]),
    '034': ('Choosing a revealing push',
            'Both possible arms look identical at rest. Pick a test to distinguish the two candidates, then forecast new motions.',
            [('identify', 'Identify'), ('load', 'Payload'), ('drag', 'Friction')]),
}


def read(study):
    folder = HERE.parent/'results'/SLUGS[ex.STUDIES.index(study)]
    data, model, smoke = [check._read(folder/(s+'.json')) for s in ('summary', 'model', 'smoke')]
    count, n, base = check._validate(data)
    check.check_smoke(data, smoke)
    meta = data['identity']
    if (meta['commit'] != PIN or meta['settings']['study'] != study or count != 16 or n != 128
            or 'RTX 4090' not in meta['versions']['device']
            or ex.fingerprint(model) != data['model_digest']):
        raise ValueError('Unexpected provenance for '+study)
    if study == '030' and batch_math.verify_proof(model) != model['proved']:
        raise ValueError('Invalid certificate status')
    return data, model, count, n, base


def compare(data, model, i, record):
    cfg = data['identity']['settings']
    study = cfg['study']
    ns = check.denominators(record)
    if (not check.matches(record, study, cfg['base']+cfg['stride']*i, cfg['machines'])
            or ex.fingerprint(record['core']) != data['block_digests'][i]
            or ns != data['block_denominators'][i]
            or any(100*abs(x-y) > n for x, y, n in zip(record['scores'], data['block_scores'][i], ns))):
        raise ValueError(f'{study} block {i} exceeds replay tolerance')
    if i == 0:
        return check.model_difference(model, record['model'])


def example(study, obj):
    if study not in ('027', '029', '030'):
        return ''
    def term(a, b):
        return (['', 'u', 'u²', 'u³', 'u⁴', 'u⁵'][a]+['', 'v', 'v²', 'v³', 'v⁴', 'v⁵'][b])
    names = ([term(*ab) for ab in obj['terms']] if study == '027' else ['x²', 'xy', 'y²', 'x', 'y'])
    parts = []
    for name, w in zip(names, obj['weights']):
        if w:
            sign = '− ' if w < 0 else '+ ' if parts else ''
            parts.append(sign+f'{abs(w):.4g}'+name)
    prefix = {'027': 'Coupling', '029': 'Candidate invariant', '030': 'Proposed identity'}[study]
    state = ''
    if study == '030':
        state = ' · Exact check passed' if obj['proved'] else ' · Exact check failed'
    return prefix+' · '+' '.join(parts)+state


def render(data, models, traces):
    studies = []
    display = {}
    for study, slug in zip(ex.STUDIES, SLUGS):
        d = data[study]
        title, description, labels = CONTENT[study]
        metrics = [dict(name=label, rates=d['rates'][g]) for g, label in labels]
        studies.append(dict(number=study, slug=slug, title=title, description=description,
                            example=example(study, models[study]), metrics=metrics))
        if study in ARM:
            worlds = traces[study]['worlds']
            if len(worlds) != 128:
                raise ValueError('Missing rollout')
            recorded = dict(zip(d['score_columns'], d['block_scores'][0]))
            for a in d['rates']['goal']:
                hits = sum(w['arms'][a]['hit'] for w in worlds)
                if hits != recorded['goal/'+a]:
                    raise ValueError('Published goal counts disagree with playback')
            display[study] = dict(worlds=worlds[:16])
    payload = json.dumps(dict(studies=studies, traces=display), separators=(',', ':'), allow_nan=False)
    page = (HERE/'batch-lab.html').read_text(encoding='utf-8')
    head, tail = page.split(MARKER)
    return head+MARKER+payload.replace('<', r'\u003c')+'</script>'+tail.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--all', action='store_true', help='Recompute all 128 blocks on CPU')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output file')
    data, models, traces = {}, {}, {}
    for s in ex.STUDIES:
        data[s], models[s], count, n, base = read(s)
        traces[s] = {}
        for i in range(count if args.all else 1):
            row, _ = ex.block(s, base+100*i, n, trace=traces[s] if i == 0 else None)
            compare(data[s], models[s], i, row)
        print('Verified', s, flush=True)
    page = render(data, models, traces)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf-8') as f:
        f.write(page)


if __name__ == '__main__':
    main()
