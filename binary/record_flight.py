"""Rebuild the motion viewer with the three review samples for 050–052.

With --review, also check one preassigned block of the other six studies.
The 051 ratio is an exploratory calculation from the same review sample.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from glide_verify import _read
from pend_experiment import SUITE
import pend_swing as swing
import pend_discover as local
import study_review as review
import trio_balance as rig

PIN = '6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b'
HERE = Path(__file__).resolve().parent
MARKER = '<script type="application/json" id="tape">'
SLUGS = [
    "045-detect-change",
    "046-adapt-balance",
    "047-transfer-update",
    "048-launch",
    "049-capture",
    "050-swing-hold",
    "051-discover-dynamics",
    "052-blind-balance",
    "053-transfer-geometry"
]
TABLE = [
    ('Detect a load change', 'Correct decision', 'correct', 'robust', 'Capped error',
     'empirical', 'Data only', 'Shoves can look like a new load. The first detector knows the mechanics.'),
    ('Update during balance', 'Settled after a change', 'changed', 'adaptive', 'Update',
     'stale', 'Frozen', 'Both start with the same calibration. The update can revise the payload once.'),
    ('Unfamiliar changes', 'Settled after a change and shove', 'changed_push', 'adaptive', 'Update',
     'stale', 'Frozen', 'The event timing and size of the load change differ from the previous test.'),
    ('Swing from rest', 'Upright at 2.8 seconds', 'entry', 'track', 'Tracking',
     'open', 'Fixed launch', 'Both use a supplied demonstration. Only tracking corrects errors during launch.'),
    ('Catch the pendulum', 'Held for the first 0.4 seconds', 'capture', 'library', 'Library',
     'nominal', 'Nominal', 'The library chooses one of 16 models from a noisy calibration.'),
    ('Swing up and settle', 'Settled at 4.8 seconds', 'settle', 'library', 'Library',
     'fit', 'Fitted physics', 'Half the trials include a shove. The fitted controller knows the equations.'),
    ('Identify nonlinear terms', 'Exact terms in both equations', 'terms', 'sparse', 'Sparse',
     'dense', 'Dense', 'Both choose among supplied functions. Keeping extra terms fails this test.'),
    ('Learn local motion', 'Settled at 4 seconds', 'settle', 'learned', 'Learned',
     'nominal', 'Nominal', 'Only the learned model fits all 20 coefficients to noisy observations on this arm.'),
    ('Change the lengths', 'Settled at 4 seconds', 'settle', 'adapted', 'Prior fit',
     'target', 'Fresh fit', 'Both see the same 32 short trials. The first also has a fit from the original lengths.'),
]


def example(study, trace, i):
    launch = study == '050'
    start, shove = (swing.T, swing.KICK_AT) if launch else (0, rig.KICK_AT)
    params = np.array(trace['truth'][i])
    kick = trace['kick'][i]
    policies = {}
    for method, paths in trace['paths'].items():
        if method == 'swapped':
            continue
        path = np.array(paths[i])
        torque = np.array(trace['actions'][method][i])
        angles = swing.tilt(path)
        fast = (swing.speed(path) > swing.SPEED_LIMIT) & launch
        failed = fast | ((angles > rig.FALL) & (np.arange(len(path)) >= start))
        stop = int(failed.argmax()) if failed.any() else None
        live = ~np.maximum.accumulate(failed)
        settled = bool(live[-1] and angles[-50:].max() <= rig.SETTLE)
        if (trace['balanced'][method][i] != live[-1] or trace['settled'][method][i] != settled
                or launch and trace['overspeed'][method][i] != fast.any()
                or not np.isin(torque, rig.TORQUES).all() or np.any(torque[~live[:-1]])):
            raise ValueError('Invalid status or torque')
        if launch:
            future = rig.step(params, path[:-1], torque)
        else:
            future = local.step(params, local.LENGTHS, path[:-1], torque)
        if live[shove-1]:
            future[shove-1, 2:] += kick
        future[~live[:-1]] = path[:-1][~live[:-1]]
        np.testing.assert_allclose(future, path[1:], atol=1e-10, rtol=0.)
        policies[method] = dict(path=path[:, :2].round(8).tolist(), torque=torque.tolist(),
                                stop=stop, balanced=bool(live[-1]), settled=settled,
                                overspeed=bool(fast.any()))
    return dict(study=study, index=i+1, mass=float(params[0]), kick=kick, policies=policies)


def examples(study, trace):
    """Illustrate both outcomes. Do not use these four selected trials for rates."""
    main = 'library' if study == '050' else 'learned'
    for hit in (False, True):
        for success in (True, False):
            i = next(i for i, kick in enumerate(trace['kick'])
                     if any(kick) == hit and trace['settled'][main][i] == success)
            yield example(study, trace, i)


def coupling(trace):
    """Post hoc test of a coefficient relation in the shoulder numerator."""
    a, b = [trace['terms'].index(k) for k in ('vw sin(r)', 'w² sin(r)')]
    weights = np.array(trace['law'])[:, :, 0]
    ratio = np.divide(weights[:, a], weights[:, b], out=np.zeros(len(weights)), where=weights[:, b] != 0)
    return dict(n=len(weights), absent=int(np.sum(weights[:, b] == 0)), median=float(np.median(ratio)),
                within_10_percent=int(np.sum(abs(ratio-2.) <= .2)))


def assemble(summaries, traces):
    studies = []
    for slug, fields in zip(SLUGS, TABLE, strict=True):
        number = slug[:3]
        summary = summaries[number]
        if summary['identity']['settings']['study'] != number:
            raise ValueError('Mislabeled study')
        title, metric, group, a, left, b, right, note = fields
        rates = summary['rates'][group]
        studies.append(dict(number=number, slug=slug, title=title, metric=metric, name=left,
                            rate=rates[a], control=right, baseline=rates[b], note=note))
    g = traces['052']['gravity']
    points = [dict(truth=t, mechanical=x, calibrated=y) for t, x, y in zip(
        g['test'], g['absolute']['mechanical'], g['absolute']['calibrated'], strict=True)]
    worlds = [w for study in ('050', '052') for w in examples(study, traces[study])]
    laws = traces['051']
    ids = [laws['terms'].index(k) for k in ('vw sin(r)', 'w² sin(r)')]
    weights = np.array(laws['law'])[:, ids, 0]
    if not np.all(weights[:, 1]):
        raise ValueError('Coefficient ratio is undefined')
    return dict(dt=rig.DT, studies=studies, worlds=worlds, gravity=points, weights=weights.tolist())


def build(all_studies=False):
    summaries, traces = {}, {}
    for slug in SLUGS:
        folder, study = HERE.parent/'results'/slug, slug[:3]
        data = [_read(folder/(key+'.json')) for key in ('summary', 'smoke', 'model')]
        if all_studies or study in ('050', '051', '052'):
            trace = traces.setdefault(study, {}) if study in ('050', '051', '052') else None
            info = review.verify(SUITE, folder, study=study, commit=PIN, peer=True, trace=trace)
            if study == '051':
                info['exploratory_coupling'] = coupling(trace)
            print(json.dumps(info), flush=True)
        else:
            review.validate(SUITE, *data, commit=PIN)
        summaries[study] = data[0]
    return assemble(summaries, traces)


def render(tape):
    payload = json.dumps(tape, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    before, rest = (HERE/'flight-lab.html').read_text(encoding='utf-8').split(MARKER)
    return before+MARKER+payload+'</script>'+rest.split('</script>', 1)[1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output path')
    result = render(build(args.review))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        f.write(result)
