"""Reconstruct the swing lab with the preselected review samples.

With --review, also replay one block each from 054 and 056. The other studies
supply the interaction scatterplot (055) and the trial recordings (057–058).
"""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

import free_control as ctrl
from free_experiment import SUITE
from glide_verify import _read
import study_review as review


PIN = '7ed01f4d68e6256d460dbd976a3af827c3f3e265'
HERE = Path(__file__).resolve().parent
MARKER = '<script type="application/json" id="tape">'
SLUGS = [
    "054-mine-relations",
    "055-design-probes",
    "056-discover-equations",
    "057-swing-without-demo",
    "058-transfer-equations"
]
TABLE = [
    ('Mine coefficient ratios', 'Correct among the top 16', 'precision',
     'pooled', 'Across bodies', 'single', 'Single body',
     'A separate evaluator checks each proposed ratio against exact mechanics.'),
    ('Choose a probe', 'Velocity effect within 10%', 'velocity',
     'targeted', 'Targeted', 'uniform', 'Random',
     'Both methods collect 64 more observations. Tests use new states with a folded elbow.'),
    ('Find equations', 'All numerator terms correct', 'support',
     'sparse', 'Sparse', 'dense', 'Dense',
     'Extra terms count as errors even when the prediction is accurate.'),
    ('Plan a swing', 'Swung up and settled', 'settle',
     'learned', 'Learned feedback', 'open', 'Fixed launch',
     'Both follow the same self-planned swing. Fixed launch gets feedback only at handoff.'),
    ('Change the rods', 'Swung up and settled', 'settle',
     'refit', 'Refitted', 'frozen', 'Unchanged',
     'Refitting keeps the original terms and uses 160 observations on the changed arm.'),
]
FRAME = np.dtype([('angles', '<i2', 2), ('torque', 'i1')])


def motion(path, commands=None):
    """Encode angles to 0.0001 rad, retaining the discrete motor input exactly."""
    row = np.zeros(len(path), dtype=FRAME)
    angles = np.arctan2(np.sin(path[:, :2]), np.cos(path[:, :2]))
    row['angles'] = np.rint(angles*10000)
    if commands is not None:
        row['torque'][:-1] = np.rint(np.asarray(commands)*4)
        np.testing.assert_array_equal(row['torque'][:-1]/4, commands)
    np.testing.assert_allclose(row['angles']/10000, angles, rtol=0., atol=.000050001)
    return b64encode(row.tobytes()).decode('ascii')


def check_trace(study, tr):
    """Test every physical step, including pre-shove failures and freeze after loss."""
    n = len(tr['system'])
    params, lengths = np.array(tr['truth']), np.array(tr['lengths'])
    np.testing.assert_array_equal(tr['system'], np.repeat(np.arange(n//4), 4))
    np.testing.assert_array_equal(np.any(tr['kick'], axis=1), np.arange(n) % 4 >= 2)
    keys = ctrl.METHODS[study]
    assert set(tr['paths']) == set(keys)
    for name in keys:
        path, u = np.array(tr['paths'][name]), np.array(tr['actions'][name])
        np.testing.assert_array_equal(path[:, 0], np.tile(ctrl.DOWN, (n, 1)))
        assert np.isin(u, ctrl.plan.TORQUES).all() and np.isfinite(path).all()
        # Check the speed limit before as well as after applying the impulse.
        nxt = ctrl.plant.step(params[:, None], lengths[:, None], path[:, :-1], u)
        bad = ctrl.speed(nxt) > ctrl.SPEED_LIMIT
        j = ctrl.SHOVE-1
        nxt[:, j, 2:] += (~bad[:, :j+1].any(1))[:, None]*np.array(tr['kick'])
        bad |= ctrl.speed(nxt) > ctrl.SPEED_LIMIT
        fail = bad | ((np.arange(1, ctrl.TOTAL+1) >= ctrl.T) & (ctrl.tilt(nxt) > ctrl.FALL))
        stop = np.where(fail.any(1), fail.argmax(1)+1, ctrl.TOTAL+1)
        np.testing.assert_array_equal(stop, tr['stop'][name])
        mask = np.arange(ctrl.TOTAL) >= stop[:, None]
        assert not u[mask].any()
        nxt[mask] = path[:, :-1][mask]
        np.testing.assert_allclose(nxt, path[:, 1:], atol=1e-10, rtol=0.)
        np.testing.assert_array_equal((bad & ~mask).any(1), tr['overspeed'][name])
        held = stop > ctrl.TOTAL
        settled = held & (ctrl.tilt(path[:, -50:]).max(1) <= ctrl.SETTLE)
        np.testing.assert_array_equal(held, tr['balanced'][name])
        np.testing.assert_array_equal(settled, tr['settled'][name])
    np.testing.assert_array_equal(np.array(tr['paths']['no_hold'])[:, :ctrl.T+1],
                                  np.array(tr['paths'][keys[0]])[:, :ctrl.T+1])
    assert not np.any(np.array(tr['actions']['no_hold'])[:, ctrl.T:])
    assert not np.any(tr['actions']['passive'])


def worlds(study, tr):
    check_trace(study, tr)
    for i, body in enumerate(tr['system']):
        policies = {}
        for k in ctrl.METHODS[study]:
            stop = tr['stop'][k][i]
            policies[k] = dict(motion=motion(np.array(tr['paths'][k][i]), tr['actions'][k][i]),
                               stop=None if stop > ctrl.TOTAL else stop,
                               **{field: tr[field][k][i] for field in ('balanced', 'settled', 'overspeed')})
        yield dict(study=study, index=i+1, system=body+1, mass=tr['truth'][i][0], kick=tr['kick'][i],
                   lengths=tr['lengths'][i], reference=motion(np.array(tr['reference'][body])),
                   policies=policies)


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
    points = traces['055']['chosen']
    probes = {k: np.array(points[k][0])[:, 2:4].round(6).tolist() for k in ('targeted', 'uniform')}
    factor = summaries['054']['totals']['factor_two']['pooled']
    return dict(dt=ctrl.plan.DT, studies=studies,
                worlds=[w for s in ('057', '058') for w in worlds(s, traces[s])],
                factor=dict(hits=factor['correct'], blocks=factor['n']), probes=probes)


def build(all_studies=False):
    summaries, traces, models, samples = {}, {}, {}, {}
    for slug in SLUGS:
        folder, s = HERE.parent/'results'/slug, slug[:3]
        if all_studies or s in ('055', '057', '058'):
            info = review.verify(SUITE, folder, study=s, commit=PIN, peer=True,
                                 trace=traces.setdefault(s, {}))
            samples[s] = info
            print(json.dumps(info), flush=True)
        else:
            data = [_read(folder/(key+'.json')) for key in ('summary', 'smoke', 'model')]
            review.validate(SUITE, *data, commit=PIN)
        summaries[s] = _read(folder/'summary.json')
        models[s] = _read(folder/'model.json')
    if all_studies:
        from swing_audit import notes
        stats = notes(summaries, models, traces)
        print(json.dumps(dict(commit=PIN, peer_samples=samples, statistics=stats)), flush=True)
    return assemble(summaries, traces)


def render(tape):
    payload = json.dumps(tape, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    before, rest = (HERE/'swing-lab.html').read_text(encoding='utf-8').split(MARKER)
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
