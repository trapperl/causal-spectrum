"""Build the 044 replay from the independent review sample, once per study.

Use --review to also replay the second sample of each of 035–043.  Without it
the other nine studies supply only the audited statistics for the table.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from glide_verify import _read
import trio_balance as pendulum
import trio_verify as audit


PIN = '88c6212ce97470f43b618191bca68f571a614ad8'
HERE = Path(__file__).resolve().parent
MARKER = '<script type="application/json" id="tape">'
SLUGS = [
    "035-shifted-decay",
    "036-quartic-laws",
    "037-challenge-law",
    "038-coupled-arm",
    "039-midcourse-recovery",
    "040-competing-probes",
    "041-decay-memory",
    "042-predictive-trust",
    "043-integrated-control",
    "044-double-pendulum"
]
TABLE = [
    ('Decay after a shift', 'Joint recovery', 'joint', 'learned', 'Search',
     'determinant', 'Determinant', 'The geometric method estimates a linear map from observations.'),
    ('Quartic laws', 'Exact certification', 'proved', 'quartic', 'Full search',
     'small', 'Small search', 'Both methods use the same multiplier grid. Every equation is checked exactly.'),
    ('Testing a law', 'Detect a limit and retain its clean twin', 'joint', 'energy', 'Energy',
     'motion', 'Motion', 'Both choose a single direction for an equally large release.'),
    ('Two-joint arm', 'Successful stop', 'goal', 'learned', 'Fitted',
     'nominal', 'Nominal', 'Both joints must reach their angle and speed targets.'),
    ('Midcourse recovery', 'Successful stop after a push', 'goal_hit', 'replan', 'Replan',
     'open', 'Open loop', 'The controller can revise the second half of its plan once.'),
    ('Competing probes', 'Identify the correct joint model', 'identify', 'direction', 'Targeted',
     'trace', 'Total sensitivity', 'All candidate probes have the same duration and squared torque.'),
    ('Checking memory', 'Recognize a returning arm or a change', 'recognize', 'combined', 'With decay',
     'passive', 'Without decay', 'Both gates get the same observations, including a free swing.'),
    ('Choosing a predictor', 'Angle within 0.005 rad', 'tight', 'route', 'Selector',
     'raw_route', 'Sensor selector', 'The sensor selector learns a correction without JEPA features.'),
    ('Integrated controller', 'Angle within 0.005 rad', 'tight', 'route', 'Integrated',
     'standalone', 'Standalone', 'The standalone selector chooses between memory and physics.'),
    ('Double inverted pendulum', 'Settled after a shove with the original load', 'same_kick',
     'learned', 'Fitted', 'nominal', 'Nominal', 'Includes falls before the shove. Try a changed load above.'),
]


def examples(trace):
    """Take the first two occurrences per stratum, irrespective of success."""
    worlds = []
    for changed in (False, True):
        for hit in (True, False):
            idx = [i for i, z in enumerate(trace['changed'])
                   if z == changed and any(trace['kick'][i]) == hit]
            if len(idx) != len(trace['changed'])//4 or len(idx) < 2:
                raise ValueError('Unbalanced recording')
            for i in idx[:2]:
                w = {k: trace[k][i] for k in ('truth', 'calibration', 'fit', 'kick', 'changed')}
                plans = {}
                for method in pendulum.POLICIES:
                    path = np.asarray(trace['paths'][method][i])
                    torque = np.asarray(trace['actions'][method][i])
                    balanced, settled = [trace[k][method][i] for k in ('balanced', 'settled')]
                    angles = pendulum.tilt(path)
                    live = np.maximum.accumulate(angles) <= pendulum.FALL
                    if (balanced != live[-1] or settled != (balanced and angles[-50:].max() <= pendulum.SETTLE)
                            or not np.isin(torque, pendulum.TORQUES).all() or np.any(torque[~live[:-1]])):
                        raise ValueError('Outcome or command mismatch')
                    # Check the actual nonlinear step and the timing of the hidden impulse.
                    future = pendulum.step(np.array(w['truth']), path[:-1], torque)
                    future[pendulum.KICK_AT-1, 2:] += w['kick']
                    future[~live[:-1]] = path[:-1][~live[:-1]]
                    np.testing.assert_allclose(future, path[1:], atol=1e-11, rtol=0.)
                    plans[method] = dict(path=path.round(10).tolist(), torque=torque.tolist(),
                                         balanced=balanced, settled=settled)
                worlds.append(dict(index=i+1, policies=plans, **w))
    return worlds


def build(review=False):
    summaries, trace = {}, {}
    for slug in SLUGS:
        folder = HERE.parent/'results'/slug
        number = slug[:3]
        if review or number == '044':
            info = audit.verify(folder, commit=PIN, peer=True, trace=trace if number == '044' else None)
            print(json.dumps(info), flush=True)
        else:
            data = [_read(folder/(key+'.json')) for key in ('summary', 'smoke', 'model')]
            audit.validate(*data, commit=PIN)
        summaries[number] = _read(folder/'summary.json')
    return assemble(summaries, examples(trace))


def assemble(summaries, worlds):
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
    return dict(dt=pendulum.DT, kickAt=pendulum.KICK_AT, limit=pendulum.FALL,
                torqueLimit=float(pendulum.TORQUES.max()), block=audit.peer_sample('044'),
                settleRule='Settled means both links stayed within 0.35 rad of vertical for the '
                           'full trial and within 0.08 rad over the final 50 readings.',
                worlds=worlds, studies=studies)


def render(tape):
    payload = json.dumps(tape, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    before, rest = (HERE/'balance-lab.html').read_text(encoding='utf-8').split(MARKER)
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
