"""Show the same goal with a valid packet and with one hidden exception."""
import argparse
import json

import numpy as np

import spectrum_choice_worlds as env
from spectrum_conflict import suspects
import spectrum_demo as demo
from spectrum_endings import endings

SEED = 32640100


def example():
    results = {}
    for kind in ('valid', 'exception'):
        memory, truth, start, goal, count = env.setup(SEED, kind)
        w = memory.world('target')
        answer = w.pursue(start, goal, 32, lambda x, b: env.reply(truth, b, x),
                          reachable=True, allow_exception=True)
        choice, plan = answer.decision, answer.plan
        actual = demo._replay(truth, start, plan.commands)
        if not np.array_equal(actual, answer.forecast) or not np.array_equal(actual[-1], goal):
            raise ValueError('Example failed independent replay')
        row = dict(action=choice.action, reason=choice.reason, first_errors=choice.first.distance,
                   affected=choice.exposed, total_unknown=choice.unmeasured,
                   risk=[choice.risk_numerator, choice.risk_denominator], price=choice.price,
                   observations=count+answer.observed, certified=answer.certified,
                   commands=''.join(map(str, plan.commands)), actual_errors=0)
        if kind == 'exception':
            # Only after the decision, compare the suspects and query to the hidden map.
            snap = choice.model
            mismatch = suspects(snap.links, start, goal, 32) & ~snap.measured
            b, query = choice.query
            y, x, command = map(int, np.argwhere(snap.links != truth)[0])
            if (b != command or b != 1 or not query[y, x] or not answer.revised
                    or mismatch.sum() != 5 or mismatch[:, x, b].sum() != 5
                    or (query & mismatch[..., b]).sum() != 4
                    or endings(snap.links, goal, 6)):
                raise ValueError('The expected conflict changed')

            def rows(mask):
                return (1+np.flatnonzero(mask)).tolist()

            row.update(column=x+1, known=rows(snap.measured[:, x, b]),
                       suspects=rows(mismatch[:, x, b]), new=rows(query[:, x]),
                       error=y+1, questioned=int(query.sum()))
        results[kind] = row
    return results


def figure(data):
    good, bad = data['valid'], data['exception']
    ink, muted, teal, rust = '#142f45', '#425d74', '#006c62', '#b4491e'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="514" '
             'viewBox="0 0 1140 514" role="img">',
             '<title>One hidden error changed the decision</title>',
             '<desc>Five possible faults in one column led to a test that read four of '
             'the five and found the error. Both plans reached the goal.</desc>',
             '<rect width="1140" height="514" fill="#f7f9fc"/>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=16, color=ink, bold=400, anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{bold}" text-anchor="{anchor}">{text}</text>')

    label(38, 46, 'One hidden error changed the decision', 29, ink, 700)
    label(38, 77, 'Same start, reachable goal and five reset boards. Only the shared rule changed.', 17, muted)
    label(38, 119, 'Search longer', 19, teal, 700)
    label(222, 119, f'The initial plan missed {good["first_errors"]} cells. The map still allowed a solution.', 17)
    label(38, 152, 'Ask first', 19, rust, 700)
    label(222, 152, 'With one sign reversed, the map ruled out every six-move ending.', 17)
    label(38, 204, f'Column {bad["column"]}', 17, ink, 700)
    for i in range(1, 25):
        label(223+(i-1)*37, 204, i, 14, muted, 400, 'middle')
    for j, (title, key, color) in enumerate([
            ('Known rows', 'known', muted), ('Possible faults', 'suspects', rust),
            ('New readings', 'new', teal)]):
        cy = 235+j*43
        label(38, cy+6, title, 16, color, 600)
        for i in range(1, 25):
            cx = 223+(i-1)*37
            fill = color if i in bad[key] else '#e2e9f0'
            parts.append(f'<rect x="{cx-15}" y="{cy-15}" width="30" height="30" '
                         f'rx="5" fill="{fill}"/>')
            if i in bad[key]:
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="white"/>')
    cx = 223+(bad['error']-1)*37
    parts.append(f'<path d="M{cx} 340v13" stroke="{ink}" stroke-width="2"/>')
    label(cx, 373, f'Error found at row {bad["error"]}', 16, ink, 700, 'middle')
    label(38, 422, 'Five possible faults remained among 432 unmeasured directions. The test covered four of the five.', 17)
    label(38, 455, 'Both plans reached the goal in 32 moves. The simulator verified both paths afterward.', 17, teal, 700)
    label(38, 490, f'Development world {SEED}   /   Row and column numbers start at one.', 14, muted)
    return '\n'.join(parts+['</g></svg>'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--svg', action='store_true')
    args = parser.parse_args()
    data = example()
    print(figure(data) if args.svg else json.dumps(data, sort_keys=True, indent=2))
