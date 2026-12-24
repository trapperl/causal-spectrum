"""Draw 121's paired results from per-task outcomes, without the planner."""
from collections import Counter
import json
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[1]/'results/121-disagreement'
DEPTHS = (8, 16, 24, 32)
METHODS = (
    ('cells', 'Squared loss', '#145990'),
    ('log', 'Log loss', '#9F2B5A'),
    ('one', 'Reserve one', '#006E62'),
    ('two', 'Reserve two', '#754787'),
    ('near', 'Near (rank 9)', '#A64705'),
)


def _counts(worlds):
    if not worlds:
        raise ValueError('Missing planning worlds')
    hits = {k: Counter() for k, _, _ in METHODS}
    long = {k: Counter() for k in hits}
    for world in worlds:
        if sorted(t['depth'] for t in world['tasks']) != list(DEPTHS):
            raise ValueError('Expected one task per horizon per world')
        for task in world['tasks']:
            depth = task['depth']
            scores = task['scores']
            log = scores['log']['reached']
            for k in hits:
                hit, saves = scores[k]['reached'], scores[k]['saved']
                if type(hit) is not bool or type(saves) is not int or not 0 <= saves <= depth:
                    raise ValueError('Invalid result or save count')
                hits[k][depth] += hit
                if depth in DEPTHS[-2:]:
                    long[k].update(wins=hit and not log, losses=log and not hit)
                    # A task can have several saves, then miss the goal anyway.
                    if saves:
                        long[k].update(saved_tasks=1, saved_hits=hit, saved_wins=hit and not log)
    return hits, long


def render(record):
    worlds = record['result']['worlds']
    n = len(worlds)
    hits, long = _counts(worlds)
    title = 'Goals reached exactly'
    desc = [f'Exact hits out of {n} worlds at 8, 16, 24 and 32 steps. '
            'Gains and losses compare each method with log loss at 24 and 32 steps.']
    for k, name, _ in METHODS:
        counts = ', '.join(str(hits[k][d]) for d in DEPTHS)
        row = long[k]
        desc.append(f'{name} reached {counts} goals.')
        if k != 'log':
            desc.append(f"{row['wins']} gains and {row['losses']} losses.")
        if k not in ('cells', 'log'):
            desc.append(f"Of {row['saved_tasks']} tasks with a saved prefix, "
                        f"{row['saved_hits']} hit the goal and {row['saved_wins']} gained over log loss.")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="736" viewBox="0 0 1000 736"',
        '     role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{" ".join(desc)}</desc>',
        '<rect width="1000" height="736" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]
    ink, muted = '#122D43', '#425469'

    def label(x, y, text, size=17, color=muted, anchor='middle', weight='normal'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    def rect(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    label(28, 41, title, 27, ink, 'start', 'bold')
    label(28, 72, f'Each method faces the same {n} worlds per horizon and keeps up to eight plans per step.',
          anchor='start')
    for j, depth in enumerate(DEPTHS):
        label(285+195*j, 112, f'{depth} steps', 18, ink, weight='bold')
    for i, (k, name, color) in enumerate(METHODS):
        y = 145+39*i
        label(28, y, name, 18, color, 'start', 'bold')
        for j, depth in enumerate(DEPTHS):
            x = 205+195*j
            count = hits[k][depth]
            rect(x, y-14, 122, 16, '#E6EDF2')
            rect(x, y-14, round(122*count/n, 2), 16, color)
            label(x+167, y, count, 18, ink, 'end')

    rect(28, 327, 944, 2, '#DCE4EB')
    label(28, 372, f'Results on the {2*n} goals at 24 and 32 steps', 25, ink, 'start', 'bold')
    label(28, 403, 'A gain means the method reached a goal that log loss missed. A loss means the reverse.',
          anchor='start')
    for x, heading in ((210, 'All tasks vs log loss'), (606, 'Tasks with a saved prefix')):
        rect(x, 425, 366, 37, '#EAF1F6')
        label(x+183, 450, heading, 18, ink, weight='bold')
    cols = (271, 393, 515, 667, 789, 911)
    for x, heading in zip(cols, ('Gains', 'Losses', 'Net', 'Tasks', 'Hits', 'Gains'), strict=True):
        label(x, 487, heading)
    rows = [m for m in METHODS if m[0] != 'log']
    for i, (k, name, color) in enumerate(rows):
        y = 522+37*i
        rect(28, y-25, 944, 1, '#DCE4EB')
        label(28, y, name, 18, color, 'start', 'bold')
        row = long[k]
        wins, losses = row['wins'], row['losses']
        net = wins-losses
        saved = [row[key] for key in ('saved_tasks', 'saved_hits', 'saved_wins')]
        if k == 'cells':
            saved = ['—']*3
        values = [wins, losses, f'{net:+d}' if net else '0', *saved]
        for x, value in zip(cols, values, strict=True):
            label(x, y, value, 18, ink, weight='bold' if x == cols[2] else 'normal')

    label(28, 678, 'A swap saves a prefix if it keeps the start of the original plan when log loss would drop it',
          anchor='start')
    label(28, 705, 'from the same candidates. Each task counts once, even if the plan is saved several times.',
          anchor='start')
    return '\n'.join([*svg, '</g>', '</svg>', ''])


if __name__ == '__main__':
    record = json.loads((FOLDER/'summary.json').read_bytes())
    (FOLDER/'comparison.svg').write_text(render(record), encoding='utf-8')
