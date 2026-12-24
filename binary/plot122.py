"""Compare single searches and protected retries on 122's paired long goals."""
from collections import Counter
import json
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[1]/'results/122-retain'
METHODS = (('log', 'Log baseline'), ('floor', 'Time-based floor'),
           ('local', 'No history'), ('kept', 'Survivors only'),
           ('learned', 'Full ranker'))


def _counts(worlds):
    rows = {k: (Counter(), Counter()) for k, _ in METHODS}
    retries = 0
    for w in worlds:
        tasks = [t for t in w['tasks'] if t['depth'] in (24, 32)]
        if sorted(t['depth'] for t in tasks) != [24, 32]:
            raise ValueError('Expected two long goals in every world')
        for t in tasks:
            scores = t['scores']
            base = scores['log']['reached']
            error = scores['log']['expected_error']
            retries += int(error > 0)
            for k, _ in METHODS:
                choice = 'log' if k == 'log' else t['selected'][k]
                if choice != (k if scores[k]['expected_error'] < error else 'log'):
                    raise ValueError('Inconsistent protected choice')
                for counts, name in zip(rows[k], (k, choice), strict=True):
                    hit = scores[name]['reached']
                    counts[t['depth']] += hit
                    counts.update(hits=hit, gains=hit and not base, losses=base and not hit)
    if not worlds:
        raise ValueError('Missing results')
    return rows, retries


def render(record):
    worlds = record['result']['worlds']
    rows, retries = _counts(worlds)
    n = len(worlds)
    title = 'How many long goals did each planner solve?'
    description = [f'{n} exact goals at each horizon. The log baseline solved '
                   f"{rows['log'][0]['hits']} goals. Each protected method tried {retries} more searches."]
    for k, name in METHODS[1:]:
        for mode, counts in zip(('alone', 'with protection'), rows[k], strict=True):
            description.append(f'{name} {mode} solved {counts[24]} and {counts[32]} goals at '
                               f"24 and 32 steps, gaining {counts['gains']} and losing "
                               f"{counts['losses']} versus the log baseline.")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="698" viewBox="0 0 1000 698"',
        '     role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{" ".join(description)}</desc>',
        '<rect width="1000" height="698" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]
    ink, muted = '#102E45', '#405869'
    colors = ('#1C6090', '#006E61')
    panels = ((214, 'One search'), (604, 'Protected retry'))

    def label(x, y, value, size=17, color=muted, bold=False, anchor='middle'):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def box(x, y, width, height, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')

    label(28, 40, title, 26, ink, True, 'start')
    label(28, 72, f'Each horizon has {n} goals. Bars show the total reached out of {2*n}.',
          anchor='start')
    for i, (x, name) in enumerate(panels):
        box(x, 94, 368, 37, colors[i])
        label(x+184, 119, name, 18, 'white', True)
        for offset, text in ((44, '24 steps'), (140, '32 steps'), (274, 'Both')):
            label(x+offset, 158, text)
    for j, (k, name) in enumerate(METHODS):
        y = 194+38*j
        if k == 'learned':
            box(20, y-25, 960, 37, '#EAF3F6')
        label(28, y, name, 18, ink, k in ('learned', 'log'), 'start')
        for i, (x, _) in enumerate(panels):
            counts = rows[k][i]
            bold = k == 'learned'
            for offset, d in ((44, 24), (140, 32)):
                label(x+offset, y, counts[d], 18, ink, bold)
            box(x+198, y-13, 111, 14, '#DAE3EA')
            box(x+198, y-13, round(111*counts['hits']/(2*n), 2), 14,
                colors[i] if k != 'log' else '#52677A')
            label(x+360, y, counts['hits'], 18, ink, True, 'end')

    label(28, 407, 'Goals gained or lost against the log baseline', 23, ink, True, 'start')
    for i, (x, _) in enumerate(panels):
        box(x, 425, 368, 33, ('#EBF2FA', '#E6F4EF')[i])
        for offset, text in ((58, 'Gained'), (184, 'Lost'), (310, 'Net')):
            label(x+offset, 448, text, 17, colors[i], True)
    for j, (k, name) in enumerate(METHODS[1:]):
        y = 489+34*j
        if k == 'learned':
            box(20, y-24, 960, 35, '#EAF3F6')
        label(28, y, name, 18, ink, k == 'learned', 'start')
        for i, (x, _) in enumerate(panels):
            counts = rows[k][i]
            delta = counts['gains']-counts['losses']
            label(x+58, y, counts['gains'], 18, ink)
            label(x+184, y, counts['losses'], 18, ink)
            label(x+310, y, f'{delta:+d}' if delta else 0, 18, colors[i], True)
    label(28, 643, 'Each protected method starts with log loss. It retries only on a predicted miss,',
          anchor='start')
    label(28, 671, f'adding {retries} searches over {2*n} goals. The lower predicted error wins. Ties keep the original.',
          anchor='start')
    return '\n'.join([*svg, '</g>', '</svg>', ''])


if __name__ == '__main__':
    record = json.loads((FOLDER/'summary.json').read_bytes())
    (FOLDER/'comparison.svg').write_text(render(record), encoding='utf-8')
