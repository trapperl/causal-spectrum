"""Show goal accuracy and retention of the generating sequence in 120."""
from collections import Counter
import json
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[1]/'results/120-horizons'
DEPTHS = (8, 16, 24, 32)
METHODS = (
    ('cells', 'Cells (119)', '#145990'),
    ('learned', 'Horizon weights', '#006E62'),
    ('early', 'Wider early', '#A64705'),
    ('both', 'Both changes', '#754787'),
    ('log', 'Log loss', '#9F2B5A'),
)


def _counts(worlds):
    if not worlds:
        raise ValueError('Missing planning worlds')
    hits = {k: Counter() for k, _, _ in METHODS}
    drops = {k: Counter() for k, _, _ in METHODS}
    for w in worlds:
        if sorted(t['depth'] for t in w['tasks']) != list(DEPTHS):
            raise ValueError('Expected one task per horizon per world')
        for task in w['tasks']:
            depth = task['depth']
            for k in hits:
                score = task['scores'][k]
                drop = score['drop']
                if type(score['reached']) is not bool or type(drop) is not int or not 0 <= drop <= depth:
                    raise ValueError('Invalid goal or first loss record')
                hits[k][depth] += int(score['reached'])
                if depth == 32 and drop:
                    drops[k][drop] += 1
    # A different solution can reach a goal after the original prefix drops.
    # Compute the second panel independently from the first.
    return hits, drops


def render(record):
    worlds = record['result']['worlds']
    n = len(worlds)
    hits, drops = _counts(worlds)
    title = 'Exact goals and surviving plans'
    desc = [f'Each method faces {n} worlds per horizon. Counts of exact goals at '
            '8, 16, 24 and 32 steps are followed by the first losses of the '
            'generating sequence in the 32-step search.']
    for k, name, _ in METHODS:
        rates = ', '.join(str(hits[k][d]) for d in DEPTHS)
        losses = ', '.join(f'{v} at step {d}' for d, v in sorted(drops[k].items()))
        desc.append(f'{name} reached {rates} goals. '
                    f'Counts of first losses were {losses or "zero at every step"}.')
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1255" height="638" viewBox="0 0 1255 638"',
        '     role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{" ".join(desc)}</desc>',
        '<rect width="1255" height="638" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, text, size=16, color='#425469', anchor='middle', weight='normal'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    def rule(d, color='#DCE4EB', width=1.5):
        svg.append(f'<path d="{d}" stroke="{color}" fill="none" stroke-width="{width}"/>')

    ink = '#122D43'
    label(30, 42, 'Goals reached exactly', 28, ink, 'start', 'bold')
    label(30, 73, f'Each method faces the same {n} worlds at each planning horizon.', 18, anchor='start')
    rule('M30 331H1225')
    label(30, 376, 'How long did the original plan survive?', 26, ink, 'start', 'bold')
    label(30, 405, 'Each curve shows the share of worlds where the original 32-step plan was still possible.', 18,
          anchor='start')

    for top, bottom in ((147, 272), (473, 583)):
        for p in (0, .5, 1):
            y = bottom-(bottom-top)*p
            label(76, y+5, f'{p:.0%}', 15, anchor='end')
            for i in range(len(METHODS)):
                x = 96+i*231
                rule(f'M{x} {y}h204', '#ACBBC7' if p == 0 else '#DCE4EB')

    for i, (k, name, color) in enumerate(METHODS):
        left = 96+i*231
        for y in (113, 452):
            label(left+102, y, name, 18, color, weight='bold')
        for j, d in enumerate(DEPTHS):
            x = left+24+52*j
            ratio = hits[k][d]/n
            y = 272-125*ratio
            svg.append(f'<rect x="{x-16}" y="{y:.3f}" width="32" height="{272-y:.3f}" '
                       f'fill="{color}"/>')
            percent = f'{ratio:.1%}' if 0 < ratio < 1 else f'{ratio:.0%}'
            label(x, round(y-8, 2), percent, 14, ink)
            label(x, 295, d)
        label(left+102, 316, 'Steps to goal', 14)

        for d in (0, 8, 16, 24, 32):
            x = left+204*d/32
            label(x, 605, d, 15)
            if 0 < d < 32:
                rule(f'M{x} 473v110', '#E8EDF1', 1)
        label(left+102, 626, 'Search step', 14)
        line = f'M{left} 473'
        kept = n
        for step, count in sorted(drops[k].items()):
            kept -= count
            line += f'H{left+204*step/32:.3f}V{583-110*kept/n:.3f}'
        line += f'H{left+204}'
        svg.append(f'<path d="{line}V583H{left}Z" fill="{color}" fill-opacity="0.09"/>')
        rule(line, color, 3)
        svg.append(f'<circle cx="{left+204}" cy="{583-110*kept/n:.3f}" r="4" fill="{color}"/>')
    return '\n'.join([*svg, '</g>', '</svg>', ''])


if __name__ == '__main__':
    record = json.loads((FOLDER/'summary.json').read_bytes())
    (FOLDER/'comparison.svg').write_text(render(record), encoding='utf-8')
