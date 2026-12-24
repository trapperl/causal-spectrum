"""Render the first-action comparison directly from the 119 diagnostic."""
import json
from math import floor, isfinite, log2
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[1]/'results/119-counter'
STYLES = ((1, 'Cells', '#005A9C'), (4, '4 × 4 regions', '#AB4500'),
          (12, '12 × 12 regions', '#007362'))


def _point(scale, x, y, color):
    """Vary the marker as well as its color so the legend works in grayscale."""
    mark = {1: '<circle r="5.5"/>', 4: '<rect x="-5" y="-5" width="10" height="10"/>',
            12: '<path d="M0 -7L7 6H-7Z"/>'}[scale]
    return (f'<g transform="translate({x:.2f} {y:.2f})" '
            f'fill="{color}" stroke="white" stroke-width="1.5">{mark}</g>')


def render(record):
    steps = record['horizons']
    scores = {row['scale']: row['choice'] for row in record['summary']}
    if (steps != [1, 2, 4, 8, 16, 24, 32, 64] or len(record['summary']) != len(STYLES)
            or set(scores) != {s for s, _, _ in STYLES}
            or any(len(v) != len(steps) or any(not isfinite(p) or not 0 <= p <= 1 for p in v)
                   for v in scores.values())):
        raise ValueError('Expected three complete accuracy curves on the eight test horizons')

    # Keep chance visible even if every point is above it.
    bottom = max(0, min(4, floor(10*min(map(min, scores.values())))))
    left, right, top, base = 98, 826, 194, 496
    xs = [left+(right-left)*log2(n)/log2(steps[-1]) for n in steps]

    def height(p):
        return top+(base-top)*(1-p)/(1-bottom/10)

    title = 'Can the model identify the first action?'
    desc = ['Mean accuracy at horizons '+', '.join(map(str, steps))+' steps. '
            'Random choice averages 50%.']
    for scale, label, _ in STYLES:
        desc.append(label+' in order, '+', '.join(f'{p:.1%}' for p in scores[scale])+'.')
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="944" height="594" viewBox="0 0 944 594"',
        '     role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{" ".join(desc)}</desc>',
        '<rect width="944" height="594" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#142D41">',
        f'<text x="36" y="48" font-size="30" font-weight="bold">{title}</text>',
        '<text x="36" y="82" font-size="19" fill="#44596C">'
        'The model sees the start and goal boards. All commands are hidden.</text>',
    ]
    for x, (scale, label, color) in zip((36, 243, 523), STYLES, strict=True):
        svg.extend([
            f'<path d="M{x} 122h46" fill="none" stroke="{color}" stroke-width="3.5"/>',
            _point(scale, x+23, 122, color),
            f'<text x="{x+60}" y="129" font-size="19" font-weight="bold">{label}</text>',
        ])
    svg.append('<text x="36" y="168" font-size="16" fill="#44596C">Mean accuracy</text>')
    for tick in range(bottom, 11):
        y = height(tick/10)
        stroke = '#576875' if tick == 5 else '#ABBBC8' if tick == 10 else '#DCE4EB'
        dash = ' stroke-dasharray="7 5"' if tick == 5 else ''
        svg.extend([
            f'<path d="M{left} {y:.2f}H{right}" stroke="{stroke}" stroke-width="1.5"{dash}/>',
            f'<text x="{left-15}" y="{y+6:.2f}" font-size="16" text-anchor="end">{10*tick}%</text>',
        ])
    svg.append(f'<text x="{right+14}" y="{height(.5)+6:.2f}" font-size="17" fill="#44596C">Chance</text>')
    for x, n in zip(xs, steps, strict=True):
        svg.append(f'<text x="{x:.2f}" y="{base+30}" font-size="17" text-anchor="middle">{n}</text>')
    svg.append(f'<text x="{(left+right)//2}" y="565" text-anchor="middle" font-size="18">'
               'Steps to goal (log scale)</text>')
    marks = []
    for scale, label, color in STYLES:
        points = [(x, height(p)) for x, p in zip(xs, scores[scale], strict=True)]
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                   f'stroke-width="3.5" stroke-linejoin="round"/>')
        marks.extend(_point(scale, x, y, color) for x, y in points)
    return '\n'.join([*svg, *marks, '</g>', '</svg>', ''])


if __name__ == '__main__':
    data = json.loads((FOLDER/'timescales.json').read_bytes())
    (FOLDER/'timescales.svg').write_text(render(data), encoding='utf-8')
