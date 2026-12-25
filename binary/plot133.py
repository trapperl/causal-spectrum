"""133. Plot the observed single-error trajectories from the saved score."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape


def render(record):
    data = record['result']
    if (record['study'] != 133 or record['pilot'] or record['sha256'] !=
            sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()):
        raise ValueError('Expected an intact 133 test summary')
    ink, muted, grid = '#142e43', '#496277', '#d6e1e8'
    teal, orange = '#006b68', '#ac4108'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" '
           'viewBox="0 0 1000 490" role="img">',
           '<title>Mean wrong cells at each step after one forced error</title>',
           '<desc>Two directions have equal estimated uncertainty. In an otherwise true map, '
           'reverse either the high or low time score direction. Each curve uses all worlds, '
           'including paths with no damage.</desc>',
           '<rect width="1000" height="490" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, value, size=16, color=muted, weight=400, align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color=grid):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" fill="none"/>')

    label(36, 34, 'CAUSAL SPECTRUM     /     133     /     MATCHED FLIPS', 15, teal, 700)
    label(36, 78, 'How far does one wrong direction spread?', 33, ink, 700)
    label(36, 112, 'Mean wrong cells at each step, starting from an otherwise correct map.', 20)
    top, base = 174, 382
    for left, stream in [(62, 'familiar'), (550, 'transfer')]:
        r = data['test'][stream]
        label(left, 151, stream.title(), 21, ink, 700)
        width = 310
        x = lambda step: left+width*step/16
        y = lambda errors: base-(base-top)*errors/8
        for d in (0, 2, 4, 6, 8):
            line(left, y(d), left+width, y(d), grid if d else muted)
            label(left-13, y(d)+5, d, align='end')
        for t in (0, 4, 8, 12, 16):
            label(x(t), base+24, t, align='middle')
        label(left+width/2, base+50, 'Forecast step', 16, ink, align='middle')
        for name, tag, color in [('flip_high', 'High T', orange), ('flip_low', 'Low T', teal)]:
            row = r['totals'][name]
            points = [0]+[e/r['worlds'] for e in row['curve']]
            if len(points) != 17 or sum(row['curve']) != row['errors'] or max(points) > 8:
                raise ValueError('Unexpected curve or axis range')
            coords = ' '.join(f'{x(t):.2f},{y(v):.2f}' for t, v in enumerate(points))
            svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="3.5" '
                       'fill="none" stroke-linejoin="round"/>')
            for t in (4, 8, 12, 16):
                svg.append(f'<circle cx="{x(t)}" cy="{y(points[t])}" r="4" fill="{color}"/>')
            end = y(points[-1])
            label(x(16)+13, end-3, tag, 16, color, 700)
            label(x(16)+13, end+18, f'{points[-1]:.2f}', 16, color)
    n = data['test']['familiar']['worlds']
    label(36, 472, f'{n:,} worlds per panel. Both directions have equal estimated uncertainty. '
          'Higher T predicts earlier effects.', 16)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render(json.loads(Path(sys.argv[1]).read_bytes())))
