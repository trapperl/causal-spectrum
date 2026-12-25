"""134. Illustrate coverage on two single-exception practice cases only."""
from xml.sax.saxutils import escape

import numpy as np

import study134 as s


def render():
    e, proxy, sites = s.inputs('spot', 0)
    k, x = s.study130.calibration(e)
    cmd, q = s.adapt.plan(k, x, s.bridge131.load_table(), 'adaptive', proxy)
    first = k.all(-1)
    final = (k | s.motion.observed_np(q, cmd)).all(-1)
    gate = s.adapt.gate(k, x)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="718" '
           'viewBox="0 0 1000 718" role="img">',
           '<title>One exception can hide between measurements</title>',
           '<desc>The four initial observations are unanimous in both practice worlds. '
           'The extra question leaves the exceptional site unpaired on the left '
           'and reveals it on the right. The evaluator marks its location with a cross.</desc>',
           '<rect width="1000" height="718" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    ink, muted = '#142e43', '#496277'
    colors = ['#e4ebf0', '#006b68', '#5579d2']
    def label(x, y, value, size=17, color=muted, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}">{escape(value)}</text>')
    def mark(x, y):
        svg.append(f'<circle cx="{x}" cy="{y}" r="12" fill="white" stroke="#ad3d06" '
                   'stroke-width="2.5"/>')
        svg.append(f'<path d="M{x-5} {y-5}l10 10m0 -10l-10 10" fill="none" '
                   'stroke="#ad3d06" stroke-width="3" stroke-linecap="round"/>')
    label(38, 34, 'CAUSAL SPECTRUM     /     134     /     PRACTICE WORLDS', 15, colors[1], 700)
    label(38, 77, 'Where can one exception hide?', 35, ink, 700)
    label(38, 112, 'The model can compare two directions only at a site measured under both commands.', 20)
    for x0, title, color in zip((40, 254, 514), ('Still unpaired', 'Paired at the start',
                                                    'Newly paired'), colors, strict=True):
        svg.append(f'<rect x="{x0}" y="139" width="17" height="17" fill="{color}"/>')
        label(x0+26, 154, title, 18, ink)
    mark(755, 147)
    label(777, 154, 'Hidden exception', 18, ink)
    for i, left, revealed in ((0, 65, False), (2, 550, True)):
        y, x0 = divmod(int(sites[i]), 24)
        if not gate[i] or first[i, y, x0] or bool(final[i, y, x0]) != revealed:
            raise ValueError('Practice example changed')
        label(left, 205, 'Exception exposed' if revealed else 'Exception still hidden', 24, ink, 700)
        before = int(first[i].sum())
        new = int(final[i].sum())-before
        label(left, 233, f'{before} sites agreed. The new board pairs {new} more.')
        by_type = np.where(first[i], 1, np.where(final[i], 2, 0))
        for j, color in enumerate(colors):
            blocks = ''.join(f'M{left+16*c} {255+16*r}h14v14h-14z' for r, c in np.argwhere(by_type == j))
            svg.append(f'<path fill="{color}" d="{blocks}"/>')
        mark(left+16*x0+7, 255+16*y+7)
        label(left, 666, f'{before+new} of 576 sites paired after the reply', 18, ink, 700)
    label(38, 702, 'The scorer added the crosses after selection. The model saw only the observations.', 17)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render())
