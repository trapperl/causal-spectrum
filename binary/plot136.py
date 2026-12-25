"""136. Two practice examples of switching away from the 135 fallback."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import study136 as study
import train136


def examples():
    model, _ = train136.load(Path('results/136-selector'))
    table = train136.table()
    for batch, i, prediction, fallback, original in [(2, 0, 9550, 480, 336), (0, 2, 9226, 608, 666)]:
        e, proxies, codes = study.world.inputs('practice', batch)
        row = study.evaluate(e, proxies, codes, table, model)
        k0, x0 = study.study130.calibration(e)
        *_, k, x = study.question(e, proxies, k0, x0, table, False)
        maps, info, _, minority = study.d.candidates(k, x, table)
        old, other, chosen = (study.ARMS.index(name) for name in ('original', 'fallback', 'selector'))
        paired = k[i].all(-1)
        disputed = maps[i, old] ^ maps[i, other]
        if (not row['change'][i] or row['predictions'][i, 0] != prediction
                or row['errors'][i, other] != fallback or row['errors'][i, old] != original
                or row['errors'][i, chosen] != original or (disputed & k[i]).any()
                or disputed.all(-1).any() or not disputed.any()
                or paired.sum() != info['pairs'][i] or minority[i].sum() != info['minority'][i]):
            raise ValueError('Practice illustration changed')
        yield (batch, i, paired, minority[i], disputed, prediction/model['selector']['scale'],
               fallback, original)


def render():
    ink, muted, teal, orange, blue = '#142e43', '#496277', '#006b68', '#b34006', '#345ac4'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="946" '
           'viewBox="0 0 1000 946" role="img">',
           '<title>Similar predictions, opposite outcomes</title>',
           '<desc>Two practice worlds after five observations. Both scores favor switching '
           'from the 135 fallback to 134. Predicted savings of 37.30 and 36.04 incorrect '
           'cells correspond to 144 fewer errors on the left and 58 more on the right.</desc>',
           '<rect width="1000" height="946" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, value, size=17, color=muted, weight=400, anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def symbol(x, y, style):
        if style in (0, 1):
            shade = ('#e6edf2', '#79bcb2')[style]
            svg.append(f'<rect x="{x-7}" y="{y-7}" width="14" height="14" fill="{shade}"/>')
        elif style == 2:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{orange}"/>')
        else:
            svg.append(f'<path d="M{x} {y-8}l8 8-8 8-8-8z" fill="{blue}"/>')
            line = f'M{x-4} {y}h8' if style == 3 else f'M{x} {y-4}v8'
            svg.append(f'<path d="{line}" stroke="white" stroke-width="2"/>')

    label(38, 34, 'CAUSAL SPECTRUM     /     136     /     PRACTICE WORLDS', 15, teal, 700)
    label(38, 78, 'Similar predictions, opposite outcomes', 36, ink, 700)
    label(38, 114, 'After five observations, the selector switches from the 135 fallback to 134 in both worlds.', 20)
    for j, (left, title) in enumerate(((48, 'Unpaired, agree'), (258, 'Majority pair'),
                                       (447, 'Minority pair'), (649, 'Disputed horizontal / vertical'))):
        symbol(left, 154, j)
        if j == 3:
            symbol(left+20, 154, 4)
            left += 20
        label(left+17, 160, title, 18, ink)

    for left, example in zip((65, 550), examples(), strict=True):
        batch, i, paired, minority, dispute, expected, fallback, original = example
        label(left, 213, f'Batch {batch} · world {i}', 22, ink, 700)
        label(left, 241, f'{paired.sum()} pairs, {minority.sum()} minority, {dispute.sum()} disputed sites')
        for y, x in np.ndindex(paired.shape):
            style = (3 if dispute[y, x, 0] else 4 if dispute[y, x, 1]
                     else 2 if minority[y, x] else int(paired[y, x]))
            symbol(left+7+16*x, 270+16*y, style)
        net = fallback-original
        for row, (title, value) in enumerate((
                ('Predicted savings', f'{expected:+.2f}'),
                ('Errors with 135 → 134', f'{fallback} → {original}'),
                ('Actual savings', f'{net:+d}'.replace('-', '−')))):
            color = (teal if net > 0 else orange) if row == 2 else ink
            size, weight = (23, 700) if row == 2 else (19, 400)
            label(left, 692+row*42, title, size, color, weight)
            label(left+382, 692+row*42, value, size, color, weight, 'end')
    svg.append('<path d="M38 810H962" stroke="#ccdbe2" stroke-width="1.5"/>')
    label(38, 844, 'A pair is a site measured under both commands. Its two signs follow either the majority')
    label(38, 868, 'or the minority relationship. Blue diamonds show where the two decoders predict different')
    label(38, 892, 'directions for a missing sign. Savings count wrong cells avoided over the 16 forecast steps.')
    label(38, 920, 'These two practice cases illustrate individual decisions. They are excluded from the test scores.', 16)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render())
