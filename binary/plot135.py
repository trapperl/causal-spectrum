"""135. Illustration from paired practice worlds after the fifth observation."""
from xml.sax.saxutils import escape

import numpy as np

import study135 as study


def examples():
    """Same practice seed, batch and world. Only the exception locations change."""
    table = study.bridge131.load_table()
    pictures = []
    i = 18
    for split, hits in [('dust', 4), ('block', 30)]:
        episode, proxies, mask = study.world.inputs(split, 0)
        *_, k, x = study.observe(episode, proxies, table)
        _, info = study.rule.complete(k, x, table)
        paired, minority, _ = study.rule.evidence(k, x)
        if (not info['eligible'][i] or bool(info['clustered'][i]) != (split == 'block')
                or info['pairs'][i] != 166 or info['minority'][i] != 10 or info['hits'][i] != hits
                or int(mask[i].sum()) != 36 or not np.array_equal(mask[i] & paired[i], minority[i])):
            raise ValueError('Illustrative practice pair changed')
        # Translate both tori equally to show the entire patch across the seam.
        pictures.append(tuple(np.roll(a[i], (3, 13), axis=(0, 1)) for a in (paired, minority, mask)))
    return pictures


def render():
    ink, muted, teal, orange, blue = '#142e43', '#496277', '#006b68', '#b34006', '#345ac4'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="828" '
           'viewBox="0 0 1000 828" role="img">',
           '<title>Same evidence counts, different arrangements</title>',
           '<desc>Two matched practice boards have 36 exceptions each. After five observations '
           'the model sees 10 exceptions among 166 paired sites on each board. Four close '
           'pairs favor the default rule on the left. Thirty close pairs trigger local '
           'inference on the right. Blue rings mark exceptions hidden from the model.</desc>',
           '<rect width="1000" height="828" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, value, size=17, color=muted, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}">{escape(value)}</text>')

    def symbol(x, y, style):
        if style == 2:
            shape = f'<circle cx="{x}" cy="{y}" r="6.5" fill="{orange}"/>'
        elif style == 3:
            shape = f'<circle cx="{x}" cy="{y}" r="5" fill="white" stroke="{blue}" stroke-width="2.4"/>'
        else:
            shade = ('#e6edf2', '#79bcb2')[style]
            shape = f'<rect x="{x-7}" y="{y-7}" width="14" height="14" fill="{shade}"/>'
        svg.append(shape)

    label(38, 34, 'CAUSAL SPECTRUM     /     135     /     MATCHED PRACTICE WORLDS', 15, teal, 700)
    label(38, 78, 'Same counts, different patterns', 36, ink, 700)
    label(38, 114, 'Each board has 36 exceptions. After five observations, the model can compare both', 20)
    label(38, 141, 'directions at 166 sites and sees 10 exceptions on each board.', 20)
    for j, (left, title) in enumerate(((48, 'Unpaired'), (204, 'Paired, usual rule'),
                                       (434, 'Observed exception'), (704, 'Hidden exception'))):
        symbol(left, 178, j)
        label(left+17, 184, title, 18, ink)
    for left, (paired, minority, mask), name, count, choice in zip(
            (65, 550), examples(), ('Scattered sites', 'One 6 × 6 patch'), (4, 30),
            ('Keep the default rule', 'Use local evidence nearby'), strict=True):
        label(left, 234, name, 23, ink, 700)
        for y, x in np.ndindex(paired.shape):
            style = (2 if minority[y, x] else 3) if mask[y, x] else int(paired[y, x])
            symbol(left+7+16*x, 265+16*y, style)
        label(left, 676, f'{count} close pairs', 23, teal, 700)
        label(left, 704, choice, 19, ink)
    svg.append('<path d="M38 730H962" stroke="#ccdbe2" stroke-width="1.5"/>')
    label(38, 759, 'The model counts pairs of observed exceptions at most three cells apart along each axis,')
    label(38, 783, 'including across the edges. Blue rings reveal hidden exceptions for illustration only.')
    return '\\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render())
