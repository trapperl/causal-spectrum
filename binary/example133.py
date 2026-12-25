"""133. Illustrate a single flipped direction on a cyclic line, without scored data."""
from itertools import product
from xml.sax.saxutils import escape


ORIGIN = 3  # Site 4 in the illustration.
CASES = (
    ('Both neighbors start occupied', (0, 0, -1, 0, 1, 0, 0, 0),
     'The grains at 3 and 5 move away. Both sites stay blocked for this step.'),
    ('One neighbor starts empty', (0, 1, 0, 0, 1, 0, 0, 0),
     'Aiming left causes a collision at 3. Aiming right lets the grain at 2 enter site 3.'),
)


def step(row):
    """A nonzero entry is a grain with a signed direction. Resolve all moves together."""
    destinations = [(i+d) % len(row) if d else None for i, d in enumerate(row)]
    result = [bool(d) for d in row]
    for i, j in enumerate(destinations):
        if j is not None and not row[j] and destinations.count(j) == 1:
            result[i], result[j] = False, True
    return tuple(result)


def flip(template):
    before = tuple(template[:ORIGIN]+(d,)+template[ORIGIN+1:] for d in (-1, 1))
    after = tuple(map(step, before))
    changed = tuple(i for i, pair in enumerate(zip(*after, strict=True)) if pair[0] != pair[1])
    return before, after, changed


def check():
    """Check all 3^7 contexts, then verify the drawing against the 24-site simulator."""
    for rest in product((-1, 0, 1), repeat=7):
        row = rest[:ORIGIN]+(0,)+rest[ORIGIN:]
        if bool(flip(row)[2]) != (not row[ORIGIN-1] or not row[ORIGIN+1]):
            raise ValueError('Single-flip criterion failed')
    import motion129
    import numpy as np

    for (_, template, _), expected in zip(CASES, ((), (1, 2)), strict=True):
        before, after, changed = flip(template)
        if changed != expected:
            raise ValueError('Changed cells disagree with the caption')
        # Three copies of the cyclic row. Only the center copy has a direction flipped.
        x = np.zeros((2, 24, 24), dtype=np.int8)
        x[:, 0] = np.tile(before[0], 3)
        x[1, 0, 8:16] = before[1]
        links = np.stack((x > 0, x > 0), axis=-1)
        y = motion129.step_np(x != 0, links, 0)
        np.testing.assert_array_equal(y[:, 0, 8:16], after)
        np.testing.assert_array_equal(motion129.forecast_np(x != 0, links, 0), y)
        np.testing.assert_array_equal(np.flatnonzero(y[0] != y[1]), [8+i for i in changed])


def render():
    title = 'When does one direction matter?'
    desc = ('Reversing the arrow at site 4 leaves the next board unchanged when both neighbors '
            'start occupied. When site 3 starts empty, the reversal breaks a collision. '
            'Sites 2 and 3 then differ between outcomes.')
    ink, muted, accent, teal = '#142e43', '#496277', '#b45108', '#006b68'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="732" '
           'viewBox="0 0 960 732" role="img">',
           f'<title>{title}</title><desc>{desc}</desc>',
           '<rect width="960" height="732" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=18, color=ink, bold=False, align='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{align}">'
                   f'{escape(str(text))}</text>')

    def arrow(x, y, direction, color, length):
        svg.append(f'<path d="M{x-length*direction} {y} h{2*length*direction} '
                   f'm{-6*direction} -6 l{6*direction} 6 l{-6*direction} 6" '
                   f'stroke="{color}" fill="none" stroke-width="2.7" '
                   'stroke-linecap="round" stroke-linejoin="round"/>')

    def cell(x, y, value, before, differs=False):
        fill = '#e0f6f2' if differs else '#ffffff'
        stroke = teal if differs else '#bdceda'
        svg.append(f'<rect x="{x-19}" y="{y-20}" width="38" height="40" rx="4" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="{3 if differs else 1.3}"/>')
        if not value:
            return
        if before and x == left+ORIGIN*pitch:
            svg.append(f'<path d="M{x} {y-18} l18 18 -18 18 -18 -18 Z" fill="{accent}"/>')
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="14" fill="{ink}"/>')
        if before:
            arrow(x, y, value, '#ffffff', 7)

    label(36, 33, 'CAUSAL SPECTRUM     /     133     /     ONE STEP', 15, teal, True)
    label(36, 78, title, 34, ink, True)
    label(36, 112, 'On this cyclic row, flip only the arrow at site 4 (the diamond).', 20, muted)
    left, right, pitch = 182, 585, 43
    for j, (heading, template, description) in enumerate(CASES):
        top = 140+258*j
        before, after, changes = flip(template)
        svg.append(f'<rect x="22" y="{top}" width="916" height="244" rx="14" fill="#f1f6f9"/>')
        label(45, top+35, heading, 23, ink, True)
        label(913, top+35, f'{len(changes)} cells differ', 20, teal, True, 'end')
        for start, name in ((left, 'Before'), (right, 'After')):
            label(start-18, top+70, name, 16, muted, True)
            for i in range(8):
                label(start+pitch*i, top+93, i+1, 15, muted, False, 'middle')
        for k in (0, 1):
            y = top+122+52*k
            label(46, y+6, ('Aim left', 'Aim right')[k], 18, accent, True)
            arrow(534, y, 1, muted, 15)
            for i, (d, occupied) in enumerate(zip(before[k], after[k], strict=True)):
                cell(left+pitch*i, y, d, True)
                cell(right+pitch*i, y, occupied, False, i in changes)
        label(45, top+227, description, 18)
    label(36, 687, 'An empty cell fills only if exactly one neighbor aims at it.', 20, ink, True)
    label(36, 715, 'Reversing one proposal toggles that outcome, even when a second grain competes.', 18, muted)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--check']:
        check()
    elif sys.argv[1:]:
        raise SystemExit('Usage: python binary/example133.py [--check]')
    print(render())
