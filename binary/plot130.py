"""130. Verify and draw a six-grain worked example without any scored data."""
from itertools import combinations
from xml.sax.saxutils import escape

from theorem127 import criterion


# Six unknown directions on each parity. The two calibration panels can
# cover the remaining six even and six odd sites, respectively.
BENEFIT = {1: 4, 2: 1, 5: 3, 7: 8, 9: 9, 11: 9,
           12: 8, 14: 7, 16: 9, 18: 2, 21: 2, 22: 3}
PATHS = ((6, 8, 10, 12), (17, 15, 13, 11))


def example():
    """Compare all 924 choices and check the actual edges in the picture."""
    choices = list(combinations(sorted(BENEFIT), 6))
    def best(candidates):
        def score(row):
            return sum(BENEFIT[i] for i in row)
        row = max(candidates, key=score)
        return row, score(row)
    parity = best(row for row in choices if len({i % 2 for i in row}) == 1)
    separated = best(row for row in choices if all((i+1) % 24 not in row for i in row))
    forest = best(row for row in choices if criterion(24, (-1, 1), row))
    sites = forest[0]
    edges = {frozenset(((i-1) % 24, (i+1) % 24)) for i in sites}
    shown = {frozenset((a, b)) for path in PATHS for a, b in zip(path, path[1:])}
    if (shown != edges or any(set(path) & set(sites) != {path[-1]} for path in PATHS)
            or any(not criterion(24, (-1, 1), row) for row in (parity[0], separated[0]))):
        raise ValueError('Example and destination paths disagree')
    return parity, separated, forest


def render():
    parity, separated, forest = example()
    title = 'Six readings, three ways to place the grains'
    desc = (f'On a cyclic row of 24 sites the best single-parity score is {parity[1]}, '
            f'separated grains score {separated[1]} and the forest scores {forest[1]}. '
            'The adjacent grains at sites 11 and 12 each mark a different destination path.')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="832" '
           'viewBox="0 0 1200 832" role="img">',
           f'<title>{title}</title><desc>{desc}</desc>',
           '<rect width="1200" height="832" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    ink, muted, faint, rule = '#142e43', '#476278', '#d6e1e8', '#d6e1e8'
    teal, blue, purple = '#007665', '#36638c', '#695088'

    def label(x, y, text, size=18, color=ink, bold=False, anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                   f'{escape(str(text))}</text>')

    def line(x, y, end, color=rule, width=1):
        svg.append(f'<path d="M{x} {y} H{end}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def dot(x, y, r, color, border='none'):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" '
                   f'stroke="{border}" stroke-width="3"/>')

    def col(i):
        return 193 + 37*i

    label(42, 39, 'CAUSAL SPECTRUM     /     130     /     WORKED EXAMPLE', 15, teal, True)
    label(42, 87, title, 36, ink, True)
    label(42, 122, 'The 24 sites wrap around. Each unmeasured site has an illustrative benefit. Choose six.', 20, muted)
    label(42, 170, 'Site', 17, muted)
    label(42, 207, 'Benefit', 17, muted)
    label(1117, 207, 'Total', 17, muted, anchor='middle')
    for i in range(24):
        x = col(i)
        label(x, 170, i, 16, muted, anchor='middle')
        label(x, 207, BENEFIT.get(i, '–'), 19, ink if i in BENEFIT else muted, True, 'middle')
    line(42, 225, 1158)
    for y, name, color, (selected, score) in (
            (256, 'Odd or even', blue, parity),
            (307, 'No neighbors', purple, separated),
            (358, 'Forest rule', teal, forest)):
        label(42, y+6, name, 18, color, True)
        for i in range(24):
            if i in selected:
                dot(col(i), y, 15, color)
                label(col(i), y+6, BENEFIT[i], 16, '#ffffff', True, 'middle')
            elif i in BENEFIT:
                dot(col(i), y, 5, faint)
            else:
                line(col(i)-5, y, col(i)+5, faint, 2)
        label(1117, y+8, score, 25, color, True, 'middle')
    line(42, 387, 1158)
    label(42, 418, 'Large circles show the best six choices under each rule. A dash marks an already measured site.', 18, muted)

    svg.append('<rect x="24" y="452" width="1152" height="355" rx="14" fill="#f1f7f7"/>')
    label(48, 495, 'Why sites 11 and 12 can sit together', 27, ink, True)
    label(48, 532, 'Each grain connects two possible destinations. Each path has only one occupied destination, shown filled.', 18, muted)
    for j, path in enumerate(PATHS):
        xs = [85+148*i+580*j for i in range(4)]
        if j:
            xs.reverse()
        line(xs[0], 612, xs[-1], teal, 3)
        for i, (x, site) in enumerate(zip(xs, path, strict=True)):
            marked = site in forest[0]
            dot(x, 612, 24, teal if marked else '#ffffff', teal)
            label(x, 619, site, 19, '#ffffff' if marked else ink, True, 'middle')
            if i:
                grain = (path[i-1]+site)//2
                label((xs[i-1]+x)//2, 593, f'grain {grain}', 16, muted, anchor='middle')
        direction = 1 if j == 0 else -1
        line(xs[0], 665, xs[-1], muted, 2)
        svg.append(f'<path d="M{xs[-1]} 665 l{-12*direction} -6 v12 Z" fill="{muted}"/>')
        label((xs[0]+xs[-1])//2, 693, 'Reading order', 16, muted, anchor='middle')
    label(48, 743, 'An empty site fills if exactly one grain aims at it. Start at sites 6 and 17, each with only one possible sender.', 18)
    label(48, 776, 'Move inward. At each empty site, subtract the known proposal from the arrival bit modulo two to find the other.', 18)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render())
