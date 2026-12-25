"""One change of allocation in the second mixed practice group, at 16/32."""
import numpy as np

import run138
import study138 as s
import train138


def example():
    table, old, models, _ = train138.load(train138.OUT)
    episode, proxies = run138.inputs(run138.PILOT, 'mixed', 1)
    k, x = s.a.study130.calibration(episode)
    cmd, board, _, features, controls = s.prepare(k, x, proxies, table, old)
    scores, use = s.rank(features, controls, models)
    ranks = np.argsort(np.argsort(-scores, stable=True), stable=True)+1
    augmented, direct_fit = use[1, :2]
    before, = np.flatnonzero(direct_fit & ~augmented)
    after, = np.flatnonzero(augmented & ~direct_fit)
    evidence = s.value138._evidence(k, x, table)
    row = s.evaluate(episode, proxies, table, old, models)
    np.testing.assert_array_equal(use, row['use'])
    for i in (before, after):
        h, v, d = evidence[i][board[i]].T
        a, b = (v, h) if cmd[i] else (h, v)
        direct, joint = s.value138._site(a, b, d)
        np.testing.assert_array_equal([direct.sum(), joint.sum()], controls[-2:, i])
        yield dict(index=i, command='Vertical' if cmd[i] else 'Horizontal',
                   sites=np.argwhere(board[i]), partner=joint > direct,
                   direct=direct.sum()/4096, extra=(joint-direct).sum()/4096,
                   total=joint.sum()/4096, ranks=ranks[:2, i], errors=row['errors'][i])


def render():
    cases = list(example())
    ink, slate, teal, blue = '#142e43', '#475f72', '#00746b', '#3556ad'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="726" '
           'viewBox="0 0 1120 726" role="img" aria-labelledby="title desc">',
           '<title id="title">One board changes hands in a practice group</title>',
           '<desc id="desc">The direct fit chose row 5, saving 530 forecast errors. '
           'The augmented fit chose row 21, saving 544. The two policies made '
           'the same other 15 selections.</desc>',
           '<rect width="1120" height="726" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, value, size=17, color=slate, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    label(33, 36, 'CAUSAL SPECTRUM     /     138     /     MIXED PRACTICE', 15, teal, 700)
    label(32, 82, 'One extra board, two possible recipients', 36, ink, 700)
    label(33, 120, 'Both models picked the same 15 worlds out of 32. Here is where they spent the last observation.', 19)
    rect(33, 152, 13, 13, '#91a1b1')
    label(55, 165, 'Site to read')
    rect(202, 152, 13, 13, teal)
    label(224, 165, 'Site where the reading could also improve the other direction')
    rect(32, 188, 1056, 1, '#cfdae4')
    for j, case in enumerate(cases):
        x = 32+540*j
        name = ['Direct fit', 'Augmented fit'][j]
        label(x, 227, f"{name} chose row {case['index']}", 23, ink, 700)
        label(x, 259, f"{case['command']} command   ·   {case['partner'].sum()} of 144 sites have partner gain")
        y = 284
        rect(x, y, 240, 240, '#eef3f7')
        for (r, c), useful in zip(case['sites'], case['partner'], strict=True):
            rect(x+10*c+1, y+10*r+1, 8, 8, teal if useful else '#91a1b1')
        left = x+261
        label(left, 303, 'Expected signs corrected', 16, ink, 700)
        for i, (key, title, color) in enumerate([('direct', 'Measured', blue),
                                                  ('extra', 'Partner', teal),
                                                  ('total', 'Both', ink)]):
            ty = 341+i*56
            label(left, ty, title, 17, color)
            label(x+510, ty, f"{case[key]:.2f}", 18, color, 700, 'end')
            rect(left, ty+10, 245, 10, '#eef3f7')
            rect(left, ty+10, 7*case[key], 10, color)
        rank, plain = case['ranks']
        label(left, 520, f'Rank changed from {plain} to {rank}', 16, ink, 700)
        four, five = case['errors']
        label(x, 567, f'Forecast errors fell from {four:,} to {five:,}', 18, slate)
        label(x, 607, f'{four-five:,} fewer wrong cells', 27, ink, 700)
    rect(32, 634, 1056, 1, '#cfdae4')
    gain = [int(c['errors'][0]-c['errors'][1]) for c in cases]
    label(32, 668, f'The switch prevented {gain[1]-gain[0]} additional errors across the group.', 20, teal, 700)
    label(32, 701, 'Estimated gains use the first four boards. Forecast errors are counted over 16 steps.', 17)
    return '\n'.join(out+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render())
