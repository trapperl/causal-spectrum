"""Illustrate the first scored layout and its twin, checking the saved replies."""
import json
from pathlib import Path

import numpy as np

import scope_anchor as study


SOURCE = '71315d44952fbc756acbbcc84c83bf1ed146e3f7000749152e1f36e2386b4e3a'


def example():
    data = Path(__file__).resolve().parents[1]/'results/127-anchor/summary.json'
    score = json.loads(data.read_bytes())['result']
    if study.shared_run.digest(score) != SOURCE:
        raise ValueError('Expected 127 score')
    case = score['worlds'][0]
    graph = study.old.design.frozen()
    c, laws, field, q, proof, schedules = study._prepare(case['seed'], case['group'], graph)
    if proof != case['proof'] or study._plans(schedules) != case['probes']:
        raise ValueError('Schedule changed')
    (_, x), (_, y) = schedules['designed']
    a = proof['anchor']
    row, column = divmod(a, 48)
    points = []
    for k, law in zip(study.TWINS, laws, strict=True):
        routes, pending, info = study._observe(graph, c, q, schedules, law, field)['designed']
        saved = case['twins'][k]['scores']['designed']
        if (info != saved['decode'] or pending.any()
                or study.prior._hash(routes.astype('<i4')) != saved['routes']):
            raise ValueError('Different decoded routes')
        for b, board in enumerate((x, y)):
            end = int(routes[b, a])
            dy, dest = divmod(end, 48)
            after = study.old.world.step(board, field, law[b])
            if (dy != row or board.flat[end] or not after.flat[end] or after.flat[a]
                    or abs(column-dest) > 6):
                raise ValueError('Expected a visible arrival near the repeated site')
            points.append(dest)
    if points[0] != points[2] or points[1] == points[3]:
        raise ValueError('Expected distinct second readings')
    return case, x+2*y, row, column, [points[i] for i in (0, 1, 3)]


def render():
    w, grid, r, j, targets = example()
    title = 'One repeated site reveals the pairing'
    desc = (f'Two command boards share row {r}, column {j}. Command 0 lands at column {targets[0]}. '
            f'Command 1 lands at column {targets[1]} or {targets[2]}, distinguishing the two worlds.')
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="775" viewBox="0 0 1200 775"',
           ' role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
           '<g font-family="DejaVu Sans,sans-serif">']
    ink, muted, soft = '#152d3c', '#425f71', '#e5edf1'
    blue, teal, coral = '#1a5289', '#079487', '#c64416'

    def text(x, y, label, size=18, color=ink, bold=False, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
                   f'text-anchor="{anchor}" fill="{color}">{label}</text>')

    def box(x, y, width, height, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')

    def dot(x, y, radius, color):
        out.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    box(0, 0, 1200, 775, '#ffffff')
    text(48, 43, f"CAUSAL SPECTRUM    /    127     •     LAYOUT {w['seed']}", 16, muted, True)
    text(46, 99, title, 40, ink, True)
    text(48, 141, 'Calibration looked identical in both worlds. The model chose both boards before it saw either reply.', 21, muted)
    total = w['info']['free']
    text(48, 207, f'{total:,} uncertain sites', 24, ink, True)
    text(48, 238, f'{total+1:,} placements across two boards', 18, muted)
    ox, oy, unit = 48, 265, 8
    box(ox, oy, 384, 384, soft)
    for z, paint in enumerate((blue, teal, coral), 1):
        mask = np.pad((grid == z).astype(int), ((0, 0), (1, 1)))
        dy, dx = np.where(np.diff(mask, axis=1) == 1)
        ends = np.where(np.diff(mask, axis=1) == -1)[1]
        d = ''.join(f'M{x} {y}H{e}v1H{x}Z' for y, x, e in zip(dy, dx, ends, strict=True))
        out.append(f'<path transform="translate({ox} {oy}) scale({unit})" d="{d}" fill="{paint}"/>')
    for radius, color in ((16, 'white'), (13, coral), (10, 'white'), (7, coral)):
        dot(ox+j*unit+4, oy+r*unit+4, radius, color)
    for i, (color, count) in enumerate(zip((blue, teal), w['proof']['ranks'], strict=True)):
        x = ox+198*i
        box(x, 673, 15, 15, color)
        text(x+23, 687, f'Cmd {i}  ·  {count} grains', 16)
    dot(ox+7, 717, 8, coral)
    text(ox+23, 723, 'Shared site', 16)
    box(ox+198, 710, 15, 15, soft)
    text(ox+221, 723, 'Already known', 16)
    box(474, 184, 1, 541, '#cfdce3')
    text(520, 207, f'What happened at row {r}, column {j}?', 24, ink, True)
    text(520, 238, 'The diagram follows only the grain at the shared site.', 18, muted)
    for i, (caption, dest) in enumerate(zip(('Command 0  ·  Both worlds', 'Command 1  ·  Original pairing',
                                           'Command 1  ·  Reversed pairing'), targets, strict=True)):
        y = 298+120*i
        color = blue if not i else teal
        text(520, y, caption, 19, color, True)
        shift = dest-j
        text(1140, y, f'{abs(shift)} cells '+('left' if shift < 0 else 'right'), 17, muted, False, 'end')
        for c in range(j-7, j+8):
            x = 830+42*(c-j)
            box(x-20, y+19, 40, 42, soft)
            if c in (j, dest):
                text(x, y+86, c, 15, ink, True, 'middle')
        target_x = 830+42*shift
        side = 1 if shift > 0 else -1
        box(min(830, target_x), y+38, abs(42*shift), 4, color)
        dot(830, y+40, 10, coral)
        out.append(f'<path d="M{target_x+side*10} {y+40}l{-side*18} -11v22Z" fill="{color}"/>')
    box(518, 653, 626, 2, soft)
    text(520, 692, 'One site linked the two commands.', 21, ink, True)
    text(520, 724, 'Every remaining site needed just one measurement.', 18, muted)
    return '\n'.join([*out, '</g></svg>', ''])


if __name__ == '__main__':
    print(render(), end='')
