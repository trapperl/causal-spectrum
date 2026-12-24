"""Render the first changed-pairing world using the exact scored observations."""
import json
from pathlib import Path

import numpy as np

import replay125
import scope_witness as study


def panels():
    data = Path(__file__).resolve().parents[1]/'results/125-witness/summary.json'
    result = json.loads(data.read_bytes())['result']
    if study.shared_run.digest(result) != replay125.SOURCE:
        raise ValueError('Unexpected 125 result')
    case = next(w for w in result['worlds'] if w['group'] == 'changed')
    seed = case['seed']
    graph = study.old.design.frozen()
    src, truth, field = study.layouts.setting(seed, 'changed')
    c = study.layouts.calibrate(seed, 'changed', graph, src, truth, field)
    proposal = study.learner.prepare(graph, *c[:3])
    def observe(bit, x):
        return study.old.world.step(x, field, truth[bit])
    prior = study.old._models(graph, c, observe)[0]['safe']
    records = []
    for method, schedule in study._panels(proposal, seed).items():
        answers = [observe(b, x) for b, x in schedule]
        routes, pending, info = study.learner.decode(proposal, schedule, answers, prior)
        row = case['scores'][method]
        info['evidence'] = study.old.old.grid._hash(*[x for _, x in schedule], *answers)
        if (row['routes'] != study._hash(routes.astype('<i4')) or info != row['decode']
                or row['extra'] != [int(x.sum()) for _, x in schedule]):
            raise ValueError('Schedule does not match score')
        grid = schedule[0][1]+2*schedule[1][1]
        if not np.array_equal(grid > 0, (records[0][0] if records else grid) > 0):
            raise ValueError('Origins changed')
        records.append((grid, pending.reshape(grid.shape), row))
    return seed, proposal.info['anchor'], records


def path(mask):
    edges = np.diff(np.pad(mask.astype(int), ((0, 0), (1, 1))), axis=1)
    y, x = np.where(edges == 1)
    end = np.where(edges == -1)[1]
    return ''.join(f'M{j} {i}H{e}v1H{j}Z' for i, j, e in zip(y, x, end, strict=True))


def render():
    seed, anchor, rows = panels()
    a, b = rows[0][2]['extra']
    ink, muted, paper = '#152d3c', '#466071', '#ffffff'
    first, second, unknown = '#16447a', '#36b8aa', '#c54322'
    title = 'Same grains, different answers'
    description = 'Each procedure assigns the same origins to two boards. Unresolved sites after each pair are ' + ', '.join(
        str(int(p.sum())) for _, p, _ in rows)+'.'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="962" viewBox="0 0 1080 962"',
           ' role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{description}</desc>',
           '<g font-family="DejaVu Sans,sans-serif">']
    def rect(x, y, w, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
    def text(x, y, label, size=18, color=ink, bold=False):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>')
    def layer(x, y, mask, color):
        if mask.any():
            svg.append(f'<path transform="translate({x} {y}) scale(6)" fill="{color}" d="{path(mask)}"/>')
    rect(0, 0, 1080, 962, paper)
    text(46, 42, f'CAUSAL SPECTRUM    /    125     •     WORLD {seed}', 16, muted, True)
    text(44, 94, title, 38, ink, True)
    text(46, 131, 'The command pairing changed. Each method placed the same grains on two boards before either reply.', 18, muted)
    for x, color, label in [(46, first, f'Board 1   ·   {a} grains'), (334, second, f'Board 2   ·   {b} grains'),
                            (632, '#e3eaf0', 'Unused site')]:
        rect(x, 161, 18, 18, color)
        text(x+28, 176, label, 17)
    svg.append('<circle cx="846" cy="170" r="8" fill="none" stroke="#b65c00" stroke-width="3"/>')
    text(865, 176, 'Witness', 17)
    for j, (name, (grid, pending, row)) in enumerate(zip(('Row order', 'Shuffled', 'Designed stripes'), rows, strict=True)):
        x = 46+350*j
        text(x, 229, name, 23, ink, True)
        rect(x, 247, 288, 288, '#e3eaf0')
        layer(x, 247, grid == 1, first)
        layer(x, 247, grid == 2, second)
        r, c = divmod(anchor, 48)
        for width, color in [(6, paper), (3, '#b65c00')]:
            svg.append(f'<circle cx="{x+6*c+3}" cy="{250+6*r}" r="8" fill="none" stroke="{color}" stroke-width="{width}"/>')
        count = int(pending.sum())
        text(x, 584, f'{count:,} sites still uncertain', 20, unknown if count else '#04685a', True)
        rect(x, 603, 288, 288, '#eef3f6')
        layer(x, 603, grid > 0, '#d4e0e7')
        layer(x, 603, pending, unknown)
        text(x, 929, f"Wrong links    {row['wrong']:,} / 4,608", 18, ink, True)
    return '\n'.join([*svg, '</g></svg>', ''])


if __name__ == '__main__':
    print(render(), end='')
