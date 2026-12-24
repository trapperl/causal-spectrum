"""Regenerate the 118 board comparison from the scored record.

Run python binary/illustrate118.py from the project root.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FOLDER = Path(__file__).resolve().parents[1]/'results/118-pair'
SEED = 21800001
N = 48
COLORS = ('#E5EBF0', '#114E76', '#DC6925')


def _mask(encoded):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype='u1')).reshape(N, N)


def _decode(arm):
    first, second = arm['panels']
    a, b = _mask(first['x']), _mask(second['x'])
    specs = [(p['bit'], p['grains']) for p in (first, second)]
    if (a & b).any() or [int(a.sum()), int(b.sum())] != [n for _, n in specs]:
        raise ValueError('Invalid grain counts or repeated origins')
    # Use the actual open mask. The before-response forecast may be larger.
    unresolved = int(_mask(arm['open']).sum())
    if unresolved != arm['sites']:
        raise ValueError('Site count disagrees with the measured unresolved mask')
    return a+2*b, specs, unresolved


def _runs(mask):
    """One SVG path of horizontal runs in the original board coordinates."""
    starts, ends = np.where(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    return ' '.join(f'M{x} {y}H{end}v1H{x}Z'
                    for y, x, end in zip(starts[::2], ends[::2], ends[1::2], strict=True))


def render(record):
    result = record['result']
    data = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if record['study'] != 118 or result['pilot'] or sha256(data).hexdigest() != record['sha256']:
        raise ValueError('Expected intact full 118 record')
    index = next(i for i, w in enumerate(result['worlds']) if w['group'] == 'shuffled')
    if result['seed']+index != SEED:
        raise ValueError('Unexpected first shuffled world')
    arms = result['worlds'][index]['arms']
    left, specs, joint = _decode(arms['joint'])
    right, match, random = _decode(arms['random'])
    if specs != match or not np.array_equal(left > 0, right > 0):
        raise ValueError('Assignments are not matched')
    (_, n1), (_, n2) = specs
    total = n1+n2
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="896" height="650" viewBox="0 0 896 650"',
        '     role="img" aria-labelledby="title desc">',
        f'<title id="title">Two ways to split {total:,} grain placements across two boards</title>',
        f'<desc id="desc">Experiment 118, shuffled world {SEED}. Each 48 by 48 grid shows '
        f'the same origin sites. Blue marks {n1} grains on board one and orange marks {n2} '
        f'on board two. After both observations {joint} sites remain unresolved under the joint '
        f'design and {random} under matched random placement.</desc>',
        '<rect width="896" height="650" fill="#FFFFFF"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#172F43">',
        f'<text x="40" y="47" font-size="28" font-weight="bold">Two ways to split {total:,} sites</text>',
        f'<text x="856" y="45" font-size="16" text-anchor="end" fill="#465F71">'
        f'Shuffled layout · Seed {SEED}</text>',
    ]
    for x, color, label in [(40, COLORS[1], f'Board 1 · {n1:,} grains'),
                            (316, COLORS[2], f'Board 2 · {n2:,} grains'),
                            (592, COLORS[0], f'No grain · {N*N-total:,} sites')]:
        lines += [f'<rect x="{x}" y="75" width="17" height="17" fill="{color}"/>',
                  f'<text x="{x+27}" y="90" font-size="17">{label}</text>']
    lines.append('<path d="M40 115H856" stroke="#C8D5DF"/>')
    for x, label, board, number in [(40, 'Joint design', left, joint),
                                     (472, 'Matched random assignment', right, random)]:
        lines += [f'<g transform="translate({x} 0)">',
                  f'<text y="154" font-size="21" font-weight="bold">{label}</text>',
                  '<g transform="translate(0 172) scale(8)" shape-rendering="crispEdges">',
                  f'<rect width="48" height="48" fill="{COLORS[0]}"/>']
        for i in (1, 2):
            lines.append(f'<path fill="{COLORS[i]}" d="{_runs(board == i)}"/>')
        lines += ['</g>',
                  f'<text x="384" y="603" font-size="35" font-weight="bold" text-anchor="end">{number:,}</text>',
                  '<text y="585" font-size="17" font-weight="bold">Sites still unresolved</text>',
                  '<text y="609" font-size="16" fill="#465F71">After both observations</text>',
                  '</g>']
    return '\n'.join([*lines, '</g>', '</svg>', ''])


if __name__ == '__main__':
    svg = render(json.loads((FOLDER/'summary.json').read_bytes()))
    (FOLDER/'example.svg').write_text(svg, encoding='utf-8')
