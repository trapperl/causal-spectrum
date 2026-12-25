"""Show three actual outcomes on the first development world after scoring."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import spectrum_check as check
import spectrum_guided as guided

SOURCE = Path(__file__).resolve().parents[1]/'results/spectrum/guided-dev.json'


def outcomes():
    row = json.loads(SOURCE.read_bytes())['rows'][0]
    seed, plans = row['seed'], row['plans']
    links, model, _ = check._layout(seed, False)
    start, witness = check.demo._challenge(seed, 20)
    goal = check.demo._replay(links, start, witness)[-1]
    # Observe the existing repair call without supplying the planner a route.
    with patch.object(guided, '_repair', wraps=guided._repair) as repair:
        first, last = model.guided(start, goal, 32)
    before = repair.call_args.args[4]
    moved = before[:8]+before[23:25]+before[8:23]+before[25:]
    if (seed != 32640100 or before[23:25] != (1, 1) or moved != last.commands or
            ''.join(map(str, last.commands)) != plans['guided']['commands']):
        raise ValueError('The recorded block edit changed')
    wider = tuple(map(int, plans['wider']['commands']))
    endpoints = [check.demo._replay(links, start, word)[-1] for word in
                 (wider, before, last.commands)]
    if [int((end != goal).sum()) for end in endpoints] != [98, 10, 0]:
        raise ValueError('The illustrated distances changed')
    return goal, endpoints


def render():
    goal, endpoints = outcomes()
    ink, grey, teal, red = '#142f45', '#486276', '#08766d', '#be451e'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="530" '
           'viewBox="0 0 1060 530" role="img">',
           '<title>Moving two commands earlier reached the goal</title>',
           '<desc>The wider search missed 98 cells. Guided search missed ten, then '
           'moved two vertical commands earlier and matched every cell.</desc>',
           '<rect width="1060" height="530" fill="#f7f9fc"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, size, value, color=ink, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}">{value}</text>')

    def dot(x, y, color):
        svg.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/>')

    def cross(x, y):
        svg.append(f'<path d="M{x-4} {y-4}l8 8m0 -8l-8 8" stroke="{red}" stroke-width="2.6"/>')

    label(44, 46, 28, 'Moving two commands earlier reached the goal', weight=700)
    label(44, 75, 16, 'World 32640100   /   32 moves   /   144 pieces   /   576 cells', grey)
    for i, (name, board) in enumerate(zip(('Wider search', 'Before repair', 'After repair'),
                                          endpoints, strict=True)):
        x = 44+i*342
        label(x, 118, 19, name, weight=700)
        count = int((goal != board).sum())
        label(x, 145, 17, f'{count} wrong cells' if count else 'Exact match',
              red if count else teal, 700)
        svg.append(f'<rect x="{x}" y="164" width="288" height="288" fill="#fff"/>')
        grid = ''.join(f'M{x+12*j} 164v288M{x} {164+12*j}h288' for j in range(25))
        svg.append(f'<path d="{grid}" fill="none" stroke="#dbe3ea"/>')
        for r, c in np.argwhere(goal | board):
            cx, cy = x+6+12*c, 170+12*r
            if board[r, c]:
                dot(cx, cy, teal if goal[r, c] else red)
            else:
                cross(cx, cy)
    dot(50, 491, teal)
    label(65, 497, 16, 'Piece on target')
    dot(392, 491, red)
    label(407, 497, 16, 'Extra piece here')
    cross(734, 491)
    label(749, 497, 16, 'Missing piece here')
    return '\n'.join(svg+['</g></svg>'])


if __name__ == '__main__':
    print(render())
