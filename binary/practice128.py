"""128 practice data only. Compare board choices without any network weights."""
import argparse

import numpy as np

import hybrid128 as h
from hybrid128 import algebra, panel128, world


def practice(split, index):
    if split not in ('smoke', 'smoke_region') or not 2 <= index < 18:
        raise ValueError('Expected a practice batch')
    e = h.episode(split, index)
    prior = [algebra.solve(c) for c in e.context]
    cover = world.choose(e.context, e.panels, np.full(e.labels.shape, .5))['coverage']
    cmd, board, _ = panel128.design(h.fixed(prior) < 0)
    # Commit both actions before opening either answer.
    contexts = (e.context, world.reveal(e, cover), h.reveal(e, cmd, board))
    rows, fixed = [], []
    for j, c in enumerate(contexts):
        states = prior if j == 0 else [algebra.solve(t) for t in c]
        proof = h.audit(e, prior, states, (cmd, board) if j == 2 else None)
        known = h.fixed(states)
        links = h.project(states, h.neighbors(known))
        if not h.replay(c, links).all():
            raise ValueError('Inconsistent completion')
        metrics = world.score(e, links)
        rows.append(np.stack([proof['known_links'], proof['unique_mask'],
                              metrics['motion'], metrics['both'], metrics['path']]))
        fixed.append(known >= 0)
    return np.stack(rows), np.stack(fixed)


def report():
    print('| Practice stream | Observation | Certified links out of 288 | Unique mask | Motion IoU | Exact board pairs | Exact paths |')
    print('|---|---|---:|---:|---:|---:|---:|')
    changes = []
    for name, split in [('Familiar', 'smoke'), ('Regional', 'smoke_region')]:
        scores = np.concatenate([practice(split, i)[0] for i in range(2, 18)], axis=2)
        a, b = scores[1, 4].astype(bool), scores[2, 4].astype(bool)
        changes.append(f'| {name} | {(a & b).sum()} | {(a & ~b).sum()} | {(~a & b).sum()} | {(~a & ~b).sum()} |')
        for method, values in zip(['Initial', 'Coverage', 'Designed'], scores, strict=True):
            known, unique, motion, both, path = values
            print(f'| {name} | {method} | {known.mean():.2f} | {int(unique.sum()):,} | '
                  f'{motion.mean():.4f} | {int(both.sum()):,} | {int(path.sum()):,} |')
    print()
    print('| Eight-step paths | Both exact | Coverage alone | Design alone | Neither exact |')
    print('|---|---:|---:|---:|---:|')
    print(*changes, sep='\n')


def render():
    """Draw certification status, without directions, on the first regional case."""
    _, data = practice('smoke_region', 2)
    sample = data[:, 0]
    if not np.array_equal(sample[..., 0], sample[..., 1]):
        raise ValueError('Expected both directions identified together')
    known = sample[..., 0]
    ink, old, new, blank = '#102A42', '#456985', '#007E68', '#E1E8EF'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="600" viewBox="0 0 1100 600" role="img">',
           '<title>What a single observation can settle</title>',
           '<desc>The initial 99 sites are known. A menu board adds 14. A designed board adds 36 instead. Each site represents two directions in this example.</desc>',
           '<rect width="1100" height="600" fill="#fff"/>',
           '<g font-family="DejaVu Sans,sans-serif">']
    def label(x, y, text, size, color=ink, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>')
    def tile(x, y, color):
        svg.append(f'<rect x="{x}" y="{y}" width="22" height="22" rx="3" fill="{color}"/>')
    label(44, 42, 'CAUSAL SPECTRUM     /     128     /     CPU PRACTICE', 14, new, 700)
    label(44, 85, 'What one extra board can settle', 32, weight=700)
    label(44, 116, 'The two follow-ups start from the same four observations. Each uses 36 grains.', 18)
    for i, header in enumerate(('Initial evidence', 'Best coverage of eight', 'Designed from scratch')):
        x = 44 + i*350
        label(x, 166, header, 20, weight=700)
        for r, c in np.ndindex(12, 12):
            color = old if known[0, r, c] else new if known[i, r, c] else blank
            tile(x+26*c, 187+26*r, color)
        links = int(sample[i].sum())
        label(x, 528, f'{links} / 288 links', 19, ink, 700)
        if i:
            label(x+180, 528, f'+{links-int(sample[0].sum())} links', 18, new, 700)
    for x, color, text in [(44, old, 'Known initially'), (260, new, 'Newly proved'), (462, blank, 'Unresolved')]:
        tile(x, 554, color)
        label(x+31, 571, text, 16)
    label(664, 571, 'One square represents two links here.', 16)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--svg', action='store_true')
    if parser.parse_args().svg:
        print(render())
    else:
        report()
