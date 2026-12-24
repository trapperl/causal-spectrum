"""Render paired long-goal gains and timing directly from recorded ranks."""
import json

import timing123


FOLDER = timing123.replay123.FOLDER
METHODS = [('floor', 'Time-based floor'), ('fixed', 'Repeated bonus'),
           ('scheduled', 'Bonus at step 7'), ('learned', '122 ranker'),
           ('outcome', '123 stopping rule')]


def render(record):
    report = timing123.run(record)
    stats = record['result']['stats']
    def total(policy, field):
        return sum(stats[d][policy][field] for d in ('24', '32'))

    base = total('log', 'goals')
    n = len(record['result']['worlds'])*2
    trials = total('retry_outcome', 'retries')
    hits = {k: total('retry_'+k, 'goals') for k, name in METHODS}
    if (not record['result']['decision']['forecasts'] or
            any(total('retry_'+k, 'retries') != trials or total('retry_'+k, 'losses') for k in hits)):
        raise ValueError('Need comparable protected retries')
    timings = report['outcome']['timing']
    if sum(timings.values()) != trials:
        raise ValueError('Unmatched retries')
    ink, muted, teal, blue = '#162e42', '#465d6e', '#007567', '#426991'
    title = 'How many missed goals did a second search solve?'
    desc = ' '.join(f'{name} added {hits[k]-base}.' for k, name in METHODS)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540"',
           ' role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
           '<rect width="1000" height="540" fill="white"/><g font-family="DejaVu Sans,sans-serif">']

    def label(x, y, s, size=17, color=muted, bold=False, anchor='start'):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{s}</text>')

    def box(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>')

    label(30, 43, title, 27, ink, True)
    label(30, 78, f'Log solved {base} of {n} long goals. Each method retried the same {trials} misses at 24 or 32 steps.')
    label(30, 129, 'Extra goals solved', 21, ink, True)
    label(493, 129, 'Total', 16, muted, False, 'end')
    label(558, 129, 'When did 123 intervene?', 21, ink, True)
    box(528, 111, 1, 293, '#cedce3')
    peak = max([1]+[value-base for value in hits.values()])
    for j, (k, name) in enumerate(METHODS):
        y, count = 177+51*j, hits[k]-base
        color = teal if k == 'outcome' else blue
        label(30, y, name, 17, ink, k == 'outcome')
        width = count*167/peak
        box(225, y-15, width, 16, color)
        label(234+width, y, str(count), 17, color, True)
        label(493, y, str(hits[k]), 17, ink, True, 'end')
    label(558, 164, 'Relative to the step when log discarded')
    label(558, 190, 'the prefix that generated the goal')
    for j, (key, name) in enumerate([('before', 'Earlier'), ('at', 'Same step'), ('after', 'Later'),
                                     ('none', 'No change')]):
        y, count = 238+47*j, timings.get(key, 0)
        label(558, y, name, 17, ink)
        box(690, y-15, 214, 16, '#edf2f4')
        box(690, y-15, 214*count/max(1, trials), 16, teal if key == 'at' else blue)
        label(958, y, str(count), 17, ink, True, 'end')
    box(30, 421, 930, 1, '#cedce3')
    label(30, 463, 'The original plan wins ties. Each retry keeps eight options and uses only the predicted endpoint')
    label(30, 492, 'to choose a plan. The timing comparison uses the answer key after both searches have finished.')
    return '\n'.join([*svg, '</g></svg>', ''])


if __name__ == '__main__':
    print(render(json.loads((FOLDER/'summary.json').read_bytes())), end='')
