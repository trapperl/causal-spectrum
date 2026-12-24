"""Plot the effect of one extra step on retries with identical timing."""
import json

import diagnose124


MEASURES = (('kept_next', 'Goal prefix one step later'),
            ('kept_end', 'Generating word at the end'),
            ('solved', 'Exact final board'))


def render(record):
    long = diagnose124.run(record)['long']
    raw = long['raw']
    title = 'What did one more step of protection change?'
    desc = ' '.join(f"{name} in {raw['same'][k]} ordinary and {raw['two'][k]} guarded retries."
                    for k, name in MEASURES)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="530" viewBox="0 0 1000 530"',
           ' role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
           '<rect width="1000" height="530" fill="white"/><g font-family="DejaVu Sans,sans-serif">']
    ink, muted = '#162e42', '#465d6e'
    methods = [('same', 'Ordinary next step', '#426991'), ('two', 'One child per new parent', '#007567')]

    def text(x, y, value, size=17, color=muted, bold=False):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}">{value}</text>')

    def box(x, y, width, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{h}" fill="{color}"/>')

    text(30, 44, title, 27, ink, True)
    retries = long['retries']
    sample = f"{retries} retries" if retries != 1 else "one retry"
    text(30, 79, f'On {sample} at 24 or 32 steps, both methods promoted the same four plans at the same step.')
    for j, (_, name, color) in enumerate(methods):
        x = 320+275*j
        box(x, 113, 16, 16, color)
        text(x+25, 127, name, 17, color, True)
    peak = max([1]+[raw[m][k] for m in raw for k, _ in MEASURES])
    for i, (k, name) in enumerate(MEASURES):
        y = 165+92*i
        text(30, y+32, name, 18, ink, k == 'solved')
        for j, (method, _, color) in enumerate(methods):
            n = raw[method][k]
            width = 565*n/peak
            box(320, y+29*j, width, 20, color)
            text(330+round(width), y+16+29*j, n, 17, color, True)
    box(30, 425, 930, 1, '#cedce3')
    text(30, 463, f"The rule changed which candidates survived in {long['changed_sets']} of {retries} cases."
                   ' Each search used the same budget.')
    text(30, 493, 'The first two rows track the generating commands. Any word reaching the goal counts in the last row.')
    return '\n'.join([*svg, '</g></svg>', ''])


if __name__ == '__main__':
    print(render(json.loads((diagnose124.FOLDER/'summary.json').read_bytes())), end='')
