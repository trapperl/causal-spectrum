"""137. Show both adoption requirements using the saved aggregate scores."""
import json
from pathlib import Path
from xml.sax.saxutils import escape


def render(result):
    panels = (('within', 'Within families', result['within']),
              ('mixed', 'Mixed families', result['streams']['mixed']['pooled']))
    rules = result['rule_order'][1:] + ['random']
    checks = result['decision']['checks']
    count = sum(sum(row.values()) for row in checks.values())
    title = f'Learned allocation passed {count} of 14 checks'
    low, high = -2, 42
    desc = []
    for group, name, panel in panels:
        for key in rules:
            item = panel['versus'][key]
            gain, margin = item['saved'], 2*item['se']
            if not (low < gain-margin <= gain+margin < high and low < panel['mean'][key]/100 < high):
                raise ValueError('Saved gain exceeds chart limits')
            verdict = 'pass' if checks[group][key] else 'miss'
            rule = key.replace('panel_', 'proposed board ')
            desc.append(f'{name}, {rule}, {gain:.2f} ± {margin:.2f} errors saved, {verdict}.')
    ink, muted, teal, orange, blue = '#142e43', '#496277', '#006b68', '#b34006', '#345ac4'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="702" '
           'viewBox="0 0 1160 702" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title>', f'<desc id="desc">{" ".join(desc)}</desc>',
           '<rect width="1160" height="702" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, value, size=17, color=muted, weight=400, anchor='start'):
        svg.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def line(x, y, end, bottom, color, width=1):
        svg.append(f'<line x1="{x:.1f}" y1="{y}" x2="{end:.1f}" y2="{bottom}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    def whisker(left, center, right, y, color):
        line(left, y, right, y, color, 2)
        for x in (left, right):
            line(x, y-5, x, y+5, color, 2)
        svg.append(f'<circle cx="{center:.1f}" cy="{y}" r="4" fill="{color}"/>')

    label(32, 35, 'CAUSAL SPECTRUM     /     137     /     FIFTH OBSERVATION', 15, teal, 700)
    label(32, 82, title, 36, ink, 700)
    label(32, 118, 'Errors saved per world versus each alternative, averaged over budgets of 8, 16 and 24 observations per 32 worlds.', 18)
    whisker(34, 54, 74, 156, ink)
    label(87, 162, 'Mean gain ± 2 paired standard errors')
    line(442, 146, 442, 166, blue, 3)
    label(455, 162, '1% of the alternative’s error')
    label(1128, 162, 'Positive gains favor the learner', 17, ink, 700, 'end')
    line(32, 185, 1128, 185, '#ccdbe2')
    label(32, 222, 'Alternative', 21, ink, 700)
    label(32, 284, 'All unknown signs', 16, muted, 700)
    label(32, 438, 'Proposed board', 16, muted, 700)
    line(32, 559, 1128, 559, '#ccdbe2')
    rows = [311, 350, 389, 465, 504, 543, 586]
    for y, key in zip(rows, rules, strict=True):
        label(32, y+6, key.removeprefix('panel_').capitalize(), 18, ink)
    for left, (group, name, panel) in zip((245, 710), panels, strict=True):
        def pos(value):
            return left+265*(value-low)/(high-low)

        label(left, 222, name, 21, ink, 700)
        label(left+353, 256, 'Gain', 16, muted, 700, 'end')
        label(left+418, 256, 'Check', 16, muted, 700, 'end')
        for tick in range(0, 41, 10):
            label(pos(tick), 256, str(tick), 16, muted, 400, 'middle')
            line(pos(tick), 270, pos(tick), 603, '#8ea3b1' if tick == 0 else '#e2eaf0', 2 if tick == 0 else 1)
        for y, key in zip(rows, rules, strict=True):
            item = panel['versus'][key]
            gain, margin = item['saved'], 2*item['se']
            passed = checks[group][key]
            color = teal if passed else orange
            cut = pos(panel['mean'][key]/100)
            line(cut, y-12, cut, y+12, blue, 3)
            whisker(pos(gain-margin), pos(gain), pos(gain+margin), y, color)
            label(left+353, y+6, f"{item['fraction']:+.2%}", 17, ink, 400, 'end')
            label(left+418, y+6, 'Pass' if passed else 'Miss', 17, color, 700, 'end')
    line(32, 617, 1128, 617, '#ccdbe2')
    label(32, 649, 'A check passes when the dot reaches the blue tick and the bar lies entirely to the right of zero.', 18, ink)
    label(32, 678, 'Each setting uses 128 paired blocks. Both settings must pass against all seven alternatives.', 17)
    return '\n'.join(svg+['</g>', '</svg>'])


if __name__ == '__main__':
    print(render(json.loads(Path('results/137-allocation/summary.json').read_bytes())['result']))
