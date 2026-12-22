"""Render the experiment's dependency-free SVG from evaluation output."""
import json
from pathlib import Path
import statistics
import sys


def render(report):
    root = Path(__file__).resolve().parent
    results = json.loads(Path(report).read_text())
    colors = ['#65768E', '#BA5707', '#006E67']
    arms = ['baseline', 'exact', 'spectral']
    labels = ['Baseline', 'Exact grouping', 'Spectral grouping']
    cfg = [('80', 'test', 'Step 80   /   full cue'),
           ('320', 'test', 'Step 320   /   full cue'),
           ('320', 'dimmed', 'Step 320   /   quarter cue · exploratory')]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="617" viewBox="0 0 980 617">',
           '<title>Choosing the correct future on held-out layouts</title>',
           '<desc>For each method and condition the line spans the seed range. '
           'Dots show averages. All models tie at the final full cue.</desc>',
           '<rect width="980" height="617" rx="12" fill="#f8fafc"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def text(x, y, body, size=16, fill='#182b41', bold=400, align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                   f'fill="{fill}" text-anchor="{align}">{body}</text>')

    def scale(v):
        return 235 + (v-88)*50

    text(32, 41, 'Choosing the correct future on unseen layouts', 26, bold=700)
    text(32, 71, 'Accuracy (%)   ·   Dots show means. Lines span the five initializations.', 16)
    for pct in range(88, 101, 2):
        x = scale(pct)
        svg.append(f'<path stroke="#d6dee9" d="M{x},113 V552"/>')
        text(x, 103, pct, 14, '#526476', 500, 'middle')
    text(948, 103, 'Mean', 14, '#526476', 500, 'end')
    for i, (step, split, title) in enumerate(cfg):
        y = 133 + i*150
        svg.append(f'<rect x="23" y="{y-20}" width="934" height="29" rx="5" fill="#e8eef5"/>')
        text(33, y, title, 16, bold=700)
        for j, arm in enumerate(arms):
            records = [r['scores'][step][split] for r in results['runs'] if r['arm']==arm]
            values = [(r if split=='test' else r['0.25'])['retrieval_pct'] for r in records]
            assert all(88 <= v <= 100 for v in values), 'Adjust the plot range for this run'
            height, color, mean = y + 34 + j*34, colors[j], statistics.mean(values)
            text(33, height+6, labels[j], 16, color, 600)
            svg.append(f'<path d="M{scale(min(values))},{height} H{scale(max(values))}" '
                       f'stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
            svg.append(f'<circle cx="{scale(mean)}" cy="{height}" r="7" fill="{color}" '
                       'stroke="#fff" stroke-width="1.5"/>')
            text(948, height+6, f'{mean:.2f}%', 17, color, 700, 'end')
    text(32, 588, 'The axis starts at 88%. With the cue removed, all three methods scored 50% (chance).',
         15, '#526476')
    svg.append('</g></svg>')
    (root / 'results' / 'comparison.svg').write_text('\n'.join(svg)+'\n')


if __name__ == '__main__':
    render(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'results/four-switches.json')
