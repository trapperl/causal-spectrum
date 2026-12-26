"""Package the measured episodes, or generate fresh recordings, for Diagnostic Lab."""
from argparse import ArgumentParser
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/'results/spectrum/identify'


def compare(rows):
    """Sign test on paired blocks of three interventions, not individual runs."""
    a, b = (rows[arm]['clean'] for arm in ('selected', 'fixed'))
    if len(a) != len(b) or len(a) % 3 or not a:
        raise ValueError('Need complete motor, drag and load blocks')
    per = len(a)//3
    delta = [sum(a[j::per])-sum(b[j::per]) for j in range(per)]
    wins, losses = sum(x > 0 for x in delta), sum(x < 0 for x in delta)
    n = wins+losses
    p = 2*sum(comb(n, k) for k in range(min(wins, losses)+1))/2**n
    return dict(wins=wins, losses=losses, ties=per-n, p=min(1., p))


def summary(book):
    studies = book['studies']
    rows = studies['fresh']['rows']
    n = len(rows['selected']['fail'])
    cells = []
    for name, caption in [('selected', 'Selected pattern'), ('fixed', 'Fixed tap'),
                          ('none', 'No test taps'), ('previous', 'Older controller')]:
        r = rows[name]
        clean = str(sum(r['clean'])) if name != 'previous' else '—'
        cells.append(f"<tr><th>{caption}</th><td>{r['fail'].count(0)}</td>"
                     f"<td>{sum(r['false_field'])}</td><td>{clean}</td></tr>")
    paired = compare(rows)
    stats = studies['drag']['rows']
    size = len(stats['selected']['fail'])
    new, old = (stats[key]['fail'].count(0) for key in ('selected', 'previous'))
    return f"""<details open><summary>Results on {n} new challenges</summary>
<p>Each start includes a hidden change, a silent push, a return to normal and a final shove.
The first three rows use the same new controller.</p>
<table><thead><tr><th>Control</th><th>Held</th><th>False gravity</th><th>Clean passes</th></tr></thead>
<tbody>{''.join(cells)}</tbody></table>
<p><b>Held</b> counts runs that stayed within the balance limits. <b>False gravity</b>
counts runs where the controller adjusted gravity during the change. A <b>clean pass</b>
also requires applying the right correction, avoiding wrong or premature adjustments and
restoring the original settings. The older controller could only adjust gravity.</p>
<p>Counting clean passes for each group of three matched challenges, selected patterns
won {paired['wins']} times, lost {paired['losses']} and tied {paired['ties']} against fixed taps
(two-sided sign test p = {paired['p']:.3g}).</p>
<p>Separately, on the original {size} drag tests the new controller held {new} times
and the previous controller held {old}. The first replay shows the earliest recorded
failure by trial index.</p></details>"""


def fresh(seed, source):
    import identify_check as check
    import identify_score as score
    checkpoint, bank = score.load(source)
    study = check.fresh(8, seed)
    samples = {0: 'Weaker motor', 12: 'More drag', 16: 'Lighter tip', 20: 'Heavier tip'}
    traces = {}
    for mode in ('selected', 'previous'):
        log, _, last, _ = check.run(checkpoint, bank, study, mode)
        traces[mode] = {j: score.trace(log, last, j) for j in samples}
    runs = []
    for j, name in samples.items():
        value = study.value[j]
        detail = (f'Tip mass changes from 0.45 to {value:.2f} kg.'
                  if study.truth[j] == 4 else f'Factor relative to normal is {value:.2f}.')
        note = f'{detail} A silent push arrives at {study.disturbance[j]/50:.2f} s.'
        runs.append(score.pair(study, j, traces, name, note))
    return dict(runs=runs)


def build(source=OUT, seed=None):
    if seed is None:
        replay = json.loads((source/'replay.json').read_bytes())
        stats = summary(json.loads((source/'scores.json').read_bytes()))
    else:
        replay, stats = fresh(seed, source), ''
    data = json.dumps(replay, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    page = (HERE/'identify_lab.html.in').read_text().replace('<!-- SCORES -->', stats)
    return page.replace('/* DATA */', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--source', type=Path, default=OUT)
    parser.add_argument('--seed', type=int, help='Run fresh simulations with NumPy')
    args = parser.parse_args()
    args.html.write_text(build(args.source, args.seed))
