"""Build the self-contained Gravity Lab from paired episodes or simulate new ones."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/'results/spectrum/gravity'


def fresh(seed):
    import gravity_check as lab
    from gravity_score import example, paired

    runs = []
    model = json.loads(lab.MODEL.read_bytes())
    for arm, fixed in [('reverse', 'frozen'), ('normal', 'normal_frozen'), ('partial', 'partial_frozen')]:
        s, log, _, last, _ = lab.run(model, arm, 1, seed)
        _, ref, _, stopped, _ = lab.run(model, fixed, 1, seed)
        runs.append(example(arm, s, log, last, paired(ref, stopped)))
    return dict(runs=runs)


def summary(scores):
    n, rows = int(scores['n']), scores['rows']
    def count(arm):
        return rows[arm]['fail'].count(0)
    def timing(name):
        observed = [20*int(v) for v in rows['reverse'][name] if v > 0]
        return f'{median(observed):g} ms ({len(observed)}/{n})' if observed else 'No matches'
    return f"""<details open><summary>Across {n} paired full reversals</summary>
<p>The adaptive controller held <b>{count('reverse')}/{n}</b> with test taps and
<b>{count('passive')}/{n}</b> without. The frozen controller held
<b>{count('frozen')}/{n}</b> with taps and <b>{count('original')}/{n}</b> without.</p>
<p>Median time to recognize the reversed direction was <b>{timing('flip')}</b>.
Five consecutive estimates within 1.47 m/s² of the new value
took <b>{timing('match')}</b>. Five consecutive uses of the original setting
after the return took <b>{timing('recall')}</b>. Times count through the confirming frame.</p>
<p>The stricter test required estimating the reversed field, recalling the original
setting, handling the later shove and finishing at normal gravity.
<b>{sum(rows['reverse']['retained'])}/{n}</b> passed with taps and
<b>{sum(rows['passive']['retained'])}/{n}</b> without them.</p></details>"""


def build(source=OUT, seed=None):
    if seed is None:
        replay = json.loads((source/'replay.json').read_bytes())
        stats = summary(json.loads((source/'scores.json').read_bytes()))
    else:
        replay = fresh(seed)
        stats = ''
    data = json.dumps(replay, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    page = (HERE/'gravity_lab.html.in').read_text().replace('<!-- SCORES -->', stats)
    return page.replace('/* DATA */', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--source', type=Path, default=OUT)
    mode.add_argument('--seed', type=int, help='Simulate a fresh set of three pairs using NumPy')
    args = parser.parse_args()
    args.html.write_text(build(args.source, args.seed))
