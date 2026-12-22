"""Exploratory replays from recorded proposals. No additional encoder calls."""
import argparse
import json
from pathlib import Path

from .stop_experiment import summarize
from .stop_policy import STAGES, learn_threshold


def replay(row, score, threshold):
    chosen = next((h for h in row['history'] if h[score] >= threshold), None)
    return dict(truth=row['truth'], views=chosen['views'] if chosen else STAGES[-1],
                decision=chosen['proposed'] if chosen else None)


def shuffled_budget(rows):
    """Exact expectation when assigning the same view budgets uniformly at random.

    A forced count is made at the assigned budget. Even abstentions in the
    original schedule cost eight views. Rows within each family are exchangeable
    under this randomization regardless of their actual outcome count.
    """
    expected = 0.
    for t in STAGES:
        allocated = sum(r['views'] == t for r in rows)
        expected += allocated * summarize(rows, t)['correct'] / len(rows)
    return dict(n=len(rows), expected_correct=expected, views=sum(r['views'] for r in rows))


def compare(records, rows):
    subsets = {k: [r for r in rows if r['kind']==k] for k in ('regular','uneven','continuous')}
    results = dict(random_budget={k: shuffled_budget(rs) for k, rs in subsets.items()})
    for score in ('strength', 'gap', 'separation'):
        fit = learn_threshold([dict(r, strength=r[score]) for r in records])
        item = dict(fit=fit)
        for kind, rs in subsets.items():
            decisions = [replay(r, score, fit['threshold']) for r in rs]
            changes = sum((d['decision'], d['views']) != (r['decision'], r['views'])
                          for d, r in zip(decisions, rs))
            if score == 'strength':
                assert not changes
            item[kind] = dict(changed_panels=changes, **summarize(decisions))
        results[score] = item
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = json.loads((args.source/'stop-calibration.json').read_text())['records']
    rows = json.loads((args.source/'stop-panels.json').read_text())
    text = json.dumps(compare(records, rows), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n')
    else:
        print(text)


if __name__ == '__main__':
    main()
