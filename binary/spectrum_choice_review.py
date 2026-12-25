"""Audit the choice using both actions already evaluated on each held-out world."""
from collections import Counter
import json
from pathlib import Path

from spectrum_choice_worlds import KINDS

ROOT = Path(__file__).resolve().parents[1]/'results/spectrum/choice'


def compare(rows):
    cells = {k: Counter() for k in ('both', 'ask_only', 'think_only', 'neither')}
    lost, saved = [], []
    for row in rows:
        plans = row['plans']
        adaptive, ask, think = (plans[p] for p in ('adaptive', 'targeted', 'think'))
        chose = 'ask' if adaptive['observed'] else 'think'
        control = ask if chose == 'ask' else think
        for key in ('commands', 'query', 'predicted_errors', 'endpoint_errors', 'exact',
                    'certified', 'forecast_errors', 'work', 'memory_bytes', 'revised'):
            if adaptive[key] != control[key]:
                raise ValueError(f"Different {key} for the same action on {row['seed']}")
        category = ('both' if think['exact'] else 'ask_only') if ask['exact'] else (
            'think_only' if think['exact'] else 'neither')
        cells[category][chose] += 1
        if (ask['exact'] or think['exact']) and not adaptive['exact']:
            lost.append(row['seed'])
        if not adaptive['observed'] and adaptive['exact']:
            saved.append(row['seed'])
    return dict(decisions={k: dict(ask=v['ask'], think=v['think']) for k, v in cells.items()},
                missed_opportunities=lost, solved_without_reset=saved)


def report():
    groups = {k: json.loads((ROOT/(k+'.json')).read_bytes()) for k in KINDS}
    return dict(overall=compare([r for g in groups.values() for r in g]),
                one_sender=compare([r for k in ('valid', 'exception', 'broken') for r in groups[k]]))


if __name__ == '__main__':
    print(json.dumps(report(), sort_keys=True, indent=2))
