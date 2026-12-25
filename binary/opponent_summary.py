"""Summarize saved scores, keeping misses, false switches and regressions visible."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def wins(row):
    return row['lab']+row['extra']


def summary(rows):
    all_blocks = [b for r in rows for b in r['blocks']]
    transitions = [b for r in rows for b in r['blocks'][1:]]
    ends = [r['blocks'][-1] for r in rows]
    returns = [b for b in transitions if b['script'] != 'A' and b['attempts'] == 32]
    result = dict(
        first_B_C={name: mean(wins(b) for b in transitions if b['script'] == name
                              and b['attempts'] == 256) for name in 'BC'},
        return_B_C={name: mean(wins(b) for b in returns if b['script'] == name)
                    for name in 'BC'},
        lost_B_C=sum(b['lost'] for b in returns),
        gained_B_C=sum(b['gained'] for b in returns),
        immediate_A=mean(wins(r['immediate']) for r in rows),
        final_A=mean(map(wins, ends)),
        lost_A=sum(b['lost'] for b in ends),
        gained_A=sum(b['gained'] for b in ends),
        changed_A=sum(r['changed_lines'] for r in rows),
        mean_after_switch=mean(map(wins, transitions)),
        practice=sum(b['practice'].get('mate', 0) for b in all_blocks),
        discarded=sum(b['practice'].get('reserved', 0) for b in all_blocks))
    if 'switches' in ends[0]:
        changes = [s for b in all_blocks for s in b['switches']]
        delays = [b['delay'] for b in transitions if b['delay'] is not None]
        result.update(correct_switches=sum(not s['wrong'] for s in changes),
                      wrong_switches=sum(s['wrong'] for s in changes),
                      missed=sum(b['delay'] is None for b in transitions),
                      already_active=delays.count(0),
                      wrong_at_end=sum(b['active'] != b['target'] for b in transitions),
                      attempts=[min(delays), median(delays), max(delays)] if delays else [],
                      neutral=sum(b['neutral'] for b in all_blocks),
                      withheld=sum(b['withheld'] for b in all_blocks),
                      slots=[b['slots'] for b in ends],
                      size_range=[min(b['bytes'] for b in ends), max(b['bytes'] for b in ends)])
        if 'stationary' in rows[0]:
            result['stationary_switches'] = sum(len(r['stationary']['switches']) for r in rows)
    return result


def summarize(data):
    return {mode: summary([r for r in data['runs'] if r['mode'] == mode])
            for mode in dict.fromkeys(r['mode'] for r in data['runs'])}


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/spectrum/opponents/scores.json'
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    print(json.dumps(summarize(json.loads(path.read_text())), indent=2))
