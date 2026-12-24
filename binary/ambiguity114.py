"""Post-score diagnostics for 114. Do not fit or revise any scored forecast."""
import json
from pathlib import Path

import numpy as np

import scope_inquiry as study
import scope_questions as questions
import shared_run
import stencil_world as world


def compatible(x, y, source, truth, material):
    """Give a diagnostic the true layout and every other direction.

    Count distinct permitted replacements yielding exactly the observed
    eight transitions, including the real direction. Also save a witness.
    """
    matches = []
    for d in questions.WINDOW:
        trial = list(truth)
        trial[material] = d
        if len(set(trial)) == len(trial) and np.array_equal(world.step(x, source, trial), y):
            matches.append(d)
    if truth[material] not in matches:
        raise ValueError('True direction lost in replay')
    alternate = next((d for d in matches if d != truth[material]), None)
    return len(matches), alternate


def audit(record):
    result = record['result']
    if (record['study'] != 114 or result['pilot'] or len(result['worlds']) != 96
            or record['sha256'] != shared_run.digest(result)):
        raise ValueError('Expected scored experiment 114')
    silent = []
    target_alarms = target_false = complete = 0
    replay_alarms = replay_false = 0
    graph = study.design.frozen()
    for i, w in enumerate(result['worlds']):
        seed = result['seed']+i
        source = study.source_field(seed, w['side'])
        target = study.patches._field(seed+50000)
        for bit, a in enumerate(w['actions']):
            truth = tuple(map(tuple, a['truth']))
            answer = tuple(a['answer']) if a['answer'] is not None else None
            known = study._update(tuple(map(tuple, a['passive'])), answer)
            # Run a contradiction check on the existing four target boards.
            # Do not use the target truth to select which origins to inspect.
            x = questions.four_boards(known)
            y = world.step(x, target, truth)
            mask = questions.candidates(x, y)
            indices = [questions.WINDOW.index(d) for d in known]
            count = int((~mask[indices].any(0)).sum())
            target_alarms += int(count > 0)
            # A second check uses just the map decoded from these panels.
            # With complete directions the design separates all destinations.
            routes, accepted = questions.decode(graph, bit, known, x, y)
            prediction = study.design.predict(graph, x, routes, bit)
            errors = int((prediction != y).sum())
            replay_alarms += int(errors > 0)
            if int(accepted.sum()) != a['accepted'][0]:
                raise ValueError('Changed target decoding')
            missed = set(truth)-set(known)
            if not missed:
                complete += 1
                target_false += int(count > 0)
                replay_false += int(errors > 0)
                continue
            if len(missed) != 1 or a['site'] is not None:
                raise ValueError('Expected a single silent omission')
            material = truth.index(next(iter(missed)))
            x = study.patches._scenes(seed, 114002+bit, 8)
            y = world.step(x, source, truth)
            if study.grid._hash(x, y) != a['input']:
                raise ValueError('Changed source data')
            n, alternate = compatible(x, y, source, truth, material)
            silent.append(dict(seed=seed, command=bit, material=material,
                               actual=truth[material], alternatives_including_actual=n,
                               example_alternative=alternate, target_contradictions=count,
                               target_replay_errors=errors))
    return dict(silent=silent, ambiguous=sum(r['example_alternative'] is not None for r in silent),
                complete=complete, target_alarms=target_alarms, target_false=target_false,
                replay_alarms=replay_alarms, replay_false=replay_false)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/114-inquiry/summary.json'
    print(json.dumps(audit(json.loads(path.read_bytes())), sort_keys=True))
