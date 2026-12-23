"""Decode one recorded 059 trajectory from the scored model. No simulator calls."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np

from glide_verify import _read
from living_film import Tape


def decode(model):
    data = model['tape']
    if model['study'] != '059' or data['dt'] != .02:
        raise ValueError('Expected an experiment 059 recording')
    path = np.frombuffer(b64decode(data['angles'], validate=True), '<i2').reshape(-1, 2)/10000
    motor = np.frombuffer(b64decode(data['motor'], validate=True), 'i1')/4
    if len(path) != len(motor)+1 or len(motor) != model['ticks'] or np.max(abs(motor)) > 5.:
        raise ValueError('Bad recording dimensions or command')
    change, alarm = data['change'], data['alarm']
    if not 0 < change < len(motor) or alarm is not None and not 0 <= alarm < len(motor):
        raise ValueError('Event outside the recording')
    events = [(change, 'change', 'Rods changed without warning')]
    if alarm is not None:
        events.append((alarm, 'detect', 'Prediction error triggered an alarm'))
    info = {1: 'First fit · 512 measured transitions',
            2: 'Revised fit · 3,572 measured transitions',
            3: 'Using the same plan as attempt 2',
            4: 'New fit · 1,600 more transitions' if alarm is not None else 'No alarm · keep the previous plan'}
    notes = {'Brake': 'Motor damping slows both links',
             'Explore': 'Collect the first 512 measurements',
             'Explore further': 'Add new motion to the earlier observations',
             'Probe again': 'Check the motion with 1,600 new steps'}
    segments = []
    t = 0
    for row in data['phases']:
        a, b = row['start'], row['end']
        if a != t or not a < b <= len(motor):
            raise ValueError('Gap or overlap')
        lengths = data['new'] if a >= change else data['old']
        if a < change <= b:
            lengths = [data['old'] if k < change else data['new'] for k in range(a, b+1)]
        segment = dict(phase=row['phase'], speed=row['speed'], attempt=row['attempt'],
                       note=info.get(row['attempt'], notes.get(row['phase'], '')),
                       outcome=row['outcome'], path=path[a:b+1].tolist(),
                       torque=motor[a:b].tolist(), lengths=lengths, mass=data['mass'],
                       events=[dict(step=k-a, kind=kind, label=label)
                               for k, kind, label in events if a <= k < b])
        segments.append(segment)
        t = b
    result = dict(title='Learning to swing', dt=data['dt'], base=model['base'],
                  system=model['system'], segments=segments)
    movie = Tape(result)
    if t != len(motor) or [x['attempt'] for x in movie.outcomes] != [1, 2, 3, 4]:
        raise ValueError('Truncated recording or missing result')
    np.testing.assert_array_equal(movie.path, path)
    np.testing.assert_array_equal(movie.torque, motor)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tape = decode(_read(args.model))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(tape, handle, allow_nan=False, separators=(',', ':'))
    print('Recorded', tape['base'], tape['system'], 'with outcomes',
          [s['outcome'] for s in tape['segments'] if s['outcome']])
