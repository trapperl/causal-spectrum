"""Bundle a recorded rule repair and synchronized predictions and outcomes offline."""
import argparse
import json
from pathlib import Path

N = 24
STEPS = 32


def _bits(text, n=N*N):
    if not isinstance(text, str) or len(text) != n or set(text) - {'0', '1'}:
        raise ValueError(f'Expected {n} binary digits')
    return text


def _number(value):
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError('Expected a nonnegative integer that fits in the browser')
    return value


def _data(record):
    # Keep only the public example. Never embed a witness, generator or hidden map.
    out = {key: _number(record[key]) for key in ('seed', 'initial_bytes', 'final_bytes')}
    for key in ('start', 'goal', 'known'):
        out[key] = _bits(record[key])
    out['commands'] = _bits(record['commands'], STEPS)
    for key in ('before', 'after', 'actual'):
        frames = record[key]
        if not isinstance(frames, list) or len(frames) != STEPS:
            raise ValueError('Expected 32 boards following the starting board')
        out[key] = [_bits(frame) for frame in frames]
    probes = []
    conflicts = {}
    for row in record['probes']:
        command = _number(row['command'])
        if command != 1:
            raise ValueError('This replay displays vertical checks only')
        board = _bits(row['board'])
        wrong = _bits(row['conflicts'])
        if any(board[col::N].count('1') != 6 for col in range(N)):
            raise ValueError('Expected six vertical readings per column')
        for i, value in enumerate(wrong):
            if board[i] == '1':
                if conflicts.setdefault(i, value) != value:
                    raise ValueError('Conflicting repeat measurement')
                if value == '1' and out['known'][i] == '1':
                    raise ValueError('Initial readings should agree with the initial map')
            elif value == '1':
                raise ValueError('Disagreement outside the probe')
        probes.append(dict(command=command, board=board, conflicts=wrong))
    if not probes:
        raise ValueError('Expected at least one check')
    out['probes'] = probes
    return out


def build(record, destination):
    source = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    data = json.dumps(_data(record), separators=(',', ':'), allow_nan=False)
    Path(destination).write_text(source.replace('/* RECORD */', data), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path, help='Worked example JSON')
    parser.add_argument('destination', type=Path, help='Standalone HTML file')
    args = parser.parse_args()
    build(json.loads(args.record.read_text(encoding='utf-8')), args.destination)
