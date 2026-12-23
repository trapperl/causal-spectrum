"""Train or query one saved lamp model. Requires only NumPy and world_model.py."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import world_model as wm


_FIELDS = {'state', 'switches', 'button', 'next_state'}
_INPUT_LIMIT = 1 << 20
_LINE_LIMIT = 1 << 16


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def transitions(rows):
    """Group real observations by button, preserving repeats and their input order."""
    if not isinstance(rows, list) or not 4 <= len(rows) <= 1024:
        raise ValueError('Expected a JSON array of 4 to 1024 observations')
    x, y = [[] for _ in range(4)], [[] for _ in range(4)]
    for i, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or set(row) != _FIELDS or
                any(type(v) is not int or not 0 <= v <= (3 if k == 'button' else 15)
                    for k, v in row.items())):
            raise ValueError(f'Observation {i} requires button 0..3 and integer state, '
                             'switches and next_state 0..15')
        b = row['button']
        x[b].append(row['state'] + 16*row['switches'])
        y[b].append(row['next_state'])
    if len(set(map(len, x))) != 1:
        raise ValueError('Supply the same number of observations for each of the four buttons')
    return np.array([x], np.int64), np.array([y], np.int64)


def _fit(args):
    if args.observations == '-':
        data = sys.stdin.buffer.read(_INPUT_LIMIT + 1)
    else:
        source = Path(args.observations)
        if args.output != '-' and Path(args.output).exists() and source.samefile(args.output):
            raise ValueError('The model and observations need separate paths')
        with source.open('rb') as stream:
            data = stream.read(_INPUT_LIMIT + 1)
    if len(data) > _INPUT_LIMIT:
        raise ValueError('Training JSON exceeds 1 MiB')
    x, y = transitions(json.loads(data, object_pairs_hook=_unique))
    model = wm.fit(x, y, degree=args.degree, k=args.k)
    if args.output == '-':
        return json.loads(wm.dumps(model))
    wm.save(model, args.output)
    return dict(samples_per_button=model['samples'], degree=model['degree'], k=model['k'])


def _print(obj):
    print(json.dumps(obj, separators=(',', ':'), allow_nan=False), flush=True)


def serve(model, stream):
    """One read-only request per line, one flushed JSON reply in the same order."""
    while line := stream.readline(_LINE_LIMIT + 1):
        if len(line) > _LINE_LIMIT:
            while line and not line.endswith(b'\n'):
                line = stream.readline(_LINE_LIMIT + 1)
            _print(dict(error='Request exceeds 64 KiB'))
            continue
        try:
            request = json.loads(line, object_pairs_hook=_unique)
            reply = wm.tool(model, request)
        except (ValueError, RecursionError):
            reply = dict(error='Invalid request. See the tools command for accepted arguments.')
        _print(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit', help='Fit a model to observed transitions',
                              description='Supply a JSON array of {state, switches, button, '
                              'next_state} objects with 1..256 observations per button, '
                              'equal counts for all four buttons. Lamps and switches use '
                              'integer masks 0..15. Buttons are numbered 0..3.')
    fit.add_argument('observations', help='Input file or - for stdin')
    fit.add_argument('output', help='Model file or - for stdout')
    fit.add_argument('--degree', type=int, choices=(1, 2, 3, 8), default=2)
    fit.add_argument('--k', type=int, default=4, help='Terms per lamp and button (default 4)')
    commands.add_parser('tools', help='Print JSON tool definitions for an external host')
    for name, help_text in [('predict', 'Predict next lamps and four absolute vote margins'),
                            ('vector', 'Return next bits and scaled signed votes, low bit first'),
                            ('plan', 'Find a predicted path of at most two button presses'),
                            ('tool', 'Read JSON lines with name and arguments from stdin')]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument('model', type=Path)
        if name == 'tool':
            continue
        p.add_argument('--state', type=int, required=True)
        if name == 'plan':
            p.add_argument('--goal', type=int, required=True)
            p.add_argument('--controls', help='JSON array of allowed {switches, button} objects')
        else:
            p.add_argument('--switches', type=int, required=True)
            p.add_argument('--button', type=int, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'fit':
            return _print(_fit(args))
        if args.command == 'tools':
            return _print(wm.TOOLS)
        model = wm.load(args.model)
        if args.command == 'tool':
            return serve(model, sys.stdin.buffer)
        if args.command == 'plan':
            controls = None
            if args.controls is not None:
                controls = json.loads(args.controls, object_pairs_hook=_unique)
                if not isinstance(controls, list):
                    raise ValueError('Expected an array of controls')
            return _print(wm.plan(model, args.state, args.goal, controls))
        inputs = dict(state=args.state, switches=args.switches, button=args.button)
        if args.command == 'vector':
            return _print(wm.vector(model, **inputs).tolist())
        _print(wm.tool(model, dict(name='predict', arguments=inputs)))
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
