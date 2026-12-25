"""Package scored board trajectories for the offline 32-step comparison."""
from base64 import b64encode
import json
import math
from operator import index
from pathlib import Path

N = 24
HORIZON = 32
ARMS = ('spectrum', 'transformer_1', 'transformer_2', 'transformer_3', 'basic')


def _bits(value, length):
    if not isinstance(value, str) or len(value) != length or set(value) - {'0', '1'}:
        raise ValueError(f'Expected {length} binary digits')
    return value


def _board(value):
    bits = _bits(value, N*N)
    return b64encode(int(bits, 2).to_bytes(N*N//8, 'big')).decode('ascii')


def _arm(source):
    ms = float(source['ms'])
    if not math.isfinite(ms) or ms < 0:
        raise ValueError('Expected nonnegative, finite CPU milliseconds')
    late = bool(source['late'])
    fallback = bool(source.get('fallback', False))
    if late and fallback:
        raise ValueError('A scored fallback cannot also be a timeout')
    arm = dict(ms=ms, late=late, fallback=fallback)
    if not late:
        # The caller supplies the accepted path, including on a fallback.
        frames = source['frames']
        if len(frames) != HORIZON:
            raise ValueError('Expected one frame after each move')
        arm.update(commands=_bits(source['commands'], HORIZON),
                   frames=[_board(frame) for frame in frames])
    return arm


def _number(value):
    number = index(value)
    if abs(number) >= 2**53:
        raise ValueError('Seed cannot be represented exactly in the browser')
    return number


def build(records, destination, *, starts=None):
    """Write one HTML file. Only public inputs and executed, scored paths enter it.

    Pass three training seeds in transformer_1, _2, _3 order to label the starts.
    The caller supplies ASCII binary frames in row-major order and CPU time in ms.
    A late response earns no score or path. A fallback uses the path available
    before the deadline and reports the full cost.
    """
    worlds = [dict(seed=_number(row['seed']), start=_board(row['start']),
                   goal=_board(row['goal']),
                   arms={k: _arm(row['arms'][k]) for k in ARMS}) for row in records]
    if not worlds or len({row['seed'] for row in worlds}) != len(worlds):
        raise ValueError('Supply at least one world, with distinct seeds')
    labels = None if starts is None else list(map(_number, starts))
    if labels is not None and len(labels) != 3:
        raise ValueError('Expected exactly three training seeds')
    data = json.dumps(dict(worlds=worlds, starts=labels), separators=(',', ':'))
    template = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    Path(destination).write_text(template.replace('/* RESULTS */', data), encoding='utf-8')
