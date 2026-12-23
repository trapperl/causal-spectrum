"""Replay the 068 and 069 compact rule from 1,536 parameter bytes in standard Python."""
import argparse
from base64 import b64decode
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct, error as StructError


STEPS = {'068': 8, '069': 32}
CUTS = Struct('<31i')
CHANGE = Struct('<4h')
TABLE_START = 4*CUTS.size
PUSH_START = TABLE_START + 4*32*CHANGE.size
SIZE = PUSH_START + 2*CHANGE.size
LATEST = Struct('<24x4h')  # Skip the three earlier snapshots in each recorded history.
STATE = Struct('<4q')
ANGLES = Struct('<2h')


def _pack(fmt, values):
    if not isinstance(values, list) or any(type(x) is not int for x in values):
        raise ValueError('Expected a list of signed integers')
    try:
        return fmt.pack(*values)
    except StructError as exc:
        raise ValueError('Invalid parameter count or integer range') from exc


def pack_program(obj):
    """Lay out four sets of cuts, four tables and two command offsets."""
    if (not isinstance(obj, dict) or set(obj) != {'format', 'thresholds', 'tables', 'push'}
            or obj['format'] != '067-additive-q-r-v-w-80ms'
            or len(obj['thresholds']) != 4 or len(obj['tables']) != 4 or len(obj['push']) != 2):
        raise ValueError('Expected a compact rule program')
    data = bytearray()
    for cuts in obj['thresholds']:
        data.extend(_pack(CUTS, cuts))
        if sorted(cuts) != cuts:
            raise ValueError('Thresholds out of order')
    for table in obj['tables']:
        if len(table) != 32:
            raise ValueError('Expected 32 levels per coordinate')
        for entry in table:
            data.extend(_pack(CHANGE, entry))
    for entry in obj['push']:
        data.extend(_pack(CHANGE, entry))
    return bytes(data)


def predict(program, initial, commands):
    """Advance from the latest two angles and two rates, without earlier snapshots."""
    state = tuple(initial)
    if len(program) != SIZE or len(state) != 4 or any(type(x) is not int for x in state):
        raise ValueError('Expected the parameter buffer and four sensor integers')
    for push in commands:
        if type(push) is not int or push not in (0, 1):
            raise ValueError('Expected a left or right command')
        delta = list(CHANGE.unpack_from(program, PUSH_START + push*CHANGE.size))
        for j, value in enumerate(state):
            level = bisect_right(CUTS.unpack_from(program, j*CUTS.size), value)
            offset = TABLE_START + (32*j+level)*CHANGE.size
            for k, term in enumerate(CHANGE.unpack_from(program, offset)):
                delta[k] += term
        state = tuple(a+b for a, b in zip(state, delta, strict=True))
        yield state


def replay(row):
    if row['study'] not in STEPS:
        raise ValueError('Unknown study')
    steps = STEPS[row['study']]
    program = pack_program(row['program'])
    initial = b64decode(row['initial'], validate=True)
    n = 2*(len(initial)//LATEST.size)
    width = steps//8
    actions = bytes.fromhex(row['actions'])
    if (not n or len(initial) % LATEST.size or len(actions) != n*width
            or actions.hex() != row['actions']):
        raise ValueError('Expected complete histories and two command plans per body')
    states = sha256()
    angles = bytearray()
    for i in range(n):
        snapshot = LATEST.unpack_from(initial, (i//2)*LATEST.size)
        plan = int.from_bytes(actions[i*width:(i+1)*width], 'little')
        commands = ((plan >> t) & 1 for t in range(steps))
        for state in predict(program, snapshot, commands):
            states.update(STATE.pack(*state))
            angles.extend(ANGLES.pack(*state[:2]))
    if (angles != b64decode(row['predictions']['compact'], validate=True)
            or states.hexdigest() != row['state_digest']):
        raise ValueError('Export failed to reproduce the saved paths')
    return dict(study=row['study'], parameter_bytes=len(program),
                parameter_sha256=sha256(program).hexdigest(), trajectories=n, steps=steps,
                state_digest=states.hexdigest(), angle_bytes_matched=len(angles))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(json.loads((args.out/'model.json').read_text())), indent=2))
