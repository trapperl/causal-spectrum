"""Replay the 067 export with a 1,488-byte parameter buffer and standard Python."""
from base64 import b64decode
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct

MODEL = Path(__file__).resolve().parents[2]/'results/067-integer-rules/model.json'
CUTS = Struct('<7i')
CHANGE = Struct('<4h')
TABLE_START = 16*CUTS.size
PUSH_START = TABLE_START + 16*8*CHANGE.size
SIZE = PUSH_START + 2*CHANGE.size


def pack_program(obj):
    """Lay out the trained thresholds, sensor tables and command terms in order."""
    if (obj['format'] != '067-additive-q-r-v-w-80ms'
            or len(obj['thresholds']) != 16 or len(obj['tables']) != 16
            or len(obj['push']) != 2):
        raise ValueError('Expected the primary 067 program')
    data = bytearray()
    for cuts in obj['thresholds']:
        if sorted(cuts) != cuts:
            raise ValueError('Thresholds out of order')
        data.extend(CUTS.pack(*cuts))
    for table in obj['tables']:
        if len(table) != 8:
            raise ValueError('Expected eight levels per coordinate')
        for entry in table:
            data.extend(CHANGE.pack(*entry))
    for entry in obj['push']:
        data.extend(CHANGE.pack(*entry))
    return bytes(data)


def predict(program, initial, commands):
    """Only the parameter bytes, four sensor snapshots and the planned pushes enter."""
    history = list(initial)
    if len(program) != SIZE or len(history) != 16:
        raise ValueError('Wrong program or history length')
    for push in commands:
        if push not in (0, 1):
            raise ValueError('Expected left or right')
        delta = list(CHANGE.unpack_from(program, PUSH_START + push*CHANGE.size))
        for j, value in enumerate(history):
            level = bisect_right(CUTS.unpack_from(program, j*CUTS.size), value)
            offset = TABLE_START + (8*j + level)*CHANGE.size
            for k, term in enumerate(CHANGE.unpack_from(program, offset)):
                delta[k] += term
        state = tuple(history[-4+k]+delta[k] for k in range(4))
        history = history[4:] + list(state)
        yield state


def replay(row):
    program = pack_program(row['program'])
    initial = b64decode(row['initial'], validate=True)
    actions = bytes.fromhex(row['actions'])
    snapshot_group = Struct('<16h')
    if len(actions) != 128 or len(initial) != 64*snapshot_group.size:
        raise ValueError('Expected 64 initial histories and two plans per body')
    states = sha256()
    angles = bytearray()
    for i, plan in enumerate(actions):
        history = snapshot_group.unpack_from(initial, (i//2)*snapshot_group.size)
        commands = [(plan >> t) & 1 for t in range(8)]
        for state in predict(program, history, commands):
            states.update(Struct('<4q').pack(*state))
            angles.extend(Struct('<2h').pack(*state[:2]))
    if (angles != b64decode(row['predictions']['rules'], validate=True)
            or states.hexdigest() != row['state_digest']):
        raise ValueError('Export failed to reproduce the saved paths')
    return dict(parameter_bytes=len(program), parameter_sha256=sha256(program).hexdigest(),
                trajectories=len(actions), steps=8, state_digest=states.hexdigest(),
                angle_bytes_matched=len(angles))


if __name__ == '__main__':
    print(json.dumps(replay(json.loads(MODEL.read_text())), indent=2))
