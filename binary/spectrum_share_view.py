"""Build a self-contained viewer of the two-model transfer experiment."""
import argparse
import json
from pathlib import Path

N, STEPS = 24, 32
ARMS = ('pair', 'a', 'b', 'silent', 'direct', 'central')


def _integer(value):
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError('Expected a nonnegative safe integer')
    return value


def _bits(value, size=N*N):
    if not isinstance(value, str) or len(value) != size or set(value) - set('01'):
        raise ValueError(f'Expected {size} binary digits')
    return value


def _case(record, *, repair=False):
    # Whitelist the public replay fields. No witness or simulator state.
    data = {k: _integer(record[k]) for k in
            ('batch', 'target', 'layouts', 'budget', 'packet_bytes')}
    if not 1 <= data['target'] <= data['layouts']:
        raise ValueError('Invalid target number')
    data.update({k: _bits(record[k]) for k in ('start', 'goal')})
    data['rows'] = {}
    alternatives = tuple(k for k in ('ties_a', 'ties_b') if k in record['rows'])
    for name in ARMS + alternatives:
        raw = record['rows'][name]
        row = {k: _integer(raw[k]) for k in ('resets', 'here', 'wire', 'hits')}
        if repair:
            row['spare_before'] = _integer(raw['spare_before'])
        if 'cpu_ms' in raw:
            row['cpu_ms'] = _integer(raw['cpu_ms'])
        if row['hits'] > data['layouts'] or row['here'] > row['resets']:
            raise ValueError('Invalid cost or score')
        if raw['commands'] is None:
            if raw['path'] != [] or raw['errors'] is not None:
                raise ValueError('An abstention has no replay')
            row.update(commands=None, errors=None, path=[])
        else:
            if not isinstance(raw['path'], list) or len(raw['path']) != STEPS:
                raise ValueError('Expected 32 simulated boards')
            path = [_bits(board) for board in raw['path']]
            distance = sum(x != y for x, y in zip(path[-1], data['goal']))
            if _integer(raw['errors']) != distance:
                raise ValueError('Reported errors disagree with the final board')
            row.update(commands=_bits(raw['commands'], STEPS), errors=distance, path=path)
        data['rows'][name] = row
    return data


def _data(record):
    data = _case(record)
    data.update({k: _bits(record[k]) for k in
                 ('source_a', 'source_b', 'check', 'relation')})
    if any(data['check'][c::N].count('1') != 6 for c in range(N)):
        raise ValueError('Expected six vertical checks per column')
    if record.get('composition') == 'xor':
        data['composition'] = 'xor'
        if 'fallback' in record:
            bank = record['fallback']
            if (not isinstance(bank, list) or len(bank) != N or
                    any(not isinstance(col, list) or
                        any(_integer(word) >= 1 << N for word in col)
                        for col in bank)):
                raise ValueError('Expected 24 lists of 24-bit patterns')
            data['fallback'] = bank
        if 'horizontal' in record:
            data['horizontal'] = _bits(record['horizontal'])
    elif 'horizontal' in record or 'earlier' in record:
        if 'horizontal' not in record or not isinstance(record.get('earlier'), list):
            raise ValueError('Provide horizontal observations and earlier masks together')
        data['horizontal'] = _bits(record['horizontal'])
        data['earlier'] = [_bits(mask) for mask in record['earlier']]
    if 'horizontal' in data:
        # Never embed the unmeasured vertical relationship in the interactive lab.
        data['relation'] = ''.join(v if checked == '1' else '0'
                                   for v, checked in zip(data['relation'], data['check']))
    if 'repairs' in record:
        if not isinstance(record['repairs'], list):
            raise ValueError('Expected additional replays as a list')
        data['repairs'] = [_case(case, repair=True) for case in record['repairs']]
        if data['repairs'] and not {'ties_a', 'ties_b'} <= data['rows'].keys():
            raise ValueError('The spare-reset comparison needs both stronger solo replays')
        if any(case['rows'].keys() != data['rows'].keys() for case in data['repairs']):
            raise ValueError('Every replay must include the same approaches')
    return data


def build(record, destination):
    """Embed only the verified replay in an offline HTML document."""
    template = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    payload = json.dumps(_data(record), allow_nan=False, separators=(',', ':'))
    Path(destination).write_text(template.replace('/* RECORD */', payload), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path, help='Replay JSON')
    parser.add_argument('destination', type=Path, help='Output HTML')
    args = parser.parse_args()
    build(json.loads(args.record.read_text(encoding='utf-8')), args.destination)
