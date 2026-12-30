"""End-to-end CSJEPA1 wire, forecast, comparison and continuation checks."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def packet(i, t):
    v = (i + t // 8) % 16
    return bytes([v, 2*v, 4*v]) * 1024 + bytes([3*v, 5*v]) * 1000


def record(i, frames=20, caption=None, flip=()):
    if caption is None:
        caption = bytes([65 + i % 16]) * 5
    return (b'B' + struct.pack('<I', len(caption)) + caption + struct.pack('<I', frames)
            + b''.join(packet(i + (t in flip), t) for t in range(frames)) + b'E')


def run(*args, data=b'', fail=False, mode='jepa'):
    result = subprocess.run([sys.argv[1], mode, *args], input=data, capture_output=True)
    assert (result.returncode > 0 if fail else result.returncode == 0), (
        args[0], result.returncode, result.stderr[:128])
    return result.stdout.decode('ascii')


def test(root):
    base, partial, full, split, bad = (root / s for s in 'abcde')
    first = b''.join(record(i) for i in range(16))
    second = b''.join(record(i, 19) for i in range(16, 32))
    info = run('fit', base, '-', data=first)
    assert info.startswith('CSJEPA1 records 0 frames 0 contexts 16\n')
    assert info == run('info', base)
    run('resume', base, partial, '-', data=first)
    info = run('resume', partial, split, '-', data=second)
    assert info == run('resume', base, full, '-', data=first + second)
    assert info == run('info', full)
    assert info.startswith('CSJEPA1 records 32 frames 624 contexts 16\n')
    frozen = full.read_bytes()
    assert split.read_bytes() == frozen
    run('info', full, fail=True, mode='grow')
    run('resume', full, full, '-', data=first, fail=True)
    for broken in (b'', first[:-1], first + b'X', first + b'B\x01', record(1, 0)):
        run('resume', full, bad, '-', data=broken, fail=True)
        assert not bad.exists()
    bad.write_bytes(frozen[:-1] + bytes([frozen[-1] ^ 1]))
    run('info', bad, fail=True)
    prompt = record(1, 9)
    for k, phases in zip('TIS', (1, 3, 2)):
        forecast = run('forecast', full, k, '-', data=prompt)
        rows = [r.split() for r in forecast.splitlines()]
        assert len(rows) == 32
        assert all(a == 'feature' and int(b) == j and 0 < int(c) < 65536
                   for j, (a, b, c) in enumerate(rows))
        # Only the endpoints of the observation pair are visible.
        assert forecast == run('forecast', full, k, '-', data=record(1, 9, flip=range(1, 8)))
        if k == 'T':
            for cap in (b'', b'different unseen words'):
                assert forecast == run('forecast', full, k, '-', data=record(1, 9, cap))
        for phase in range(phases):
            rows = run('bytes', full, k, str(phase), '-', data=prompt).splitlines()
            assert len(rows) == 256
            bins = [r.split() for r in rows]
            assert all(a == 'byte' and int(b) == j and int(c) > 0
                       for j, (a, b, c) in enumerate(bins))
            assert sum(int(c) for _, _, c in bins) == 1 << 24
        run('bytes', full, k, str(phases), '-', data=prompt, fail=True)
    for invalid in (record(1, 8), prompt + prompt, prompt[:-1]):
        run('forecast', full, 'I', '-', data=invalid, fail=True)
    pair = record(2, 42) + record(6, 42)
    skip = record(7, 41) + record(3, 42)
    no_text = record(0, 42, b'') + record(11, 42)
    result = run('compare', full, '-', data=pair + skip + no_text)
    assert 'records 6 eligible 4 short_pair_exclusions 2 caption_records 2' in result
    assert result.count('groups 2 ') == 4 and result.count('groups 1 ') == 1
    assert result.split().count('groups') == result.split().count('learned_ties') == 5
    assert result.count('readout_q16 ') == 10 and 'raw_ppm' not in result
    assert result == run('compare', full, '-', data=record(6, 42) + record(2, 42) + skip + no_text)
    for invalid in (skip, record(1, 42), pair[:-1]):
        run('compare', full, '-', data=invalid, fail=True)
    ties = run('compare', full, '-', data=record(3, 42)*2)
    assert 'cross I identical_targets 2 ' in ties
    assert ties.count('learned_ppm 500000 ') >= 3
    assert full.read_bytes() == frozen


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
    print('predictive model CLI fixtures passed')
