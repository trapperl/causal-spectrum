"""Run with OLD_WORLD NEW_WORLD. All inputs are disposable hand fixtures."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def packet(tag, data, stride=1):
    return struct.pack('<cII', tag, stride, len(data)) + data


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def exercise(old, new, root):
    def run(world, *args, stdin=b'', reject=False):
        p = subprocess.run([world, 'grow', *args], input=stdin, capture_output=True,
                           cwd=root, timeout=60)
        if reject:
            check(p.returncode > 0, f'{args[0]} should have failed cleanly')
        else:
            check(p.returncode == 0, f'{args[0]} failed: {p.stderr[:500]!r}')
        return p.stdout

    def inference(world, model, prompt, score_input):
        # Trace metadata can change across formats. Compare the actual laws.
        outputs = []
        for kind in 'RTIS':
            lines = run(world, 'next', model, kind, *prompt, stdin=prefix).splitlines()
            values = [line.split() for line in lines if line.startswith(b'byte ')]
            check([int(i) for _, i, _ in values] == list(range(256)), 'incomplete law')
            masses = [int(q) for _, _, q in values]
            check(min(masses) >= 1 and sum(masses) == 1 << 24, 'invalid law')
            draw = run(world, 'generate', model, kind, '91', '749', *prompt, stdin=prefix)
            check(len(draw) == 91, 'incomplete generation')
            outputs.append((masses, draw))
        score = run(world, 'score', model, '-', stdin=score_input)
        rows = [s.split()[:6] for s in score.splitlines() if s.startswith(b'channel ')]
        check(len(rows) == 8 and all(int(r[3]) > 0 for r in rows), 'missing score')
        return outputs, rows

    # One accepted cross-channel map and another trial awaiting confirmation.
    def pair(i):
        return (b'B' + packet(b'T', bytes([i % 4])) +
                packet(b'I', bytes([50 + i % 2, 77, 77]), 3) + b'E')

    pairs = b''.join(pair(i) for i in range(768))
    prefix = (b'B' + packet(b'R', b'\0BE\xff') + packet(b'S', b'\0\xff\xff\x7f', 2)
              + packet(b'T', b'\x01'))
    rest = packet(b'I', b'3MM', 3) + packet(b'T', b' end') + b'E'
    tail = b''.join(pair(i) for i in range(769, 1050))
    for opened in (False, True):
        folder = root / ('open' if opened else 'closed')
        folder.mkdir()
        v1, v2, direct, via, part, split = [folder / f'{name}.csw' for name in
                                            ('old', 'new', 'direct', 'via', 'part', 'split')]
        run(old, 'train', v1, '-', stdin=pairs + (prefix if opened else b''))
        saved = v1.read_bytes()
        check(saved.startswith(b'CSWORLD8\x01\0\0\0'), 'expected an original revision 1 writer')
        info = run(old, 'info', v1).split()
        check(int(info[info.index(b'pending') + 1]) > 0, 'missing pending trial')
        check(int(info[info.index(b'pooled_maps') + 1]) > 0, 'missing admitted map')
        run(new, 'upgrade', v1, v1, reject=True)
        run(new, 'upgrade', v1, v2)
        upgraded = v2.read_bytes()
        check(upgraded.startswith(b'CSWORLD8\x02\0\0\0'), 'expected a revision 2 writer')
        run(new, 'upgrade', v1, v2, reject=True)
        run(old, 'info', v2, reject=True)
        prompt = () if opened else ('-',)
        observations = rest + prefix + rest if opened else prefix + rest
        expected = inference(old, v1, prompt, observations)
        for model in (v1, v2):
            check(inference(new, model, prompt, observations) == expected,
                  'migration changed probabilities, sampled bytes or frozen costs')

        # Split during a source, after its RGB map has fired. The two save
        # points exercise both inherited state and new in-progress state.
        left = (b'' if opened else prefix) + packet(b'I', b'3MM', 3)
        right = packet(b'T', b' end') + b'E' + tail
        run(new, 'resume', v1, direct, '-', stdin=left + right)
        run(new, 'resume', v2, via, '-', stdin=left + right)
        run(new, 'resume', v2, part, '-', stdin=left)
        run(new, 'resume', part, split, '-', stdin=right)
        check(direct.read_bytes() == via.read_bytes() == split.read_bytes(),
              'direct, upgraded and split continuations diverged')
        check(v1.read_bytes() == saved and v2.read_bytes() == upgraded, 'input was modified')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 -B test_migration.py OLD_WORLD NEW_WORLD')
    scratch = Path(__file__).resolve().parents[3] / 'runs'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        exercise(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(folder).resolve())
    print('CSWORLD8 migration fixtures passed')
