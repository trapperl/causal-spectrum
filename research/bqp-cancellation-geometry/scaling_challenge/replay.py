"""Verify frozen decisions and work counters in a temporary folder. No CSV is overwritten."""
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MEASUREMENTS = ('cpu_ms', 'wall_ms', 'rss_KiB')
EXPECTED = '33d3bd671103cbb2b70dcd56ef2efb375b011f7d313ae8fb4c8d05986bb81946'


def main():
    with TemporaryDirectory() as folder:
        base = Path(folder)
        work = base/'scaling_challenge'
        work.mkdir()
        for name in ('run.py', 'seed.txt'):
            shutil.copyfile(ROOT/name, work/name)
        shutil.copyfile(ROOT.parent/'invariant_spaces.py', base/'invariant_spaces.py')
        raw = (ROOT.parent/'bqp_experiment_v5.py').read_bytes()
        if sha256(raw).hexdigest() != EXPECTED:
            # The V1 prediction workspace had one extra trailing blank line.
            if sha256(raw+b'\n').hexdigest() != EXPECTED:
                raise ValueError('Unexpected bqp_experiment_v5.py content')
            raw += b'\n'
            print('Restored the one trailing blank line in the temporary copy',flush=True)
        (base/'bqp_experiment_v5.py').write_bytes(raw)
        subprocess.run([sys.executable, 'run.py'], cwd=work, check=True)
        for line in (ROOT/'predictions.sha256').read_text().splitlines():
            digest, name = line.split()
            if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Changed original '+name)
            with (work/name).open() as replay, (ROOT/name).open() as frozen:
                count = 0
                for a, b in zip(csv.DictReader(replay), csv.DictReader(frozen), strict=True):
                    for key in MEASUREMENTS:
                        del a[key], b[key]
                    if a != b:
                        raise ValueError((a,b))
                    count += 1
                print(name, count, 'identical deterministic records')


if __name__ == '__main__':
    main()
