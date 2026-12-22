"""Recompute all predictions without overwriting the committed calls."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from experiment import HERE, run, sha


def reproduce():
    with TemporaryDirectory() as directory:
        for line in (HERE/'predictions.sha256').read_text().splitlines():
            digest, name = line.split()
            saved = HERE/name
            if sha(saved.read_bytes()) != digest:
                raise ValueError('original digest mismatch for '+name)
            new = Path(directory)/name
            run(saved.stem, new)
            with saved.open() as a, new.open() as b:
                count = 0
                for x,y in zip(csv.DictReader(a),csv.DictReader(b),strict=True):
                    for key in ('cpu_ms','wall_ms','peak_KiB'):
                        del x[key],y[key]
                    if x != y:
                        raise ValueError((x,y))
                    count += 1
            print(name,count,'matching deterministic records',flush=True)


if __name__=='__main__':
    reproduce()
