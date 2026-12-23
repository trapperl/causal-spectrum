"""Resume just before the final cue with no earlier inputs or expected outcomes."""
from pathlib import Path
import sys
import numpy as np
from logic_rules import load
from sense_bytes import encode
from sense_memory import remember, readout


def finish(checkpoint, name, frame, saved):
    if name in checkpoint['fronts']:
        frame = encode(checkpoint['fronts'][name], frame)
    model = checkpoint['models'][name]
    if frame.shape[1] != 1:
        raise ValueError('Only the final cue should be present')
    return readout(model,remember(model,frame,saved))


if __name__ == '__main__':
    model, path, dest = map(Path,sys.argv[1:])
    with np.load(path, allow_pickle=False) as q:
        assert set(q.files) == {'full','bytes','events','raw'}
        checkpoint = load(model)
        np.savez(dest,full=finish(checkpoint,'full',q['events'],q['full']),
                 bytes=finish(checkpoint,'bytes',q['raw'],q['bytes']))
