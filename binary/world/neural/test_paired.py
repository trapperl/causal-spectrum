"""Full-sized synthetic gradient step, shared checkpoint, scoring and clip retrieval."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import compare
import guard
import learner
import paired
import query
import train
from test_training import Tape


class Recordings(Tape):
    digest = 'synthetic'
    captions = [b'']+[b'caption']*1599

    def __len__(self):
        return len(self.captions)


def test(exe):
    torch.set_num_threads(1)
    tape = Recordings()
    assert paired.steps(0, 16, 1600) == 512
    assert paired.steps(1, 0, 1600) == paired.steps(0, 200, 1600) == 1248
    assert paired.steps(2, 0, 1600) == 2048
    assert paired.steps(1, 0, 1200) == 1048
    assert sorted(paired.order(2, 1600)) == list(range(0, 1600, 8))
    flat = {'reference': {'loss': .2}, 'enhanced': {'loss': .3}}
    assert paired.plateau([flat]*6) and not paired.plateau([flat]*5)
    workers = [learner.Arm(bool(i), exe, 'cpu') for i in range(2)]
    for arm in workers:
        arm.paired = True
        arm.step = 512
    workers[1].calibrate(tape)
    clips = [tape.read(i) for i in range(128, 136)]
    paired.joint_group(workers, clips, tape, 128, 0, lambda: None)
    assert [a.step for a in workers] == [516, 516] and workers[1].graph.end == 136
    pin = 'a'*40
    state = train.fresh(pin)
    state.update(train_count=1600, training_digest=tape.digest, epoch=0, group=17,
                 arms=[a.state_dict() for a in workers], curve=[])
    with patch.object(guard, 'ROOT', Path.cwd()), \
            patch.object(guard.subprocess, 'check_output', return_value=pin+'\n'):
        guard.preflight(pin)
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as temp:
        tmp = Path(temp)
        folder = tmp/'pair'
        identity = tape.digest + ':' + guard._digest(Path(exe))
        with guard.Guard(folder, pin, 1, identity) as g:
            g.save(lambda f: torch.save(state, f),
                   lambda f: paired.verify(f, exe, pin, 0, 17, 1600),
                   dict(updates=[516,516]), status='paused')
        rgb, pcm, _ = clips[1]
        (tmp/'clip.rgb').write_bytes(rgb[:16].tobytes())
        (tmp/'clip.pcm').write_bytes(pcm[:16].tobytes())
        for k, name in enumerate(query.ARMS):
            args = SimpleNamespace(run=folder, out=tmp/name, noise=Path(exe), clip=tmp,
                                   start=0, horizon=8, arm=name)
            saved, count = query.checkpoint(args, tape, train.load)
            assert count == 136
            other = learner.Arm(bool(k), exe, 'cpu')
            other.load_state_dict(saved)
            query.query(args, tape, other, count)
            assert np.load(args.out/'prediction.npy', allow_pickle=False).shape == (3,128)
            assert (args.out/'caption.txt').read_bytes() == b'caption'
            assert json.loads((args.out/'summary.json').read_text())['gallery_records'] == 136
            before = compare.evaluate(tape, 136, 139, workers[k].predict)
            assert before == compare.evaluate(tape, 136, 139, other.predict)
    # Repeats never generate extra independent source votes.
    frozen = workers[1].graph.state_dict()
    paired.joint_group(workers, clips, tape, 128, 1, lambda: None)
    assert workers[1].graph.state_dict() == frozen and workers[0].step == workers[1].step == 520


if __name__ == '__main__':
    test(sys.argv[1])
    print('192-window update, replay isolation, both queries and paired checkpoint passed')
