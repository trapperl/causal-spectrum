"""Torch CPU integration. A real paired step, growth, an update and a private reload."""
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import continue174 as job
import growing
import guard
import learner
import paired
import parent174
import query
import roles
import test_refresh
import train
from test_paired import Recordings

PIN = 'a'*40
DIGEST = 'b'*64


class Tape(Recordings):
    ends = tuple(range(0, 64*1601, 64))


def fixture(tape, exe):
    # Set only clocks by fixture. Run a real full-width update on both sides
    # to populate optimizer moments, gradient balances and EMA weights.
    arms = [learner.Arm(bool(i), exe, 'cpu') for i in range(2)]
    for a in arms:
        a.paired = True
        a.step = 512
    enhanced = arms[1]
    enhanced.calibrate(tape)
    enhanced.graph.end = 1200
    role = roles.Role(73, [0, 11], 0, [[48, p, 4] for p in (48, 0, 0, 48)], 1, -1, 256)
    enhanced.graph.scopes[0].graph.live.append(role)
    for a in arms:
        a.step = paired.steps(1, 0, 1200)-4
    paired.joint_group(arms, [tape.read(j) for j in range(8)], tape, 0, 1, lambda: None)
    row = {'pass': 1, 'steps_per_model': arms[0].step, 'reference': dict(records=400),
           'enhanced': dict(records=400)}
    parent = train.fresh(parent174.PIN173)
    parent.update(epoch=1, group=0, curve=[row], training_digest=tape.digest,
                  epoch_base=[a.losses['base'] for a in arms], arms=[a.state_dict() for a in arms])
    cursor = dict(passes=1, updates=[a.step for a in arms], curve=[row], versions=parent['versions'])
    buf = io.BytesIO()
    torch.save(parent, buf)
    buf.seek(0)
    return parent174._read(buf, exe, tape, cursor), role


def boundary(obj, arms, tape, exe, stats):
    """Commit group zero with empty evidence and untrained new directions."""
    stage = job.Stage(2)
    obj['curve'].append({'pass': 2, 'growth': stats})
    obj.update(epoch=2, group=0, stage=stage.state_dict(), arms=[a.state_dict() for a in arms])
    assert obj['stage']['error'].numel() == 0
    identity = DIGEST+':'+tape.digest+':'+guard._digest(Path(exe))
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as tmp, \
            patch.object(guard, '_verified', (PIN, guard.now(), guard.utc())):
        with guard.Guard(Path(tmp)/'pair', PIN, 1, identity) as g:
            g.save(lambda f: torch.save(obj, f),
                   lambda f: job.verify(f, exe, DIGEST, PIN, tape.digest, 2, 0),
                   dict(updates=[a.step for a in arms], passes=2, group=0), status='complete')
            saved = g.load(job.load)
    loaded, fresh = job.restore(saved, exe, 'cpu', DIGEST, PIN, tape.digest)
    assert fresh.bank.cursor == 0 and fresh.bank.state_dict() == stage.bank.state_dict()
    assert loaded[1].centers == arms[1].centers and saved['curve'] == obj['curve']
    assert loaded[1].graph.state_dict() == arms[1].graph.state_dict()
    for p in loaded[1].model.corrections.values():
        assert p not in loaded[1].optimizer.state and torch.count_nonzero(p).item() == 0
    return saved, loaded, fresh


def test(exe):
    torch.set_num_threads(1)
    tape = Tape()
    parent, role = fixture(tape, exe)
    obj = job.start(parent, DIGEST, PIN)
    arms, stage = job.restore(obj, exe, 'cpu', DIGEST, PIN, tape.digest)
    for arm, state in zip(arms, parent['arms']):
        for k, v in arm.model.state_dict().items():
            assert torch.equal(v, state['net'][k])
        assert arm.step == 1048
        for idx, moment in arm.optimizer.state_dict()['state'].items():
            for k, value in moment.items():
                assert torch.equal(value, state['optimizer']['state'][idx][k])

    # A complete structured census links an inherited XOR to a directional
    # error on image, with zero error on the other two channels.
    test_refresh.finish(stage.bank, stage.order)
    stage.errors.fill(0.)
    x, _, _ = stage.bank.rows(0)
    stage.errors[:, 0, :, 0, 0] = (role.apply(x).astype(float)-.5).reshape(1200, 24)
    enhanced = arms[1]
    existing = list(enhanced.optimizer.state)
    before = {p: enhanced.optimizer.state[p]['exp_avg'].clone() for p in existing}
    stats = enhanced.publish(stage.bank, stage.errors)
    key = growing.name(0, role, 0)
    assert key in enhanced.centers and stats['added_vectors'] > 0
    assert all(k.endswith('_0') for k in enhanced.centers)
    assert all(torch.equal(before[p], enhanced.optimizer.state[p]['exp_avg']) for p in existing)
    pred = torch.randn(24, 3, 128)
    past = (x[:24], x[:24, :64])
    assert torch.equal(pred, enhanced.correct(pred, past, 1, 'full'))
    assert torch.equal(pred, enhanced.correct(pred, past, 1, 'no_memory'))

    # Train the next group from the verified pass-boundary checkpoint.
    for arm in arms:
        arm.step = paired.steps(2, 0, 1200)
    obj, arms, stage = boundary(obj, arms, tape, exe, stats)
    enhanced = arms[1]
    stage.group(arms, tape, lambda: None)
    assert stage.bank.cursor == 8 and all(a.step == paired.steps(2, 1, 1200) for a in arms)
    param = enhanced.model.corrections[key]
    assert param.abs().max().item() > 0
    assert enhanced.optimizer.state[param]['step'].item() == 1
    assert enhanced.reads['correction_reads'] > 0 and 'correction_reads' not in parent['arms'][1]['stats']['reads']
    assert torch.equal(pred, enhanced.correct(pred, past, 1, 'no_memory'))
    assert torch.equal(pred[:, 2], enhanced.correct(pred, past, 1, 'full')[:, 2])
    assert not stage.errors[stage.order[:8]][stage.order[:8] % 8 == 0, :, :, 2].any()
    obj.update(epoch=2, group=1, stage=stage.state_dict(), arms=[a.state_dict() for a in arms])
    identity = DIGEST+':'+tape.digest+':'+guard._digest(Path(exe))
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as tmp, \
            patch.object(guard, '_verified', (PIN, guard.now(), guard.utc())):
        folder = Path(tmp)/'pair'
        with guard.Guard(folder, PIN, 1, identity) as g:
            g.save(lambda f: torch.save(obj, f),
                   lambda f: job.verify(f, exe, DIGEST, PIN, tape.digest, 2, 1),
                   dict(updates=[a.step for a in arms], passes=2, group=1), status='paused')
        with guard.Guard(folder, PIN, 1, identity, continuation=True) as g:
            saved = g.load(job.load)
            _, again = job.restore(saved, exe, 'cpu', DIGEST, PIN, tape.digest)
            assert again.bank.state_dict() == stage.bank.state_dict()
            np.testing.assert_array_equal(again.errors[again.order[:8]], stage.errors[stage.order[:8]])
            g.save(lambda f: torch.save(saved, f),
                   lambda f: job.verify(f, exe, DIGEST, PIN, tape.digest, 2, 1),
                   g.cursor, status='paused')
        recordings = [tape.read(i) for i in range(8)]
        batch = next(learner.scheduled(recordings, 0, 1))
        for i, name in enumerate(query.ARMS):
            args = SimpleNamespace(run=folder, noise=Path(exe), arm=name)
            other, count = query.restore(args, tape)
            assert count == 1200
            np.testing.assert_array_equal(arms[i].forecast(batch[:4])[0], other.forecast(batch[:4])[0])
        restored = other.model.corrections[key]
        assert torch.equal(other.optimizer.state[restored]['exp_avg'],
                           enhanced.optimizer.state[param]['exp_avg'])
        assert other._retire(set(other.centers)-{key}) == 1
        assert restored not in other.optimizer.state and key not in other.model.corrections
        assert all(p is not restored for p in other.optimizer.param_groups[0]['params'])


if __name__ == '__main__':
    test(sys.argv[1])
    print('174 pass-boundary reload, first gradient, pause, both forecasts and retirement passed')
