"""Small CPU widths, production sensory shapes and the exact 175 checkpoint path."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import budget175
import continue174
import data175
import growing
import guard
import query175
import roles
import schedule175 as plan
import test_refresh
import train175 as job

PIN = 'a'*40


class Tape:
    digest = 'b'*64
    train_count = 1200
    captions = [b'word'] * 1203

    def __len__(self):
        return len(self.captions)

    def read(self, i):
        rng = np.random.default_rng(int(i))
        text = np.zeros(256, np.int64)
        if i % 3:
            text[:4] = np.arange(1, 5)
        return (rng.integers(0, 256, (56, 96, 96, 3), np.uint8),
                rng.integers(-32000, 32000, (56, 2000), np.int16), text)


def test(exe):
    torch.set_num_threads(1)
    tape = Tape()
    arms = [job.arm(i, exe, 'cpu', tiny=True) for i in range(2)]
    for p, q in zip(arms[0].model.parameters(), arms[1].model.parameters()):
        assert torch.equal(p, q)
    assert budget175.preflight(arms, 1)['projected_snapshot_bytes'] <= budget175.SLOT
    obj = job.fresh(PIN, tape, 8, True)
    records = [tape.read(i) for i in range(8)]
    # Populate both real Adam states, then synthesize only the warm-up clock.
    h, _, batch = next(plan.batches(records, 0, 0, warm=True))
    for a in arms:
        a.update(batch, 0, h, collect=False)
        a.step = plan.CALIBRATION
    obj['captions_seen'] = 5
    x, s, t = batch[:3]
    job.calibrate(arms[1], [(x[:, -1], s[:, -1], t)])
    stage = continue174.Stage(0)
    # A full 1,200-record synthetic pass avoids 14,400 redundant CPU updates.
    test_refresh.finish(stage.bank, stage.order)
    stage.errors.fill(0.)
    role = roles.Role(73, [0, 11], 0, [[48, p, 4] for p in (48, 0, 0, 48)], 1, -1, 256)
    # Simulate an already published parent at the preceding boundary.
    arms[1].graph.end = plan.N
    arms[1].graph.scopes[0].graph.live.append(role)
    codes, _, _ = stage.bank.rows(0)
    stage.errors[:, 0, :, 0, 0] = (role.apply(codes).astype(float)-.5).reshape(1200, 24)
    for a in arms:
        a.step = plan.steps(1, 0)
    obj['group'] = plan.GROUPS
    obj['progress'].update(windows=115200, training_s=1., decode_s=1.)
    key = growing.name(0, role, 0)
    identity = tape.digest + ':' + guard._digest(exe)
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as tmp, \
            patch.object(guard, '_verified', (PIN, guard.now(), guard.utc())):
        folder = Path(tmp)/'pair'
        with guard.Guard(folder, PIN, 1, identity, slot=budget175.SLOT) as g:
            stage = job.finish(arms, obj, stage, tape, g, g.check)
            assert key in obj['new_keys'] and stage.bank.cursor == 0
            assert all(obj['curve'][0][name]['records'] == 3 for name in job.NAMES)
            path = job.checkpoint(g, obj, arms, stage, exe, 'running', 'round')
            assert 0 < path.stat().st_size < budget175.SLOT
            obj = g.load(job.load)
            arms, stage = job.restore(obj, exe, 'cpu')
            p = arms[1].model.corrections[key]
            assert not p.detach().any() and p not in arms[1].optimizer.state
            # The first subsequent gradient must train the new direction.
            first = int(stage.order[0])
            actual = plan.sources(1, tape.train_count)[first:first+8]
            records = [tape.read(i) for i in actual]
            obj['captions_seen'] += job.update_group(arms, stage, records, first, 1, 8, g.check)
            obj['group'] = 1
            assert p.detach().abs().max().item() > 0 and arms[1].reads['correction_reads'] > 0
            assert all(a.step == plan.steps(1, 1) for a in arms)
            job.checkpoint(g, obj, arms, stage, exe, 'paused', 'intentional')
        with guard.Guard(folder, PIN, 1, identity, slot=budget175.SLOT, continuation=True) as g:
            obj = g.load(job.load)
            restored, after = job.restore(obj, exe, 'cpu')
            assert after.bank.state_dict() == stage.bank.state_dict()
            np.testing.assert_array_equal(after.errors[after.order[:8]], stage.errors[stage.order[:8]])
            job.checkpoint(g, obj, restored, after, exe, 'paused', 'intentional')
        for i, name in enumerate(job.NAMES):
            args = SimpleNamespace(run=folder, noise=exe, arm=name, out=Path(tmp)/name,
                                   clip=Path(tmp), retrieve=False, horizon=1)
            loaded, meta = query175.restore(args, tape)
            with patch.object(data175, 'visible', return_value=tuple(v[:1] for v in batch[:4])):
                summary = query175.query(args, tape, loaded, meta)
            assert summary['caption_available'] and summary['completed_rounds'] == 1
            answer = np.load(args.out/'prediction.npy', allow_pickle=False)
            expected, _ = arms[i].forecast(tuple(v[:1] for v in batch[:4]))
            np.testing.assert_array_equal(answer, expected[0])


if __name__ == '__main__':
    test(Path(sys.argv[1]))
    print('175 paired training, publication, empty and partial saves, next gradients and queries passed')
