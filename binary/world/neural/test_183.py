"""Small-width CPU integration for 183. No project media or trained weights."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import budget175
import data175
import growing
import guard
import protocol183 as plan
import query175
import regrow
import roles
import schedule175
from test_175 import PIN, Tape
from test_protocol183 import pending
import train175 as paired
import train183 as job


def expanded(arm, exe):
    """Above the old ceiling, test parameter registration and strict reload."""
    graph = arm.graph
    regrow.install(graph, growing.SCOPE_BYTES)
    graph.end = 1200
    for scope in graph.scopes:
        scope.graph.epoch = 0
        if scope.index % 2:
            continue
        for j in range(260):
            r = roles.Role(scope.width+j, [j % 64], j//64,
                           [[12, 1, 4], [12, 11, 4]], 1, -1, regrow.GEN)
            scope.graph.live.append(r)
            for k in (0, 1):
                arm._add(growing.name(scope.index, r, k), .5)
    assert len(arm.centers) == 2080
    # A nonzero value must not silently disappear on reload.
    last = arm.model.corrections[next(reversed(arm.centers))]
    with torch.no_grad():
        last[0] = .125
    other = job.arm(1, exe, 'cpu', tiny=True)
    other.load_state_dict(arm.state_dict())
    assert arm.centers == other.centers
    assert other.model.corrections[next(reversed(arm.centers))][0].item() == .125
    try:
        paired.arm(1, exe, 'cpu', tiny=True).load_state_dict(arm.state_dict())
    except RuntimeError:
        pass
    else:
        raise AssertionError('old arm accepted oversized state')


def test(exe):
    torch.set_num_threads(1)
    tape = Tape()
    arms = [job.arm(i, exe, 'cpu', tiny=True) for i in range(2)]
    assert all(torch.equal(p, q) for p, q in zip(arms[0].model.parameters(),
                                                arms[1].model.parameters(), strict=True))
    assert growing.GrowingArm.readout_bytes == 32*guard.MIB
    assert arms[1].readout_bytes == 144*guard.MIB
    obj = paired.fresh(PIN, tape, plan.BATCH, True)
    obj.update(format=plan.FORMAT, captions_seen=5)
    records = [tape.read(j) for j in range(8)]
    h, _, batch = next(schedule175.batches(records, 0, 0, warm=True))
    x, s, t, delay = batch[:4]
    for a in arms:
        a.update(batch, 0, h, collect=False)
        for head in a.model.signal_heads:
            assert head.weight.detach().count_nonzero().item() > 0
        a.step = schedule175.CALIBRATION
    paired.calibrate(arms[1], [(x[:, -1], s[:, -1], t)])
    job.begin_round(arms, 0)
    assert arms[0].optimizer.param_groups[0]['lr'] == arms[1].optimizer.param_groups[0]['lr']
    # Changing only the complete caption cannot change any prediction.
    for a in arms:
        ref, _ = a.forecast(batch[:4])
        other, _ = a.forecast((x, s, np.zeros_like(t), delay))
        np.testing.assert_array_equal(ref, other)
    result = arms[1].update(batch, 0, h)
    arms[0].update(batch, 0, h, collect=False)
    assert not result[0][0][:, 64:].any()
    np.testing.assert_array_equal(result[3], t.any(1))

    # Synthesize the remaining pass slots and clocks, using the real census,
    # publication, assessment, checkpoint verification and query paths.
    stage = job.Stage(0)
    for first in stage.order[::8]:
        stage.bank.observe(pending(first), first)
    stage.errors.fill(0)
    role = roles.Role(73, [0, 11], 0, [[48, p, 4] for p in (48, 0, 0, 48)], 1, -1, 256)
    arms[1].graph.end = schedule175.N
    arms[1].graph.scopes[0].graph.live.append(role)
    codes, _, _ = stage.bank.rows(0)
    stage.errors[:, 0, :, 0, 0] = (role.apply(codes).astype(float)-.5).reshape(1200, 24)
    for a in arms:
        a.step = schedule175.steps(1, 0, plan.BATCH)
    obj['group'] = schedule175.GROUPS
    obj['progress'].update(windows=115200, training_s=1., decode_s=1.)
    identity = tape.digest + ':' + guard._digest(exe)
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as tmp, \
            patch.object(guard, 'RUNS', Path(tmp)), \
            patch.object(guard, '_verified', (PIN, guard.now(), guard.utc())):
        folder = Path(tmp)/'183-paired'
        with guard.Guard(folder, PIN, 1, identity, slot=budget175.SLOT,
                         disk=guard.DISK183) as g:
            stage = paired.finish(arms, obj, stage, tape, g, g.check, recipe=job.RECIPE)
            row = obj['curve'][0]
            assert row['observable']['records'] == 3
            assert row['observable']['decision'] is None
            assert row['growth']['unfunded_vectors'] == 0
            assert growing.name(0, role, 0) in obj['new_keys']
            path = paired.checkpoint(g, obj, arms, stage, exe, 'complete', 'round',
                                     recipe=job.RECIPE)
            with path.open('rb') as f:
                try:
                    paired.load(f)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('183 accepted as an old checkpoint')
            restored, stage = paired.restore(g.load(job.load), exe, 'cpu', recipe=job.RECIPE)
            assert isinstance(stage.bank, plan.Bank)
            assert restored[1].centers == arms[1].centers
        for i, name in enumerate(paired.NAMES):
            args = SimpleNamespace(run=folder, noise=exe, arm=name, out=Path(tmp)/name,
                                   clip=Path(tmp), retrieve=False, horizon=h)
            loaded, meta = query175.restore(args, tape, trainer=job)
            visible = (x[:1], s[:1], np.zeros_like(t[:1]), delay[:1])
            with patch.object(data175, 'visible', return_value=visible), torch.no_grad():
                query175.query(args, tape, loaded, meta)
            expected, _ = arms[i].forecast(visible)
            np.testing.assert_array_equal(np.load(args.out/'prediction.npy'), expected[0])
            assert (args.out/'forecast.ppm').read_bytes().startswith(b'P6\n8 8\n255\n')
            db = np.load(args.out/'forecast_db.npy', allow_pickle=False)
            assert db.shape == (32,) and np.all((-90 <= db) & (db <= 0))
    # Separate disposable ledger. It must contain no roles before installation.
    big = job.arm(1, exe, 'cpu', tiny=True)
    big.step = schedule175.CALIBRATION
    paired.calibrate(big, [(x[:, -1], s[:, -1], t)])
    expanded(big, exe)


if __name__ == '__main__':
    test(Path(sys.argv[1]))
    print('183 paired steps, growth, checkpoint isolation, reload and queries passed')
