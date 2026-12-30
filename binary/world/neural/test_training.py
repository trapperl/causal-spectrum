"""Synthetic CPU audit of learning signals, masks and the real 173 snapshot path."""
import io
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import data
import guard
import learner
import memory
import objective
import score
import train


class Tape:
    def read(self, j):
        rng = np.random.default_rng(17731 + j)
        words = np.zeros(256, np.int64)
        if j % 8:
            words[:48] = rng.integers(1, 257, 48)
        return (rng.integers(0, 256, (64, 32, 32, 3), np.uint8),
                rng.integers(-32768, 32768, (64, 1000), np.int16), words)


def check_gradients(exe, sample):
    ref = learner.Arm(False, exe, 'cpu')
    arm = learner.Arm(True, exe, 'cpu')
    model = arm.model
    for a, b in zip(model.parameters(), ref.model.parameters()):
        assert torch.equal(a, b)
    x, s, t, h, y, a = arm.tensors(sample)
    present = t.ne(0).any(1)
    # Deliberately populate every term, including one supported swap and a
    # distinct witness. The separate graph fixtures test how support is earned.
    ev = [memory.empty(len(x)) for _ in range(2)]
    for table in ev:
        table['law'][:, 0] = .875
        table['law'][:, 1] = .125
        table['priority'][0] = 1
        table['same'][4, 6, 0] = 1
        table['different'][3, 5, 1] = .875
        table['compose'][:, 2] = .875
        table['mask'][:, 2] = 1
    pred, aux = model(x, s, t, h, objective.memory_tensor(ev, x.device, len(x)), return_aux=True)
    target = model.target.packets(y, a, t)
    base = model.loss(pred, target, present, aux)
    signals = objective.losses(model, aux, target, present, ev)
    assert set(signals) == set(objective.NAMES)
    absent = objective.losses(model, aux, target, present, None)
    assert set(absent) == {'spectral'}
    params = tuple(model.online.parameters())
    initial = objective.vector(base, params)
    total = arm.balance.combine(model, base, signals, 1)
    diff = objective.vector(total, params)-initial
    assert diff.norm() > 0 and all(p.grad is None for p in params)
    expected = torch.zeros_like(initial)
    for name, term in signals.items():
        stats = arm.balance.terms[name]
        assert stats['step'] == 1 and stats['weight'] > 0
        contribution = stats['weight'] * objective.vector(term, params)
        expected += contribution
        torch.testing.assert_close(contribution.norm()/initial.norm(), torch.tensor(.25))
    torch.testing.assert_close(diff, expected, atol=1e-5, rtol=1e-3)
    frozen = [k['weight'] for k in arm.balance.terms.values()]
    arm.balance.combine(model, base, {k: 2*v for k, v in signals.items()}, 128)
    assert frozen == [k['weight'] for k in arm.balance.terms.values()]
    total.backward()
    assert all(p.grad is None for p in model.target.parameters())
    # The auxiliary training signals change an actual update.
    ref.update(sample, 0, 8)
    trained = learner.Arm(True, exe, 'cpu')
    trained.update(sample, 0, 8)
    assert any(not torch.equal(a, b) for a, b in zip(ref.model.online.parameters(),
                                                       trained.model.online.parameters()))


def spectral_math():
    m = torch.tensor([[1., 2., 0.], [0., 3., 1.], [3., 4., 0.]])
    r, c = m.sum(1), m.sum(0)
    w = torch.diag(1/r) @ m @ torch.diag(1/c) @ m.T
    expected = torch.diag(r.sqrt()) @ w @ torch.diag(r.rsqrt())
    expected -= r.sqrt()[:, None]*r.sqrt()/r.sum()
    torch.testing.assert_close(objective.kernel(m), expected)


def snapshot(exe, tape, records, batch):
    arm = learner.Arm(True, exe, 'cpu')
    # Exercise a post-calibration group without simulating hundreds of
    # warm-up updates. No results from this disposable state are compared.
    arm.step = 512
    arm.calibrate(tape)
    arm.group(records, 128, tape)
    assert arm.graph.end == 136 and arm.step == 544
    ref = learner.Arm(False, exe, 'cpu')
    ref.step = learner.STEPS
    obj = train.fresh('7'*40)
    obj.update(arms=[ref.state_dict(), arm.state_dict()], phase=1, first=136)
    with patch.object(guard, 'ROOT', Path.cwd()), \
         patch.object(guard.subprocess, 'check_output', return_value=obj['pin'] + '\n'):
        guard.preflight(obj['pin'])
    guard.RUNS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=guard.RUNS) as d:
        with guard.Guard(Path(d)/'check', obj['pin'], 1, 'test') as g:
            g.save(lambda f: torch.save(obj, f),
                   lambda f: train.verify(f, exe, 1, 136, obj['pin']),
                   train.progress(obj, g), status='complete')
            copy = g.load(train.load)
    other = learner.Arm(True, exe, 'cpu')
    other.load_state_dict(copy['arms'][1])
    assert arm.stats() == other.stats()
    p = arm.predict(batch, 'full')
    q = other.predict(batch, 'full')
    for key in p:
        np.testing.assert_array_equal(p[key], q[key])
    altered = [v.copy() for v in batch]
    altered[-1][:] = 0
    altered[-2][:] = 0
    altered[2][:] = 0
    no_text = other.predict(altered, 'full')
    np.testing.assert_array_equal(p['pred'][:, 2], no_text['pred'][:, 2])
    altered[2][:] = batch[2]
    np.testing.assert_array_equal(p['pred'], other.predict(altered, 'full')['pred'])
    # Confirm uninterrupted and reloaded optimizers give the same next step.
    arm.update(batch, 136, 8)
    other.update(batch, 136, 8)
    for a, b in zip(arm.model.parameters(), other.model.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    tally = {}
    score.score_group(records, other.predict, tally)
    assert score.summary(tally, tally)['pairs'] == 4


if __name__ == '__main__':
    torch.set_num_threads(1)
    tape = Tape()
    records = [tape.read(j) for j in range(128, 136)]
    samples = list(learner.scheduled(records, 128, 8))
    assert len(samples) == 8 and samples[0][0].shape == (24, 16, 3, 32, 32)
    for a, b in zip(samples[0], next(learner.scheduled(records, 128, 8))):
        np.testing.assert_array_equal(a, b)
    spectral_math()
    check_gradients(sys.argv[1], samples[0])
    snapshot(sys.argv[1], tape, records, samples[0])
    print('five gradient contributions, actual optimizer update, isolation, reload and scoring passed')
