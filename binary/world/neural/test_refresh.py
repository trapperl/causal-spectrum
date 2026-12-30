"""Synthetic 174 pass snapshots, replay isolation and source-level counts."""
from hashlib import sha256
import sys

import numpy as np

if __package__:
    from . import refresh, regrow
    from .memory import DELAYS, Memory
    from .roles import Role
else:
    import refresh, regrow
    from memory import DELAYS, Memory
    from roles import Role


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('invalid pass evidence accepted')


def schedule(seed):
    groups = np.random.default_rng(seed).permutation(150)
    return (groups[:, None]*8+np.arange(8)).ravel()


def evidence(first, mixed=False):
    # Preserve source/window labels only in these synthetic fixtures.
    ids = np.arange(192).reshape(8, 24)
    idx = ids.reshape(8, 8, 3).transpose(1, 0, 2).ravel() if mixed else ids.ravel()
    src = first+idx//24
    w = idx % 24
    have = src % 3 != 0
    x = np.zeros((192, 73), np.uint8)
    x[:, :11] = (src[:, None] >> np.arange(11)) & 1
    x[:, 11:16] = (w[:, None] >> np.arange(5)) & 1
    x[:, 64:72] = have[:, None]*x[:, :8]
    x[:, 72] = have
    pending = {}
    for h in DELAYS:
        av = (src+w+h).astype(np.uint8)
        text = np.where(have, src, 255).astype(np.uint8)
        pending[h] = ((x, x[:, :64]), (av, text), src, have)
    return pending


def finish(bank, order, mixed=False):
    for first in order[bank.cursor::8]:
        bank.observe(evidence(first, mixed), first)


def validation():
    order = schedule(7)
    first = int(order[0])
    reject(lambda: refresh.PassBank(1, order[:-1]))
    reject(lambda: refresh.PassBank(1, order[::-1]))
    reject(lambda: refresh.PassBank(1, order % 1199))
    bank = refresh.PassBank(1, order)
    bank.load_state_dict(bank.state_dict(), 0)
    empty = bank.state_dict()
    assert empty['data'] is None and empty['sha256'] == sha256(b'').digest()
    bank.load_state_dict(dict(empty, data=b''), 0)  # Earlier in-memory format.
    reject(lambda: bank.load_state_dict({k: v for k, v in empty.items() if k != 'data'}, 0))
    reject(lambda: bank.load_state_dict(dict(empty, sha256=sha256(b'x').digest()), 0))
    reject(lambda: bank.load_state_dict(dict(empty, data=b'x', sha256=sha256(b'x').digest()), 0))
    reject(lambda: bank.rows(0))
    reject(lambda: bank.observe(evidence(order[8]), order[8]))
    pending = evidence(first)
    (x, av), y, src, have = pending[16]
    bad_src = src.copy()
    bad_src[0] = src[-1]
    for bad in (((x, av), y, bad_src, have), ((x, av ^ 1), y, src, have),
                ((x, av), y, src, ~have), ((x, av), y, src, have.astype(np.uint8))):
        pending[16] = bad
        reject(lambda: bank.observe(pending, first))
        assert bank.state_dict() == empty
    bank.observe(evidence(first), first)
    state = bank.state_dict()
    reject(lambda: bank.observe(evidence(first), first))
    assert state['cursor'] == bank.cursor == 8
    reject(lambda: bank.load_state_dict(dict(state, data=None, sha256=empty['sha256']), 8))
    assert len(state['data']) == 8*24*4*12
    for field, value in (('epoch', 3), ('cursor', 16), ('data', state['data'][:-1])):
        reject(lambda: bank.load_state_dict({**state, field: value}, 8))
    reject(lambda: bank.load_state_dict(state, 16))
    reject(lambda: refresh.PassBank(1, schedule(8)).load_state_dict(state, 8))
    corrupt = bytearray(state['data'])
    corrupt[9] = 2
    bad = dict(state, data=bytes(corrupt), sha256=sha256(corrupt).digest())
    reject(lambda: bank.load_state_dict(bad, 8))
    assert bank.state_dict() == state


def snapshots():
    order = schedule(123)
    a = refresh.PassBank(1, order)
    for first in order[:400:8]:
        a.observe(evidence(first), first)
    b = refresh.PassBank(1, order)
    b.load_state_dict(a.state_dict(), 400)
    finish(a, order)
    finish(b, order, mixed=True)
    assert a.state_dict() == b.state_dict()
    assert len(b.state_dict()['data']) == 1200*4*24*12
    reject(lambda: b.observe(evidence(0), 0))
    reject(lambda: b.rows(8))
    for j in range(8):
        x, y, src = b.rows(j)
        ids = np.arange(1200)
        if j % 2:
            ids = ids[ids % 3 != 0]
        np.testing.assert_array_equal(src, np.repeat(ids, 24))
        w = np.tile(np.arange(24), len(ids))
        assert x.shape == (len(src), 64 if j % 2 else 73)
        np.testing.assert_array_equal(x[:, :11] @ (1 << np.arange(11)), src)
        np.testing.assert_array_equal(x[:, 11:16] @ (1 << np.arange(5)), w)
        truth = src if j % 2 else src+w+DELAYS[j//2]
        np.testing.assert_array_equal(y, truth.astype(np.uint8))
        x.fill(0)
        y.fill(0)
    assert a.state_dict() == b.state_dict()
    return b


def publication(exe, bank):
    old = Memory(exe)
    old.end = 1200
    # A previously admitted 173 role predicts the parity of src+w+1 exactly.
    old_role = Role(73, [0, 11], 0, [[48, p, 4] for p in (48, 0, 0, 48)], 1, -1, 256)
    old.scopes[0].graph.live.append(old_role)
    old.scopes[0].hist(np.zeros((1, 73), np.uint8), np.array([0], np.uint8))
    old.noise.observe(0, 1199, old.scopes[0].counts[0])
    original = old.state_dict()
    incomplete = refresh.PassBank(1, schedule(9))
    reject(lambda: incomplete.publish(old, exe, 4 << 20))
    order = schedule(456)
    replay = refresh.PassBank(2, order)
    finish(replay, order, mixed=True)

    one, stats = bank.publish(old, exe, 4 << 20)
    assert old.state_dict() == original
    first = one.state_dict()
    two, again = replay.publish(one, exe, 4 << 20)
    assert first == one.state_dict()
    assert first['noise'] == two.noise.state_dict()
    survivor = two.scopes[0].graph.live[0]
    assert survivor == old_role and survivor is not old_role
    info = two.noise.stats()
    assert (info['sources'], info['updates'], info['last_source']) == (1200, 48*1200, 1199)
    for j, scope in enumerate(two.scopes):
        n = 800 if j % 2 else 1200
        assert stats[j]['support'] == again[j]['support'] == n
        assert stats[j]['sites'] == again[j]['sites'] == n*24
        assert one.scopes[j].graph.epoch == 1 and scope.graph.epoch == 2
        for field in ('support', 'counts', 'context'):
            np.testing.assert_array_equal(getattr(scope, field), getattr(one.scopes[j], field))
        assert (scope.counts.sum((1, 2)) == n*24).all()
        assert (scope.context.sum((1, 2)) == n*24).all()
        assert scope.support.max() <= n
        x, y, src = bank.rows(j)
        lane = scope.lanes[0]
        key = x[:, lane[:4]] @ (1 << np.arange(4))
        context = x[:, lane[4:]] @ (1 << np.arange(4))
        expected = np.zeros((16, 16), np.int64)
        np.add.at(expected, (key, context), 1)
        np.testing.assert_array_equal(scope.context[0], expected)
        support = np.bincount(np.unique(src*16+key) % 16, minlength=16)
        np.testing.assert_array_equal(scope.support[0], support)
    clone = Memory(exe)
    regrow.install(clone, 4 << 20)
    clone.load_state_dict(two.state_dict())
    assert clone.state_dict() == two.state_dict()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: test_refresh.py PATH_TO_NOISE_SO')
    validation()
    publication(sys.argv[1], snapshots())
    print('unique-source pass fixtures passed')
