"""Torch-free checks for one-way evidence flow in the learned memory."""
import sys

import numpy as np

from memory import DELAYS, Memory, Probes, Scope, normalized, walk
from noise import Noise
from roles import Role


def plain(x):
    """The snapshot must contain no ndarray, NumPy scalar or live object."""
    if type(x) is dict:
        for key, value in x.items():
            assert type(key) in (int, str)
            plain(value)
    elif type(x) in (tuple, list):
        for item in x:
            plain(item)
    else:
        assert type(x) in (bytes, float, int, str, bool, type(None)), type(x)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid graph input accepted")


def probabilities(exe):
    # Rectangular M with a missing row and column. Compute W independently.
    m = np.array([[3, 1, 0, 2], [0, 2, 0, 1], [0, 0, 0, 0]], np.int64)
    f = np.array([[.8, .2], [.25, .75], [0., 1.]])
    dr = np.diag([1/6, 1/3, 0])
    dc = np.diag([1/3, 1/3, 0, 1/3])
    w = dr @ m @ dc @ m.T
    np.testing.assert_allclose(normalized(m), dr @ m)
    np.testing.assert_allclose(normalized(np.array([[.1, .3], [0., 0.]])),
                               [[.25, .75], [0., 0.]])
    np.testing.assert_allclose(walk(m[None], f[None])[0], w @ f)
    np.testing.assert_allclose(w.sum(1), [1, 1, 0])

    # Check the actual incidence cells as well as the matrix operation.
    s = Scope(0)
    s.lanes = [list(range(8)) for _ in range(6)]
    x = np.zeros((4, s.width), np.uint8)
    x[:, 0] = [0, 0, 1, 1]
    x[:, 4] = [0, 0, 0, 1]
    hist = s.hist(x, np.array([10, 10, 40, 40], np.uint8))
    assert np.all(hist[:, 0, 10] == 2) and np.all(hist[:, 1, 40] == 2)
    np.testing.assert_array_equal(s.context[0, :2, :2], [[2, 0], [1, 1]])
    assert (s.support[:, :2] == 1).all()  # two sites, one source
    noise = Noise(exe)
    q, aliases = s.laws(noise)
    assert aliases == [None]*6
    # W(0,1) = 1/3. The live law mixes the walk equally with direct.
    np.testing.assert_allclose(q[0, 0, [10, 40]], [5/6, 1/6])
    assert not q[:, 2:].any()
    novel_key = np.zeros((1, s.width), np.uint8)
    novel_key[0, 1] = 1
    assert not s.read(novel_key, noise)['law'].any()


def quotient():
    # Unequal class sizes and different contexts even inside a class.
    # Pooling only Y or duplicating the quotient rows inside W both fail.
    s = Scope(0)
    s.lanes = [list(range(8)) for _ in range(6)]
    x = np.zeros((16, s.width), np.uint8)
    keys = np.arange(16)
    x[:, :4] = (keys[:, None] >> np.arange(4)) & 1
    x[:, 4] = (keys == 1) | (keys >= 6)
    s.hist(x, (keys >= 6).astype(np.uint8))

    class Frozen:
        def groups(self, table):
            return (0,)*6 + (1,)*10

    m = np.array([[5, 1], [0, 10]])
    w = np.diag([1/6, 1/10]) @ m @ np.diag([1/5, 1/11]) @ m.T
    expected = (.5*(np.eye(2)+w))[(keys >= 6).astype(int)]
    noise = Frozen()
    q, _ = s.laws(noise)
    for lane in q:
        np.testing.assert_allclose(lane[:, :2], expected)
    out = s.read(x, noise)
    np.testing.assert_allclose(out['law'][:, :2], expected)
    assert out['same'][0, 1].all() and not out['same'][0, 6].any()


def abstention(exe):
    s = Scope(0)
    s.lanes = [list(range(8))] + [list(range(8, 16)) for _ in range(5)]
    x = np.zeros((2, s.width), np.uint8)
    s.hist(x, np.array([0, 1], np.uint8))
    x[:, 8] = 1  # five lanes abstain
    x[1, 0] = 1  # sixth lane also abstains on the second query
    noise = Noise(exe)
    out = s.read(x, noise)
    np.testing.assert_allclose(out['law'][0, :2], [.5, .5])
    assert not out['law'][1].any() and not out['priority'].any()
    s.graph.live = [Role(s.width, [1], 0, [[4, 4, 4], [4, 0, 4]], 1, -1, 32)]
    out = s.read(x, noise)
    # The bit-0 offset is 1 - .5. It must use the supported committee law.
    np.testing.assert_allclose(out['law'][0, :2], np.array([1, np.e])/(1+np.e))
    assert not out['law'][1].any()

    # Two supported lanes disagree completely, four have never seen key 0.
    s = Scope(0)
    s.lanes = [list(range(8)), list(range(8, 16))] + [list(range(16, 24))]*4
    x = np.zeros((2, s.width), np.uint8)
    x[0, [8, 12]] = 1
    x[1, [0, 4]] = 1
    x[:, 16] = 1
    s.hist(x, np.array([0, 1], np.uint8))
    out = s.read(np.zeros_like(x[:1]), noise)
    np.testing.assert_allclose(out['priority'], [.5])


def probes():
    rng = np.random.default_rng(173)
    points = rng.normal(size=(32, 3, 128)).astype(np.float32)
    points[0, 2] = 0
    p = Probes(points)
    state = p.state_dict()
    plain(state)
    p2 = Probes.restore(state)
    n = 4
    image, sound = (rng.normal(size=(n, 4, 128)) for _ in range(2))
    words = np.full((n, 128), -100.)
    present = np.array([False, True, True, False])
    full, av = p.history(image, sound, words, present)
    changed, av2 = p2.history(image, sound, -words, present)
    assert full.shape == (n, 73) and av.shape == (n, 64)
    np.testing.assert_array_equal(full[:, :64], av)
    np.testing.assert_array_equal(av, av2)  # caption target has no caption operand
    np.testing.assert_array_equal(full[~present], changed[~present])
    np.testing.assert_array_equal(full[:, -1], present)
    assert (full[present, 64:72] != changed[present, 64:72]).all()
    future = np.full((n, 3, 128), -100.)
    future[1, 0] *= -1
    future[2, 1] *= -1
    future[3, 2] *= -1
    joint, captions = p.outcomes(future)
    np.testing.assert_array_equal(joint, [0, 15, 240, 0])
    np.testing.assert_array_equal(captions, [0, 0, 0, 255])
    again = p.history(image, sound, words, present)
    for x, y in zip(again, (full, av)):
        np.testing.assert_array_equal(x, y)
    reject(lambda: Probes.restore(dict(indices=state['indices'], cuts=[[float('nan')]*8]*3)))


def roles(exe):
    # Directly wire two validated quotient definitions to isolate the cut.
    m = Memory(exe)
    s = m.pair(8)[0]
    v = s.width
    xor = [[4, y, 4] for y in (0, 4, 4, 0)]
    s.graph.live = [Role(v, [0, 1], 0, xor, 1, -1, 32),
                    Role(v+1, [2, v], 1, xor, 2, -1, 64)]
    x = np.zeros((8, v), np.uint8)
    x[:, :3] = ((np.arange(8)[:, None] >> np.arange(3)) & 1)
    # All four joint values occur equally for every visible spelling.
    s.hist(np.repeat(x, 4, 0), np.tile(np.arange(4, dtype=np.uint8), 8))
    inputs = (x, x[:, :64])
    intact = m.read(8, inputs)[0]
    first = m.read(8, inputs, 'no_children')[0]
    frozen = m.read(8, inputs, training=False)[0]
    assert (intact['depth'] == 2).all() and (first['depth'] == 1).all()
    assert (intact['mask'][:, :2] == 1).all() and not intact['mask'][:, 2:].any()
    assert not first['mask'][:, 1:].any()
    assert intact['same'][0, 3, 0] == 1
    assert intact['different'][0, 1, 0] == -1
    assert not (intact['same'] * intact['different']).any()
    assert not frozen['different'].any() and not frozen['same'].any()
    np.testing.assert_allclose(intact['law'].sum(1), 1)
    assert not intact['law'][:, 4:].any()  # no fabricated joint events
    assert not np.array_equal(first['law'], intact['law'])
    np.testing.assert_array_equal(intact['law'], frozen['law'])
    for out in m.read(8, inputs, 'no_memory'):
        assert all(not v.any() for v in out.values())
    snapshot = m.state_dict()
    plain(snapshot)
    clone = Memory(exe)
    clone.load_state_dict(snapshot)
    assert snapshot == clone.state_dict()
    for key, val in clone.read(8, inputs)[0].items():
        np.testing.assert_array_equal(val, intact[key])
    # An unverified parent must not be read as a verified zero by its child.
    s.graph.live[0] = Role(v, [0, 1], 0, [[0, 0, 0]]+xor[1:], 1, -1, 32)
    partial = m.read(8, inputs)[0]
    assert not partial['depth'][[0, 4]].any() and partial['depth'][1] == 2
    assert not partial['mask'][[0, 4]].any()


def group(start, captions=True, hurt=False):
    # All 16 spellings occur once per source. AV future profiles have two
    # reproducible groups. Caption outcomes have only one, hence no merge.
    src = np.repeat(np.arange(start, start+8, dtype=np.int64), 16)
    z = np.tile(np.arange(16), 8)
    x = np.zeros((len(z), 73), np.uint8)
    x[:, :4] = (z[:, None] >> np.arange(4)) & 1
    x[:, 8:64] = (z >= 8)[:, None]  # informative regardless of probe rotation
    x[:, 72] = captions
    y = np.where(z < 8, 0x11, 0x22).astype(np.uint8)
    if hurt:
        y[0] = 0xfe
    payload = ((x, x[:, :64]), (y, np.zeros_like(y)), src, np.full(len(z), captions))
    return {h: payload for h in DELAYS}


def coupled(exe):
    # Repeat a known lane design across all scopes to exercise the actual
    # noise bridge and frozen/forward boundaries in very few synthetic steps.
    m = Memory(exe)
    for s in m.scopes:
        s.lanes = [list(range(8)) for _ in range(6)]
    return m


def boundaries(exe):
    m = Memory(exe)
    before = m.state_dict()
    batch = group(128)
    xx, yy, src, present = batch[16]
    for bad in ((xx, yy, src+1, present),
                (xx, yy, src, present.astype(np.uint8)),
                (xx, (yy[0], yy[1][:, None]), src, present),
                ((xx[0], np.full_like(xx[1], 2)), yy, src, present)):
        batch[16] = bad
        reject(lambda: m.observe(batch, 136))
        assert before == m.state_dict()  # no earlier horizon mutated
    # The learner stacks eight mixed batches. Each has three windows for
    # each of the eight training sources, so source IDs are interleaved.
    idx = np.tile((16*np.arange(8)[:, None]+np.arange(3)).ravel(), 8)
    full = (tuple(x[idx] for x in xx), tuple(y[idx] for y in yy), src[idx], present[idx])
    m.observe({h: full for h in DELAYS}, 136)
    assert m.stats()['noise']['updates'] == 48*8
    for s in m.scopes:
        assert s.counts.sum() == 24*8*6 and s.support.max() == 8


def learning(exe):
    m = coupled(exe)
    inputs = group(128)[1][0]
    before = m.state_dict()
    assert not m.read(1, inputs)[0]['law'].any()
    assert m.state_dict() == before
    for start in range(128, 192, 8):
        sample = group(start)
        m.observe(sample, start+8)
        if start == 144:
            assert m.stats()['noise']['pending_panels'] == 48
            assert not m.stats()['noise']['cutoff_x131072']
        if start == 152:
            # Roster and calibration evidence are insufficient to publish.
            assert m.stats()['noise']['cutoff_x131072']
            assert not m.stats()['noise']['active_tables']
            assert not m.stats()['live']
            partial = m.state_dict()
            plain(partial)
            twin = coupled(exe)
            twin.load_state_dict(partial)
        if start >= 160:
            twin.observe(sample, start+8)
    assert m.state_dict() == twin.state_dict()
    assert m.stats()['noise']['active_tables'] == 24
    assert m.stats()['live'] > 0
    plain(m.state_dict())
    for h in DELAYS:
        s, c = m.pair(h)
        assert (s.support == 64).all() and (c.support == 64).all()
        assert s.counts.sum() == 64*16*6 and c.counts.sum() == 64*16*6
        np.testing.assert_array_equal(s.novel(np.array([0x11, 0x21, 0x12, 0x31], np.uint8)),
                                      [False, True, True, False])
    out, cap = m.read(1, inputs)
    assert out['same'][0, 1].all() and not out['same'][0, 8].any()
    assert not cap['same'].any()
    # Future contradictions only affect subsequent predictions.
    base = m.state_dict()
    future = group(192, hurt=True)
    assert base == m.state_dict()
    m.observe(future, 200)
    assert m.stats()['noise']['revoked'] == 24
    assert not m.stats()['noise']['active_tables']
    assert out['same'][0, 1].all()  # earlier read is unchanged
    reject(lambda: m.observe(future, 200))


def missing(exe):
    # Default probe order is reconstructed from the seed at load time.
    m = Memory(exe)
    x = group(128, captions=False)
    m.observe(x, 136)
    assert m.stats()['noise']['updates'] == 48*8
    state = m.state_dict()
    plain(state)
    other = Memory(exe)
    other.load_state_dict(state)
    for h in DELAYS:
        assert not other.pair(h)[1].counts.any()
        for one, two in zip(m.read(h, x[h][0]), other.read(h, x[h][0])):
            for key in one:
                np.testing.assert_array_equal(one[key], two[key])
    bad = m.state_dict()
    bad['tables'][0]['context'] = bytes(len(bad['tables'][0]['context']))
    reject(lambda: Memory(exe).load_state_dict(bad))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_memory.py PATH_TO_NOISE_SO")
    probabilities(sys.argv[1])
    quotient()
    abstention(sys.argv[1])
    probes()
    roles(sys.argv[1])
    boundaries(sys.argv[1])
    missing(sys.argv[1])
    learning(sys.argv[1])
    print("shared memory fixtures passed")
