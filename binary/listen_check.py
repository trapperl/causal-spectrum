"""Score paired real, spatial decoy and bit-identical replay trials on CPU."""
import json
from math import comb
from pathlib import Path

import numpy as np

import av_camera
import av_check
import av_model as av
import av_train
import av_world
from bridge_sessions import SENSOR, tilt
from free_plan import T, error
from gravity_model import grid
import identify_check
from listen_model import Batch, Session
import listen_world as world
from pend_discover import step, LENGTHS
from trio_arm import NOMINAL

BASE = Path(__file__).resolve().parents[1]/'results/spectrum'
OUT = BASE/'listen'
PER, SETTINGS, PRACTICE = 8, 24, 96
SEED = 88629031
KINDS = ('real', 'decoy', 'copy')
MODES = ('adaptive', 'frozen', 'muted', 'direct')


def load():
    model, payload = [json.loads((BASE/name/'model.json').read_bytes())
                      for name in ('av', 'identify')]
    return model, payload['load']


def layouts(seed, count):
    return [world.layout(np.random.default_rng([seed, 0, i]), i) for i in range(count)]


def train(model, load_map, rigs, seed):
    memories = []
    for i, rig in enumerate(rigs):
        session = Session(model, load_map)
        rng = np.random.default_rng([seed, 1, i])
        session.practice(*world.practice(rng, rig, PRACTICE))
        memories.append(session.active)
    return memories


def recall(model, load_map, memories, seed):
    restored = []
    for i, mem in enumerate(memories):
        # Restore the same fitted local slot that drove the unfamiliar rig.
        session = Session(model, load_map, mem)
        rng = np.random.default_rng([seed, 2, i])
        session.practice(*world.practice(rng, None, 12))
        restored.append(session.active)
    return restored


def changed(seed, rigs):
    n = len(rigs)*PER
    z, site, side, strength, start, hit, ear, video, sensors = av_check.setup(n, seed)
    parts = []
    for i, rig in enumerate(rigs):
        ids = slice(i*PER, (i+1)*PER)
        parts.append(world.render(ear, rig, site[ids], side[ids], strength[ids]))
    real, fake = [np.concatenate(p) for p in zip(*parts, strict=True)]
    packets = np.concatenate([real, fake, real])
    return ((z, site, side, strength, start, hit, ear, video, sensors), packets)


def run(model, memories, mode, rigs=None, seed=SEED, record=False):
    """One independent policy state per row. Group by kind, then rig, then start."""
    original = rigs is None
    if original:
        n, copies = av_train.N, 1
        data = av_check.setup(n, av_train.SEED)
        packets = av_world.knock(data[6], *data[1:4])
        profiles = [memories[(i//4) % len(memories)] for i in range(n)]
        params = np.tile(NOMINAL, (n, 1))
    else:
        n, copies = len(rigs)*PER, 3
        data, packets = changed(seed, rigs)
        profiles = [item for item in memories for _ in range(PER)]*copies
        params = np.tile(np.repeat([r.body() for r in rigs], PER, axis=0), (copies, 1))
    z, site, sign, strength, start, hit, ear, video, sensors = data
    m = n*copies
    z, start, hit = np.tile(z, (copies, 1)), np.tile(start, copies), np.tile(hit, copies)
    push = av_world.impulse(site, sign, strength)
    direct = mode == 'direct'
    agent = Batch(model, profiles, 'muted' if direct else mode)
    last, reason = np.zeros(m, int), np.zeros(m, int)
    peak, heard, reactions = np.zeros(m), np.zeros(m, bool), np.zeros(m, int)
    dark_error = np.full(m, np.nan)
    traces = [[] for _ in range(copies)]
    for tick in range(av_check.END+1):
        live = reason == 0
        if not live.any():
            break
        event = hit == tick
        if tick:
            idx = np.flatnonzero(event[:n])
            if len(idx):
                if original:
                    z[idx] = av_world.strike(z[idx], site[idx], push[idx])
                else:
                    z[idx] = identify_check.strike(z[idx], site[idx], push[idx], params[idx, 0])
            body = params if tick > T else NOMINAL
            z = step(body, LENGTHS, z, u)
            z[~live] = 0.
            angle, fail = av_check.judge(z, tick)
            last[live], reason[live] = tick, fail[live]
            peak = np.maximum(peak, angle)
        if direct:
            estimated = z+np.tile(sensors.normal(size=(n, 4))*SENSOR, (copies, 1))
            u = av.command(model, estimated, tick)
            if tick >= T:
                use = ~agent.old
                u[use] = grid((agent.gain[use]*error(estimated[use])).sum(axis=1))
        else:
            dark = (start <= tick) & (tick < start+av_check.PRIMARY)
            see = live & ~dark
            jitter = np.tile(video.normal(size=(n, 2))*.0003, (copies, 1))
            frames = av_camera.frame(av.absolute(z[see])+jitter[see]) if see.any() else None
            pcm = np.tile(av_world.noise(ear, n), (copies, 1, 1))
            pcm[event] = packets[event]
            u = agent.act(frames, see, pcm)
            estimated = agent.estimate
            heard |= live & event & agent.react
            reactions += live & ~event & agent.react
            end = live & dark & (tick+1 == start+av_check.PRIMARY)
            dark_error[end] = tilt(z[end]-estimated[end])
            # The real shove and exact copy are indistinguishable until vision returns.
            if copies == 3:
                same = (tick < start[:n]+av_check.PRIMARY) & live[:n] & live[2*n:]
                if not (np.array_equal(u[:n][same], u[2*n:][same]) and
                        np.array_equal(estimated[:n][same], estimated[2*n:][same])):
                    raise AssertionError('Hidden intervention leaked into the decision')
        if record:
            for j in range(copies):
                i = j*n
                if live[i]:
                    traces[j].append([*z[i, :2], u[i], *estimated[i, :2]])
        if not np.isfinite(estimated).all() or not np.isfinite(z).all():
            raise ValueError('Nonfinite trajectory')
        estimated[reason != 0] = 0.
        u[reason != 0] = 0.
    if (last < hit).any():
        raise AssertionError('Unscored knock before termination')
    metrics = dict(reason=reason, last=last, peak=peak, error=dark_error, react=heard,
                   background=reactions)
    return metrics, [np.round(t, 7).tolist() for t in traces]


def paired(a, b):
    """Sign test on independent setups, with the two kinds equally weighted."""
    def total(row):
        ok = np.asarray(row['reason']).reshape(3, -1, PER)[:2] == 0
        return ok.sum(axis=(0, 2))
    delta = total(a)-total(b)
    wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
    n = wins+losses
    p = 2*sum(comb(n, j) for j in range(min(wins, losses)+1))/2**n
    return dict(wins=wins, losses=losses, ties=len(delta)-n, p=min(1., p))


def summary(metrics, mode):
    ok = metrics['reason'].reshape(3, -1) == 0
    real, fake, copy = metrics['react'].reshape(3, -1)
    counts = {name: int(row.sum()) for name, row in zip(KINDS, ok, strict=True)}
    if mode == 'direct':
        return dict(**counts, miss=None, false_alarm=None, copy_alarm=None,
                    both=int((ok[0] & ok[1]).sum()), background=None)
    return dict(**counts, miss=int((~real).sum()), false_alarm=int(fake.sum()),
                copy_alarm=int(copy.sum()), both=int((ok[0] & ok[1]).sum()),
                background=int(metrics['background'].sum()))


def pack(metrics):
    arrays = {}
    for key, arr in metrics.items():
        if key == 'error':
            arr = np.nan_to_num(arr, nan=-1.)
        arrays[key] = arr.round(8).tolist() if arr.dtype.kind == 'f' else arr.astype(int).tolist()
    return arrays


def replay(seed, rigs, scores, traces, retained):
    data, packets = changed(seed, rigs)
    n = PER*len(rigs)
    runs = []
    for j, label in enumerate(('Real shove', 'Fake knock', 'Exact copy')):
        i = j*n
        item = dict(label=label, kind=KINDS[j], mass=rigs[0].mass, mics=rigs[0].mics,
                    speaker=rigs[0].speaker, striker=float(.60*data[2][0]),
                    start=int(data[4][0]), hit=int(data[5][0]), pcm=packets[i].tolist())
        for mode in traces:
            result = scores[mode]
            reason = result['reason'][i]
            item[mode] = dict(trace=traces[mode][j], reason=reason, held=reason == 0,
                              react=bool(result['react'][i]))
        runs.append(item)
    return dict(practice=PRACTICE, n=n, scores={k: v['summary'] for k, v in scores.items()},
                retained=retained, runs=runs)
