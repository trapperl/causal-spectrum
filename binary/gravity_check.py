"""Paired hidden interventions for the two-link controller. Only the judge knows when."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import av_camera
import av_model
import av_world
from bridge_sessions import tilt
import gravity_model
import pend_discover
from trio_arm import NOMINAL

BASE = Path(__file__).resolve().parents[1]/'results/spectrum'
MODEL = BASE/'av/model.json'
END = 700
SEED = 85393041
N = 128
ARMS = {
    'reverse': ('adaptive', 'reverse'),
    'frozen': ('frozen', 'reverse'),
    'passive': ('passive', 'reverse'),
    'original': ('original', 'reverse'),
    'informed': ('informed', 'reverse'),
    'normal': ('adaptive', 'normal'),
    'normal_frozen': ('frozen', 'normal'),
    'partial': ('adaptive', 'partial'),
    'partial_frozen': ('frozen', 'partial'),
    'weaker': ('adaptive', 'weaker'),
    'shove': ('adaptive', 'shove'),
    'motor': ('adaptive', 'motor'),
    'drag': ('adaptive', 'drag'),
}


@dataclass
class Schedule:
    initial: np.ndarray
    change: np.ndarray
    back: np.ndarray
    hit: np.ndarray
    site: np.ndarray
    force: np.ndarray
    sound: np.ndarray
    reverse: np.ndarray
    weaker: np.ndarray


def setup(n, seed):
    rng, ear = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    initial = np.zeros((n, 4))
    initial[:, :2] = [np.pi, 0.] + rng.uniform(-.003, .003, (n, 2))
    change = rng.integers(220, 280, n)
    back = rng.integers(430, 490, n)
    hit = rng.integers(548, 571, n)
    site = np.arange(n) % 2
    side = np.where(np.arange(n) % 4 < 2, -1, 1)
    strength = rng.random(n)
    force = av_world.impulse(site, side, strength)
    sound = av_world.knock(ear, site, side, strength)
    return Schedule(initial, change, back, hit, site, force, sound,
                    rng.uniform(-.84, -.45, n), rng.uniform(.43, .63, n))


def field(s, case):
    return {'reverse': -np.ones(len(s.hit)), 'partial': s.reverse,
            'weaker': s.weaker}.get(case, np.ones(len(s.hit)))


def judge(z, t):
    v, w = z[:, 2:].T
    speed = np.maximum.reduce([abs(v), abs(w), abs(v+w)])
    angle = tilt(z) if t >= 160 else np.zeros(len(z))
    return angle, np.select([speed > 25, angle > .35, (t > END-50) & (angle > .08)], [1, 2, 3])


def run(model, arm, n=N, seed=SEED, trace=None):
    mode, case = ARMS[arm]
    s = setup(n, seed)
    video = np.random.default_rng([seed, 421])
    agent = gravity_model.Batch(model, n, probe=0. if mode in ('passive', 'original') else 1.5,
                                adaptive=mode in ('adaptive', 'passive'))
    z = s.initial.copy()
    target = field(s, case)
    params = np.tile(NOMINAL, (n, 1))
    log = np.zeros((END+1, n, 9))
    causes = np.zeros((END+1, n), int)
    last = np.zeros(n, int)
    reason = np.zeros(n, int)
    u = np.zeros(n)
    for t in range(END+1):
        live = reason == 0
        if not live.any():
            break
        middle = (s.change <= t) & (t < s.back)
        gravity = np.where(middle, target, 1.)
        hit = t == s.hit
        if t:
            if case == 'drag':
                params[:, 1:] = NOMINAL[1:]*np.where(middle, 2.1, 1.)[:, None]
            torque = u*np.where(middle & (case == 'motor'), .68, 1.)
            if hit.any():
                z[hit] = av_world.strike(z[hit], s.site[hit], s.force[hit])
            if case == 'shove':
                z = av_world.strike(z, 1, .08*(s.change == t))
            z = pend_discover.step(params, pend_discover.LENGTHS, z, torque, 9.81*gravity)
            z[~live] = 0.
            _, fail = judge(z, t)
            reason[live] = fail[live]
            last[live] = t
        # The motor has already acted. No transition label or event flag
        # enters the agent. Background packets are digital silence.
        images = av_camera.frame(av_model.absolute(z)+video.normal(size=(n, 2))*.0003)
        audio = np.zeros_like(s.sound)
        audio[hit] = s.sound[hit]
        if mode == 'informed':
            agent.scale = gravity.copy()
        previous = u
        u = agent.act(images, audio)
        if not np.isfinite(z).all() or not np.isfinite(agent.estimate).all():
            raise ValueError('Nonfinite state')
        log[t] = np.column_stack([z, agent.estimate[:, :2], agent.scale, previous, gravity])
        causes[t] = agent.tracker.cause
        if trace is not None:
            trace(t, images, audio, agent)
        # Retired rows never contribute another score or affect a live row.
        agent.estimate[reason != 0] = 0.
        u[reason != 0] = 0.
    if model != json.loads(MODEL.read_bytes()):
        raise AssertionError('Checkpoint changed during evaluation')
    return s, log, causes, last, reason


def first(mask, begin, stop, consecutive=1):
    """Delay through the confirming frame, or -1 for censored/missing results."""
    ticks = np.arange(len(mask))[:, None]
    valid = mask & (ticks >= begin) & (ticks < stop)
    hit = valid.copy()
    for k in range(1, consecutive):
        hit[:k] = False
        hit[k:] &= valid[:-k]
    return np.where(hit.any(0), hit.argmax(0)-begin+1, -1)


def measures(arm, s, log, causes, last, reason):
    case = ARMS[arm][1]
    ratio = field(s, case)
    ticks = np.arange(len(log))[:, None]
    active = ticks <= last
    mid = active & (ticks >= s.change) & (ticks < s.back)
    valid = active & (ticks >= 160)
    scale = log[:, :, 6]
    stop = np.minimum(last+1, s.back)
    # Require an identified change before counting a successful recall.
    matched = first(abs(scale-ratio) <= .15, s.change, stop, 5)
    known = (matched > 0) & (abs(scale[s.back-1, np.arange(len(last))]-ratio) <= .15)
    ret = first(scale == 1., s.back, np.minimum(last+1, s.hit), 5)
    recall = (scale[s.hit-1, np.arange(len(last))] == 1.) & (last >= s.hit)
    tail = mid & (ticks >= s.back-50)
    votes = np.stack([((causes == k) & tail).sum(0) for k in range(4)], axis=1)
    label = np.where(votes.max(1) > 25, votes.argmax(1), -1)
    peaks = np.rad2deg(np.where(valid, tilt(log[:, :, :4]), 0.).max(axis=0))
    before = active & (ticks < s.change)
    final = active & (ticks > END-50)
    return dict(fail=reason, end=last, peak=peaks.round(5), cause=label,
                changed=((scale != 1.) & mid).any(0).astype(int),
                early=((scale != 1.) & before).any(0).astype(int),
                flip=first(scale < 0., s.change, stop),
                match=matched, known=known.astype(int),
                positive=np.where((ratio < 0.) & known, first(scale > 0., s.back,
                                  np.minimum(last+1, s.hit)), -1),
                recall=np.where(known, ret, -1),
                recovered=(known & recall & (ret > 0)).astype(int),
                retained=(known & recall & (ret > 0) & (reason == 0)
                          & ~((scale != 1.) & final).any(0)).astype(int),
                # The same 50 observations per surviving trial for late errors.
                late_error=np.where(last >= s.back-1, np.median(
                    abs(scale[s.back[:, None]-np.arange(1, 51), np.arange(len(last))[:, None]]
                        -ratio[:, None]), axis=1).round(6), -1.))
