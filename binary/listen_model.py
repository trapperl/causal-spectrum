"""Learn from visible examples, then predict through a missing camera stream."""
import numpy as np

import av_camera
import av_model as av
import bridge_rig
import identify_model as body
from free_plan import DT, T, error
from gravity_model import grid

MIN_MOTION = .13
RETURN_RMS = .15
NEIGHBORS = 5


def acoustic(pcm):
    """Resonance, amplitude and spatial fingerprint of a 20 ms packet."""
    pcm = np.asarray(pcm)
    if pcm.dtype != np.int8 or pcm.shape[1:] != (2, av.SAMPLES):
        raise ValueError('Expected a batch of signed 8-bit stereo packets')
    spec = pcm @ av.FILTERS.reshape(4, av.SAMPLES).T
    c = (spec[..., ::2]+1j*spec[..., 1::2])/av.SAMPLES
    strength = np.linalg.norm(c, axis=1)
    band = strength.argmax(axis=1)
    left, right = c[np.arange(len(c)), :, band].T
    phase = left*right.conj()
    phase /= np.maximum(abs(phase), 1.e-8)
    ratio = np.log((abs(left)+.01)/(abs(right)+.01))
    features = np.column_stack((ratio, phase.real, phase.imag))
    return band, strength.max(axis=1), features


def observe(camera, frames, u):
    """Use only visible image differences as targets for both fits."""
    if frames.shape != (len(u), 4, 64, 64, 3):
        raise ValueError('Expected two common frames and two continuations')
    before, now, quiet, heard = av.joints(av_camera.observe(camera, frames)).swapaxes(0, 1)
    x = np.column_stack((now, av.wrap(now-before)/DT, u))
    return x, av.wrap(quiet-now)/DT, av.wrap(heard-quiet)/DT


def fit_body(model, load, x, quiet):
    """Project quiet motion errors on the two previously learned payload maps."""
    predicted = bridge_rig.predict(model['rig'], x[:, :4], x[:, 4])[:, 2:]
    residual = quiet-predicted
    base, maps = body.maps(model['rig'], load)
    options = maps[[body.HEAVY, body.LIGHT]]
    response = x @ options[:, 2:].transpose(0, 2, 1)
    scales = (response*residual).sum((1, 2))/np.maximum((response**2).sum((1, 2)), 1.e-10)
    delta = np.clip(scales, 0, 1.15)[:, None, None]*options
    losses = ((residual-x@delta[:, 2:].transpose(0, 2, 1))**2).sum((1, 2))
    correction = delta[losses.argmin()]
    return correction.tolist(), body.gains(base+correction).tolist()


class MorePractice(ValueError):
    """A short probe ruled out using the protected original."""


def calibrate(model, load, frames, commands, sounds):
    """Recognize a protected original from prediction error, else refit a local slot."""
    if len(sounds) != len(commands) or len(sounds) < 12:
        raise ValueError('Need at least twelve matched practice clips')
    x, quiet, moved = observe(model['camera'], frames, commands)
    expected = av.features(sounds[:12]) @ model['ear']['weights']
    rms = np.sqrt(np.mean((expected-moved[:12])**2))
    if rms <= RETURN_RMS:
        return dict(original=True, rms=float(rms))
    if len(sounds) < 32:
        raise MorePractice('Unfamiliar setup needs more visible practice')
    delta, gain = fit_body(model, load, x, quiet)
    band, level, location = acoustic(sounds)
    # Each row stores a spatial cue, energy scale and observed response.
    rows = np.column_stack((band, location, level, moved))
    return dict(original=False, rms=float(rms), delta=delta, gain=gain,
                rows=rows.round(7).tolist())


def listen(rows, pcm):
    """Five closest same-band cues vote on motion. Fit its rate per unit level."""
    band, level, location = acoustic(pcm)
    # Only a few streams contain a strong enough packet on most ticks.
    change = np.zeros((len(rows), 2))
    react = np.zeros(len(rows), bool)
    keep = level > 1.
    if not keep.any():
        return change, react
    rows = rows[keep]
    d2 = np.sum((rows[:, :, 1:4]-location[keep, None])**2, axis=2)
    d2[rows[:, :, 0] != band[keep, None]] = np.inf
    near = np.argsort(d2, axis=1, kind='stable')[:, :NEIGHBORS]
    which = np.arange(len(rows))[:, None]
    neighbors = rows[which, near]
    amplitude, moved = neighbors[:, :, 4], neighbors[:, :, 5:]
    active = (np.linalg.norm(moved, axis=2) > MIN_MOTION) & np.isfinite(d2[which, near])
    trust = active.sum(axis=1) >= 3
    w = amplitude*active
    slope = (moved*w[..., None]).sum(axis=1)/np.maximum((w*w).sum(1, keepdims=True), 1.e-9)
    change[keep] = slope*(level[keep]*trust)[:, None]
    react[keep] = trust
    return change, react


class Batch:
    """One calibration per stream. No input for site, timing, contact or pose."""
    def __init__(self, model, memories, mode='adaptive'):
        if mode not in ('adaptive', 'frozen', 'muted'):
            raise ValueError('Invalid listening condition')
        self.model = model
        self.mode = mode
        self.n = len(memories)
        self.old = np.array([m['original'] for m in memories])
        self.rows = np.asarray([m['rows'] for m in memories if not m['original']])
        self.delta = np.array([m.get('delta', np.zeros((4, 5))) for m in memories])
        self.gain = np.array([m.get('gain', model['rig']['gain'][-1]) for m in memories])
        self.tick = 0
        self.hidden = np.zeros(self.n, bool)
        self.react = np.zeros(self.n, bool)

    def hear(self, pcm):
        change = np.zeros((self.n, 2))
        self.react.fill(False)
        if self.mode == 'muted':
            return change
        # Background packets are still examined at every tick.
        old = self.old if self.mode == 'adaptive' else np.ones(self.n, bool)
        if old.any():
            change[old] = av.features(pcm[old]) @ self.model['ear']['weights']
            self.react[old] = (change[old] != 0).any(axis=1)
        if (~old).any():
            change[~old], self.react[~old] = listen(self.rows, pcm[~old])
        return change

    def act(self, rgb, seeing, pcm):
        """Only the seeing rows supply pixels. Keep forecasting during outages."""
        if not self.tick:
            if not seeing.all():
                raise ValueError('Need an initial image for each rig')
            z = np.zeros((self.n, 4))
            z[:, :2] = av.joints(av_camera.observe(self.model['camera'], rgb))
        else:
            z = bridge_rig.predict(self.model['rig'], self.estimate, self.u)
            if self.tick > T:
                h = np.column_stack((error(self.estimate), self.u))
                z += (self.delta@h[..., None])[..., 0]
            rates = self.hear(pcm)
            z += np.column_stack((DT*rates, rates))
            if seeing.any():
                pose = av.joints(av_camera.observe(self.model['camera'], rgb))
                diff = av.wrap(pose-z[seeing, :2])
                beta = np.where(abs(diff).max(axis=1) > .003, .88, .25)
                z[seeing, :2] += .82*diff
                z[seeing, 2:] += (np.where(self.hidden[seeing], .12, beta)/DT)[:, None]*diff
        self.estimate = z
        self.hidden = ~seeing
        self.u = av.command(self.model, z, self.tick)
        if self.tick >= T:
            local = ~self.old
            self.u[local] = grid((self.gain[local]*error(z[local])).sum(1))
        self.tick += 1
        return self.u


class Session:
    """Retain a protected original and one replaceable local calibration."""
    def __init__(self, model, load, active=None):
        self.model, self.load = model, load
        self.active = dict(original=True) if active is None else active

    def practice(self, frames, commands, sounds):
        try:
            result = calibrate(self.model, self.load, frames, commands, sounds)
        except MorePractice:
            # With only a short probe, keep the current setting if the
            # original still predicts poorly. Do not fit to the return.
            return False
        self.active = result
        return result['original']
