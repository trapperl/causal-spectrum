"""Causal control from RGB images and stereo PCM. No simulator inputs."""
import json
from pathlib import Path

import numpy as np

import av_camera
import bridge_model
import bridge_rig

DT = .02
SAMPLES = 160
BANDS = np.array([650., 1350.])
PHASE = 2*np.pi*BANDS[:, None]*np.arange(SAMPLES)/8000
FILTERS = np.stack((np.cos(PHASE), np.sin(PHASE)), axis=1)


def wrap(x):
    return (x+np.pi) % (2*np.pi)-np.pi


def joints(absolute):
    a, b = np.moveaxis(absolute, -1, 0)
    return np.stack([a, wrap(b-a)], axis=-1)


def absolute(z):
    return np.stack((z[..., 0], z[..., 0]+z[..., 1]), axis=-1)


def features(samples):
    """Extract signed stereo contrasts in two resonant bands, without an event clock."""
    samples = np.asarray(samples)
    if samples.shape[-2:] != (2, SAMPLES) or samples.dtype != np.int8:
        raise ValueError('Expected 20 ms of signed 8-bit stereo at 8 kHz')
    spec = samples @ FILTERS.reshape(4, SAMPLES).T
    levels = np.hypot(spec[..., ::2], spec[..., 1::2])/SAMPLES
    contrast = levels[..., 0, :]-levels[..., 1, :]
    return np.where(np.abs(contrast) > 1., contrast, 0.)


def fit_ear(samples, quiet, struck):
    """The labels are the displacement differences between two visible videos."""
    target = wrap(joints(struck)-joints(quiet))/DT
    weights = np.linalg.lstsq(features(samples), target, rcond=None)[0]
    return dict(weights=weights.tolist())


def correct(model, predicted, sound, camera=None, seeing=None, returning=None):
    """Update after the preceding action. Audio covers that same 20 ms interval."""
    rate = features(sound) @ model['ear']['weights']
    prior = predicted + np.concatenate((DT*rate, rate), axis=-1)
    if camera is None:
        return prior
    # Only actual images reach the encoder. Never difference against a stale
    # frame after an outage. Let subsequent visible steps correct velocity.
    out = prior.copy()
    mask = np.ones(prior.shape[:-1], bool) if seeing is None else seeing
    estimate = prior[mask]
    measured = joints(av_camera.observe(model['camera'], camera)).reshape(-1, 2)
    innovation = wrap(measured-estimate[:, :2])
    beta = np.where(np.max(abs(innovation), axis=1) > .003, .88, .25)
    if returning is not None:
        beta = np.where(returning[mask], .12, beta)
    estimate[:, :2] += .82*innovation
    estimate[:, 2:] += (beta/DT)[:, None]*innovation
    out[mask] = estimate
    return out


def command(model, estimate, tick):
    """Use the shared controller's legal motor grid with ordinary wiring."""
    cost = bridge_model.cost_rig(model['rig'], estimate, tick)
    return bridge_model.TORQUE[cost.argmin(axis=-1)]/4.


class Controller:
    """One stream. The only feedback arguments are the current frame and sound."""
    def __init__(self, model):
        self.model = model
        self.estimate = None
        self.tick = 0
        self.prediction = None
        self.hidden = False

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    def act(self, frame, sound):
        if self.tick == 0:
            if frame is None:
                raise ValueError('Initial image required')
            angle = joints(av_camera.observe(self.model['camera'], frame))
            self.estimate = np.concatenate([angle, np.zeros(2)])
        else:
            self.estimate = correct(self.model, self.prediction, sound, frame,
                                    returning=np.asarray(self.hidden))
        self.hidden = frame is None
        u = float(command(self.model, self.estimate, self.tick))
        self.prediction = bridge_rig.predict(self.model['rig'], self.estimate, u)
        self.tick += 1
        return u
