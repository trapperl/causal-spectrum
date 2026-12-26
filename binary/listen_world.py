"""Simulated calibration bench and paired stereo recordings. Evaluator only."""
from dataclasses import dataclass

import numpy as np

import av_camera
import av_model as av
import av_world
import identify_check
from pend_discover import LENGTHS, step
from trio_arm import NOMINAL


@dataclass(frozen=True)
class Rig:
    mass: float
    mics: tuple
    speaker: float

    def body(self):
        return np.array([self.mass, *NOMINAL[1:]])


def layout(rng, index):
    # Cross mounting order with increased/decreased mass, randomize within strata.
    left, right = rng.uniform(.18, .88, 2)
    mics = (-left, right) if index % 2 else (right, -left)
    mass = rng.uniform(.17, .31) if index % 4 < 2 else rng.uniform(.69, 1.)
    return Rig(mass, mics, rng.choice([-1, 1])*rng.uniform(.10, .53))


def render(rng, rig, site, side, strength):
    """Two sources use the same carrier, envelope, emission level and noise.

    Compare the sound of the striker with that of a nearby loudspeaker. The
    only systematic acoustic difference is propagation from a different place.
    """
    n = len(site)
    level = abs(av_world.impulse(site, side, strength))/np.where(site == 0, .24, .13)
    amp = 100*level*rng.uniform(.95, 1.05, n)
    freq = av.BANDS[site]+rng.uniform(-7, 7, n)
    phase = rng.uniform(-np.pi, np.pi, n)
    noise = av_world.noise(rng, n)
    jitter = rng.normal(0, .015, n)

    def packet(x):
        distance = np.hypot(x[:, None]-rig.mics, .38)
        # Remove common onset latency so it cannot be used as a contact flag.
        delay = (distance-distance.min(axis=1, keepdims=True))*8000/343
        time = np.arange(av.SAMPLES)-delay[..., None]
        wave = np.sin(2*np.pi/8000*freq[:, None, None]*time+phase[:, None, None])
        gain = .38*amp[:, None]/distance
        clip = gain[..., None]*wave*np.exp(-time/56)*(time >= 0)
        return np.clip(np.rint(clip+noise), -127, 127).astype('i1')
    return packet(.60*side+jitter), packet(rig.speaker+jitter)


def practice(rng, rig, n=96):
    """Unordered visible resets. A quiet continuation is paired with a sound.

    rig=None chooses the original instrumented audio bench. The learner only
    sees image quartets, commands, and the sound from the last branch.
    """
    if n <= 0 or n % 4 or (rig is not None and n % 8):
        raise ValueError('Incomplete practice blocks')
    params = NOMINAL if rig is None else rig.body()
    idx = rng.permutation(n)
    site, side = idx % 2, 1-2*((idx//2) % 2)
    contact = np.ones(n, bool) if rig is None else idx % 8 < 4
    strength = rng.random(n)
    impulse = av_world.impulse(site, side, strength)*contact
    if rig is None:
        sound = av_world.knock(rng, site, side, strength)
    else:
        a, b = render(rng, rig, site, side, strength)
        sound = np.where(contact[:, None, None], a, b)

    initial = rng.uniform(-1., 1., (n, 4))*[.08, .07, .8, 1.]
    u = rng.integers(-20, 21, n)/4.
    now = step(params, LENGTHS, initial, 0.)
    quiet = step(params, LENGTHS, now, u)
    kicked = identify_check.strike(now, site, impulse, np.full(n, params[0]))
    heard = step(params, LENGTHS, kicked, u)
    z = np.stack((initial, now, quiet, heard), axis=1)
    rgb = av_camera.frame(av.absolute(z)+rng.normal(size=(n, 4, 2))*.0003)
    return rgb, u, sound
