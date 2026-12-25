"""Two-link simulator and sensor calibration bench. Hidden from the policy."""
import numpy as np

import av_camera
import av_model as model
import bridge_rig


def impulse(site, side, strength):
    """Horizontal momentum in N s, positive to the right. 0=elbow and 1=tip."""
    return side*np.where(site == 0, .09+.15*strength, .045+.085*strength)


def strike(z, site, amount):
    """Apply M(q) delta-velocity = J_x(q)^T impulse, then let the motor act."""
    q, r = z[..., 0], z[..., 1]
    d = .3**2*(.65/3+.45)
    u = .4**2*(1/3+.65+.45)
    k = .4*.3*(.325+.45)*np.cos(r)
    s = .4*np.cos(q)*amount
    t = site*.3*np.cos(q+r)*amount
    det = u*d-k*k
    result = z.copy()
    result[..., 2] += (d*s-k*t)/det
    result[..., 3] += ((u+k)*t-(d+k)*s)/det
    return result


def noise(rng, n):
    return np.clip(np.rint(rng.normal(size=(n, 2, model.SAMPLES))*2), -127, 127).astype('i1')


def knock(rng, site, side, strength):
    """A pair of instrumented strikers. The waveform carries no angle samples."""
    n = len(site)
    level = abs(impulse(site, side, strength))/np.where(site == 0, .24, .13)
    amp = 100*level*rng.uniform(.95, 1.05, n)
    freq = model.BANDS[site]+rng.uniform(-7, 7, n)
    phase = rng.uniform(-np.pi, np.pi, n)
    t = np.arange(model.SAMPLES)
    pulse = amp[:, None]*np.exp(-t/56)*np.sin(2*np.pi/8000*freq[:, None]*t+phase[:, None])
    weak = rng.uniform(.30, .37, n)
    gains = np.where(side[:, None] == [1, -1], 1., weak[:, None])
    return np.clip(np.rint(gains[..., None]*pulse[:, None]+noise(rng, n)), -127, 127).astype('i1')


def fit_audio(camera, seed=39154, n=2048):
    """Match two camera observations from identical resets, one with a knock."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1., 1., (n, 4))*[.075, .075, .25, .25]
    u = rng.uniform(-1., 1., n)
    site, side = rng.integers(2, size=n), rng.choice([-1, 1], n)
    strength = rng.random(n)
    def view(state):
        image = av_camera.frame(model.absolute(state)+rng.normal(size=(n, 2))*.0003)
        return av_camera.observe(camera, image)
    quiet = view(bridge_rig.plant(z, u))
    moved = strike(z, site, impulse(site, side, strength))
    hit = view(bridge_rig.plant(moved, u))
    return model.fit_ear(knock(rng, site, side, strength), quiet, hit)
