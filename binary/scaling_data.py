"""060. Sample related bodies and collect continuous histories on sources only."""
import numpy as np

from free_control import DOWN, SENSOR, SPEED_LIMIT, speed
from glide_scene import stream
import living_fit as learner
import pend_discover as plant


SOURCE, TARGET, STEPS = 17, 8, 2400


def _sources(rng):
    """One jittered point per coarse cell and per fine marginal stratum."""
    # Spread points out, including the nominal source. Select by geometry
    # alone, before generating the held-out lengths or observing motion.
    row, col = np.indices((4, 4))
    choices = []
    for _ in range(32):
        x = 4*col + rng.random((4, 4)).argsort(axis=0)
        y = 4*row + rng.random((4, 4)).argsort(axis=1)
        bins = np.stack([x, y], axis=2).reshape(16, 2)
        ratios = .8+.025*(bins+rng.random((16, 2)))
        choices.append(np.vstack((ratios, [1., 1.])))
    options = np.array(choices)
    a, b = np.triu_indices(SOURCE, 1)
    distance = ((options[:, a]-options[:, b])**2).sum(2)
    return options[distance.min(1).argmax()]


def split(base):
    """One shared hidden payload and frictions. Both lengths are observable."""
    params = plant.draw(base, 1)[0]
    source = _sources(stream(base, 60001))
    rng = stream(base, 60002)
    # The four corner cells enclose the central square. Exclude near copies.
    inside = []
    while len(inside) < 2:
        point = rng.uniform(.9, 1.1, 2)
        if np.min(((source-point)**2).sum(1)) >= .02**2 and (
                not inside or np.linalg.norm(inside[0]-point) >= .05):
            inside.append(point)
    long = rng.uniform(1.23, 1.35, (3, 2))
    short = rng.uniform(.65, .77, (3, 2))
    mixed = [[long[2, 0], short[2, 1]], [short[2, 0], long[2, 1]]]
    target = np.vstack((inside, long[:2], short[:2], mixed))
    return params, source*plant.LENGTHS, target*plant.LENGTHS


def observe(base, params, source, guard=lambda: None):
    """Each source starts hanging once. The fitter receives sensors and torque."""
    if np.shape(params) != (3,) or np.shape(source) != (SOURCE, 2):
        raise ValueError('Expected a single family and its 17 source bodies')
    rng = stream(base, 60003)
    drive = np.stack([learner.excite(int(rng.integers(2**31)), STEPS)
                      for _ in range(SOURCE)])
    path = np.empty((SOURCE, STEPS+1, 4))
    path[:, 0] = DOWN
    noise = stream(base, 60004).normal(size=path.shape)*SENSOR/20.
    commands = np.empty((SOURCE, STEPS))
    for t in range(STEPS):
        if t % 100 == 0:
            guard()
        commands[:, t] = learner.command(drive[:, t], path[:, t]+noise[:, t])
        path[:, t+1] = plant.step(params, source, path[:, t], commands[:, t])
    if not np.isfinite(path).all():
        raise ValueError('Nonfinite source trajectory')
    laws = []
    for z, u in zip(path+noise, commands, strict=True):
        guard()
        laws.append(learner.fit(z, u))
    return laws, (speed(path) > SPEED_LIMIT).any(1)
