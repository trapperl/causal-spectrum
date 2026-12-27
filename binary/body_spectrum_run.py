"""External single-link simulator, calibration and scorer. FP stays here."""
import json
import numpy as np

import body_camera as camera
import body_plant as plant
import body_spectrum as core
import body_spectrum_eye as vision
import body_spectrum_ear as audio


def measurements(ids, actions):
    p, v = core.grid()
    x, dv = p[list(ids), None], v[list(ids), None]
    after, _ = plant.step(x / plant.SCALE, dv / (plant.DT * plant.SCALE), np.array(actions))
    return core.wrap(plant.tokens(after)-x) - dv


def train():
    labels = np.arange(4, 4096, 8)
    eye = vision.fit([camera.frame(x / plant.SCALE) for x in labels], labels)
    rng = np.random.default_rng(218)
    signs = rng.choice([-1, 1], 512)
    sounds = [plant.knock(rng, s) for s in signs]
    knocked, _ = plant.step(np.zeros(len(signs)), signs*4.5, 0)
    ear = audio.fit(sounds, core.wrap(plant.tokens(knocked)))
    ids = np.arange(core.STATES)
    source = ids[(ids//core.M)%2 == 0]
    target = ids[(ids//core.M)%2 == 1]
    def request(selected):
        return measurements(selected, (1,)).ravel()
    changes, inferred, audit = core.train(measurements(source, core.ACTIONS),
                                          measurements(target, (-1, 0)), request)
    return eye, ear, changes, inferred, audit


def trials(eye, ear, dynamics, mode, count=64, seed=67140):
    """Same starts, physical interventions and criteria as body_train.trials."""
    rng = np.random.default_rng(seed)
    angle = np.pi + rng.uniform(-0.45, 0.45, count)
    rate = np.zeros(count)
    sides = rng.choice([-1, 1], count)
    sounds = [plant.knock(rng, s) for s in sides]
    control = core.Controller(eye, ear, dynamics)
    held, actions = [], []
    for t in range(200):
        wave = None
        if t == 100:
            if mode not in ('false_knock', 'no_push'):
                rate += 4.5*sides
            if mode in ('stereo', 'collapsed', 'swapped', 'video_stereo', 'false_knock'):
                wave = [s[::-1] if mode == 'swapped' else s for s in sounds]
        images = None if 100 < t <= 110 and not mode.startswith('video_') else [camera.frame(x) for x in angle]
        action = control.act(images, wave, passive=mode == 'passive', collapse=mode == 'collapsed')
        actions.append(action)
        angle, rate = plant.step(angle, rate, action)
        held.append((np.cos(angle) > np.cos(.1)) & (np.abs(rate) < .3))
        if t == 109:
            error = abs(core.wrap(control.forecast[0]-plant.tokens(angle)))
    held = np.array(held)
    windows = np.lib.stride_tricks.sliding_window_view(held[100:], 20, axis=0).all(-1)
    first = np.where(windows.any(0), windows.argmax(0), 100)
    return dict(starts=count, median_settle_start_steps=float(np.median(first)) if np.all(first < 100) else None,
                upright_before_push=int(held[80:100].all(0).sum()),
                blind_end_mae=float(error.mean()),
                held_by_4s=int(windows[:31].any(0).sum()),
                upright_after_push=int(held[-20:].all(0).sum())), np.array(actions)


def run():
    eye, ear, changes, inferred, audit = train()
    dynamics = core.Dynamics(changes).plan()
    audit['motion_classes'] = len(dynamics.classes)
    audit['states'] = core.STATES
    modes, commands = {}, {}
    for mode in ('stereo', 'silent', 'swapped', 'passive', 'collapsed', 'video_stereo',
                 'video_silent', 'false_knock', 'no_push'):
        modes[mode], commands[mode] = trials(eye, ear, dynamics, mode)
    # Freeze forecasts and test runs before opening any withheld outcomes.
    actual = measurements(inferred, (1,)).ravel()
    errors = abs(actual - changes[inferred, 2])
    audit.update(exact_inferred=int(np.sum(errors == 0)), worst_error=int(errors.max(initial=0)))
    raw = core.Dynamics(changes, shared=False).plan()
    if not np.array_equal(raw.values, dynamics.values):
        raise AssertionError('value change after exact sharing')
    modes['unshared'], commands['unshared'] = trials(eye, ear, raw, 'stereo')
    if not np.array_equal(commands['unshared'], commands['stereo']):
        raise AssertionError('action changed after exact sharing')
    # Break only the pairing of inferred predictions and held-out contexts.
    shuffled = changes.copy()
    shuffled[inferred, 2] = changes[inferred[::-1], 2]
    wrong = core.Dynamics(shuffled).plan()
    modes['reversed_links'], commands['reversed_links'] = trials(eye, ear, wrong, 'stereo')
    for name in commands:
        modes[name]['actions_changed_vs_stereo'] = int(np.sum(commands[name] != commands['stereo']))
    return dict(seed=67140, motion=audit, control=modes, camera=eye.audit(), ear=ear.audit())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
