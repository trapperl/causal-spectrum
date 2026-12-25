"""Fit one checkpoint, evaluate closed-loop behavior, build the offline lab."""
import argparse
import json
from pathlib import Path

import numpy as np

import body_camera as camera
import body_model as model
import body_plant as plant
import body_words as words

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'results' / 'spectrum' / 'body'
TRAIN, TEST = 217, 67139
ROWS = 131072
SHOVE = 4.5
BLIND = 10


def train():
    before, angles, action, after = plant.examples(TRAIN, ROWS)
    previous, poses, outcomes = map(plant.tokens, (before, angles, after))
    speed = model.wrap(poses-previous)
    motion = model.fit(previous, poses, action, outcomes)
    rng = np.random.default_rng(TRAIN+1)
    sides = rng.choice([-1, 1], 512)
    sounds = [plant.knock(rng, side) for side in sides]
    # Compare two samples of angular displacement across a knock at rest.
    knocked, _ = plant.step(np.zeros(len(sides)), sides*SHOVE, 0)
    effects = model.fit_audio(sounds, model.wrap(plant.tokens(knocked)))
    return dict(motion=motion, camera=camera.fit(), sound=effects,
                words=words.fit(poses, speed))


def look(cam, angle):
    return camera.observe(cam, camera.frame(angle))


def perception(book, dynamics):
    before, angles, action, after = plant.examples(TEST, 2048)
    cam = book['camera']
    def read(angles):
        return np.array([look(cam, a) for a in angles])
    poses = read(angles)
    speeds = model.wrap(poses - read(before))
    true = plant.tokens(angles)
    true_speed = model.wrap(true - plant.tokens(before))
    pred, _ = model.predict(dynamics, poses, speeds, action)
    caption_hits = byte_hits = total = 0
    sqerr = dict(predicted=0, repeat=0, coast=0)
    for i, angle in enumerate(after):
        image = camera.frame(angle).astype('i8')
        for key, frame in [('predicted', camera.decode(cam, pred[i])),
                           ('repeat', camera.frame(angles[i])),
                           ('coast', camera.decode(cam, poses[i]+speeds[i]))]:
            sqerr[key] += int(np.sum((image-frame)**2))
        expected = words.describe(true[i], true_speed[i])
        text = words.caption(book['words'], poses[i], speeds[i])
        caption_hits += int(text == expected)
        for j, letter in enumerate(expected):
            votes = words.scores(book['words'], poses[i], speeds[i], expected[:j])
            byte_hits += int(max(votes, key=votes.get) == letter)
            total += 1
    error = model.wrap(pred-plant.tokens(after))
    return dict(samples=len(after), pose_mae=float(np.abs(model.wrap(poses-true)).mean()),
                next_pose_mae=float(abs(error).mean()),
                pixel_mse={k: v/(len(after)*camera.SIZE**2) for k,v in sqerr.items()},
                exact_captions=caption_hits, correct_next_bytes=byte_hits, bytes=total)


def trials(book, dynamics, values, mode, count=64):
    """Each track starts at rest, receives one push and loses ten images."""
    rng = np.random.default_rng(TEST+1)
    angle = np.pi+rng.uniform(-0.45, 0.45, count)
    rate = np.zeros(count)
    sides = rng.choice([-1, 1], count)
    sounds = [plant.knock(rng, side) for side in sides]
    previous = np.array([look(book['camera'], a) for a in angle])
    held = []
    for i in range(200):
        if i == 100:
            rate += SHOVE*sides
        if 100 < i <= 100+BLIND:
            pose, speed = forecast
        else:
            pose = np.array([look(book['camera'], a) for a in angle])
            # The first visible frame corrects position. A velocity measurement
            # needs two consecutive real images, so continue the forecast once.
            speed = forecast[1] if i == 101+BLIND else model.wrap(pose-previous)
        if i == 100 and mode in ('stereo', 'swapped'):
            sign = 1 if mode == 'stereo' else -1
            speed += np.array([model.hear(book['sound'], wave[::sign]) for wave in sounds])
        action = model.choose(dynamics, values, pose, speed)
        if mode == 'passive':
            action[:] = 0
        forecast = model.predict(dynamics, pose, speed, action)
        previous = pose
        angle, rate = plant.step(angle, rate, action)
        held.append((np.cos(angle) > np.cos(.1)) & (np.abs(rate) < .3))
        if i == 100+BLIND-1:
            error = abs(model.wrap(forecast[0]-plant.tokens(angle)))
    held = np.array(held)
    # First run of 20 continuously settled frames after the disturbance.
    windows = np.lib.stride_tricks.sliding_window_view(held[100:], 20, axis=0).all(-1)
    first = np.where(windows.any(0), windows.argmax(0), 100)
    return dict(starts=count, upright_before_push=int(held[80:100].all(0).sum()),
                blind_end_mae=float(error.mean()),
                held_by_4s=int(windows[:31].any(0).sum()),
                median_settle_start_steps=float(np.median(first)) if np.all(first < 100) else None,
                upright_after_push=int(held[-20:].all(0).sum()))


def evaluate(book):
    dynamics = model.arrays(book['motion'])
    values = model.plan(dynamics)
    return dict(training_seed=TRAIN, test_seed=TEST, transitions=ROWS,
                perception=perception(book, dynamics),
                control={mode: trials(book, dynamics, values, mode)
                         for mode in ('stereo', 'silent', 'swapped', 'passive')})


def build(book, destination):
    page = (ROOT/'body_lab.html.in').read_text(encoding='utf-8')
    for name in ('body_camera.js', 'body_words.js', 'body_model.js'):
        page = page.replace('/* '+name+' */', (ROOT/name).read_text(encoding='utf-8'))
    page = page.replace('/* WEIGHTS */', json.dumps(book, separators=(',', ':')))
    destination.write_text(page, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='refit the checkpoint')
    parser.add_argument('--score', action='store_true', help='evaluate on fresh simulated cases')
    parser.add_argument('--html', type=Path, help='build standalone HTML at this path')
    args = parser.parse_args()
    weights = RESULTS/'model.json'
    if not (args.train or args.score or args.html):
        parser.print_help()
        parser.exit()
    if args.train:
        RESULTS.mkdir(exist_ok=True, parents=True)
        weights.write_text(json.dumps(train(), separators=(',', ':'))+'\n')
    book = json.loads(weights.read_text())
    if args.score:
        result = json.dumps(evaluate(book), indent=2)
        (RESULTS/'scores.json').write_text(result+'\n')
        print(result)
    if args.html:
        build(book, args.html)
