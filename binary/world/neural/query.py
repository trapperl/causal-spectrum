"""CPU-only private forecast and training-example retrieval for one local clip.

The model sees 16 aligned image / sound packets and an empty caption. The NPY
holds the three predictions. Previews are retrieved examples, never a decode
of those vectors or a peek at what followed the input.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import wave

import numpy as np

if __package__:
    from . import data, guard
else:
    import data, guard


check = guard.check
ARMS = ('reference', 'enhanced')
FPS = 8


def _decode(src, start, video):
    # Keep the local file seekable even for MP4s with a trailing index. Pass
    # neither a user URL nor a playlist to the demuxer. Bound both outputs.
    src.seek(0)
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror',
           '-protocol_whitelist', 'file,pipe', '-format_whitelist', 'mov,matroska,avi,mpegts',
           '-threads', '1', '-filter_threads', '1', '-ss', str(start/FPS),
           '-t', str(data.PAST/FPS), '-i', 'file:/proc/self/fd/0']
    if video:
        cmd += ['-map', '0:v:0', '-vf', 'fps=8,scale=32:32:flags=area',
                '-frames:v', str(data.PAST), '-pix_fmt', 'rgb24', '-f', 'rawvideo']
    else:
        cmd += ['-map', '0:a:0', '-ac', '1', '-ar', '8000', '-t', str(data.PAST/FPS),
                '-f', 's16le']
    return subprocess.run(cmd + ['pipe:1'], stdin=src, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=60, check=True,
                          env={'PATH': os.environ.get('PATH', os.defpath)}).stdout


def visible(clip, start, h):
    check(type(start) is int and start >= 0 and h in data.HORIZONS)
    if clip.is_dir():
        with data.continuous.ordinary(clip/'clip.rgb') as rgb:
            pixels = data._read(rgb, start, data.PAST, data.continuous.RGB)
        with data.continuous.ordinary(clip/'clip.pcm') as pcm:
            samples = data._read(pcm, start, data.PAST, data.continuous.PCM)
    else:
        with data.continuous.ordinary(clip) as src:
            pixels, samples = _decode(src, start, True), _decode(src, start, False)
    rgb = np.frombuffer(pixels, np.uint8).reshape(1, data.PAST, 32, 32, 3)
    pcm = np.frombuffer(samples, '<i2').reshape(1, data.PAST, 1000)
    return (data._rgb(rgb), data._pcm(pcm), np.zeros((1, data.TEXT), np.int64),
            np.array([h], np.int64))


def _private(path):
    path = path.absolute()
    check(guard.RUNS in path.parents and '..' not in path.parts
          and not any(p.is_symlink() for p in (path, *path.parents)))
    return path


def checkpoint(args, tape, load):
    """Read a verified, inactive generation without opening it for updates."""
    folder = _private(args.run)
    check(folder.stat().st_mode & 0o077 == 0)
    with data.continuous.ordinary(folder/'lock') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        current = folder/'current.json'
        check(guard._ordinary(current) <= guard.MIB)
        state = json.loads(current.read_bytes())
        gen = state['generation']
        check(state['status'] in ('complete', 'paused', 'time_stop')
              and type(gen) is int and gen > 0)
        identity = state['identity']
        check(identity['tape'].endswith(':' + guard._digest(args.noise)))
        path = folder/f'model-{gen:06d}.pt'
        check(guard._digest(path) == state['digest'])
        with data.continuous.ordinary(path) as stream:
            obj = load(stream)
        check(obj['pin'] == identity['pin'] and obj['training_digest'] == tape.digest)
        idx = ARMS.index(args.arm)
        arm = obj['arms'][idx]
        count = obj['train_count']
        if obj.get('epoch') == 0:
            count = min(count, 8*obj['group'])
        elif 'paired' in (arm or {}) and not arm['paired']:
            count = min(count, arm['stats']['updates']//4)
        check(type(count) is int and 0 < count <= len(tape) and arm is not None
              and arm['stats']['updates'] == state['cursor']['updates'][idx])
        return arm, count


def _unit(x, n):
    x = np.asarray(x, dtype=np.float64)
    check(x.shape == (n, 3, 128) and np.isfinite(x).all())
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def retrieve(tape, count, h, pred, encode):
    """Rank one aligned target per training record, breaking ties by order."""
    check(0 < count <= len(tape) and h in data.HORIZONS)
    probe = _unit(pred, 1)
    frame = data.PAST - 1 + h
    av = word = -np.inf
    source = caption = None
    for first in range(0, count, 32):
        packets = []
        for i in range(first, min(first + 32, count)):
            rgb, pcm, text = tape.read(i)
            check(len(rgb) == len(pcm) and len(rgb) >= frame + FPS)
            packets.append((rgb[frame].copy(), pcm[frame].copy(), text))
            del rgb, pcm
        x, s, t = map(np.stack, zip(*packets))
        target = _unit(encode((data._rgb(x), data._pcm(s), t)), len(t))
        similarities = (target * probe).sum(axis=-1).clip(-1., 1.)
        for i, (image, sound, text) in enumerate(similarities, first):
            joint = float((image + sound) / 2)
            if joint > av:
                av, source = joint, i
            if tape.captions[i] and text > word:
                word, caption = float(text), tape.captions[i]
    check(source is not None and caption is not None)
    rgb, pcm, _ = tape.read(source)
    return (rgb[frame:frame+FPS].copy(), pcm[frame:frame+FPS].copy(), caption,
            dict(gallery_records=count, image_sound_cosine=av, caption_cosine=word))


def query(args, tape, arm, count):
    out = _private(args.out)
    check(not out.exists() and out.parent.is_dir() and _private(args.run) not in out.parents)
    history = visible(args.clip, args.start, args.horizon)
    pred, depth = arm.forecast(history)

    def encode(packets):
        return arm.model.target.packets(*arm.tensors(packets)).detach().cpu().numpy()

    rgb, pcm, caption, summary = retrieve(tape, count, args.horizon, pred, encode)
    summary.update(arm=args.arm, observed_packets=data.PAST, horizon_packets=args.horizon,
                   memory_depth=int(np.max(depth)), predictions=['image', 'sound', 'caption'],
                   preview='Retrieved training image and sound. Caption retrieved separately.')
    out.mkdir(mode=0o700)
    with (out/'prediction.npy').open('xb') as dst:
        np.save(dst, pred[0], allow_pickle=False)
    with (out/'image.ppm').open('xb') as dst:
        dst.write(b'P6\n32 32\n255\n' + rgb[0].tobytes())
    with (out/'frames.ppm').open('xb') as dst:
        dst.write(b'P6\n256 32\n255\n' + np.concatenate(rgb, axis=1).tobytes())
    with (out/'sound.wav').open('xb') as dst, wave.open(dst, 'wb') as wav:
        wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm.astype('<i2', copy=False).tobytes())
    with (out/'caption.txt').open('xb') as dst:
        dst.write(caption)
    with (out/'summary.json').open('x') as dst:
        json.dump(summary, dst, indent=2, allow_nan=False)


def restore(args, tape):
    if __package__:
        from . import growing, learner, train
    else:
        import growing, learner, train
    state, count = checkpoint(args, tape, lambda f: train.load(f, (train.FORMAT, train.GROWING_FORMAT)))
    if 'corrections' in state:
        check(args.arm == 'enhanced')
        arm = growing.GrowingArm(args.noise, 'cpu')
    else:
        arm = learner.Arm(args.arm == 'enhanced', args.noise, 'cpu')
    arm.load_state_dict(state)
    arm.model.eval()
    return arm, count


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('run', 'tape', 'index', 'captions', 'noise'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--arm', choices=ARMS, default='enhanced')
    p.add_argument('--clip', type=Path, required=True,
                   help='local audio/video file or folder with clip.rgb and clip.pcm')
    p.add_argument('--start', type=int, default=0, help='first visible packet, in eighths of a second')
    p.add_argument('--horizon', type=int, choices=data.HORIZONS, default=8,
                   help='packets after the last observation')
    p.add_argument('--out', type=Path, required=True, help='new private folder under runs/')
    args = p.parse_args()
    import torch
    torch.set_num_threads(1)
    tape = data.Tape(args.tape, args.index, args.captions)
    arm, count = restore(args, tape)
    with torch.no_grad():
        query(args, tape, arm, count)
    print('Private forecast and retrieved examples saved.')


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt):
        sys.exit('Query stopped. Check the private checkpoint, input clip and output folder.')
