"""CPU forecast for the first two seconds of a private 175 clip.

Optionally retrieve a one-second training example and, when available,
a separate caption. No gallery is decoded by default.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
import wave

import numpy as np

if __package__:
    from . import budget175, data, data175, guard, schedule175
    from .query import ARMS, _private, _unit
else:
    import budget175, data, data175, guard, schedule175
    from query import ARMS, _private, _unit


check = guard.check


def _trainer():
    # Delay Torch imports until the CLI has hidden CUDA.
    if __package__:
        from . import train175
    else:
        import train175
    return train175


def restore(args, tape, *, trainer=None):
    """Verify the inactive paired generation and load one arm without writes."""
    trainer = trainer or _trainer()
    folder = _private(args.run)
    ordinary = data.continuous.ordinary
    check(folder.is_dir() and folder.stat().st_mode & 0o077 == 0)
    with ordinary(folder/'lock') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest = folder/'current.json'
        check(0 < guard._ordinary(manifest) <= guard.MIB)
        state = json.loads(manifest.read_bytes())
        generation = state['generation']
        identity = state['identity']
        check(state['status'] in ('complete', 'paused', 'time_stop')
              and type(generation) is int and generation > 0
              and identity['slot_bytes'] == budget175.SLOT
              and identity['tape'] == tape.digest + ':' + guard._digest(args.noise))
        path = folder/f'model-{generation:06d}.pt'
        check(guard._digest(path, slot=budget175.SLOT) == state['digest'])
        with ordinary(path) as stream:
            obj = trainer.load(stream)
        check(obj['pin'] == identity['pin'] and obj['digest'] == tape.digest
              and obj['train_count'] == tape.train_count and type(obj['tiny']) is bool)
        meta = {key: obj[key] for key in ('pin', 'epoch', 'group', 'train_count',
                                          'captions_seen', 'tiny')}
        check(all(type(meta[k]) is int and meta[k] >= 0 for k in
                  ('epoch', 'group', 'train_count', 'captions_seen')))
        index = ARMS.index(args.arm)
        updates = state['cursor']['updates']
        check(len(updates) == len(obj['arms']) == 2 and updates[0] == updates[1] > 0)
        saved = obj['arms'][index]
        del obj
        arm = trainer.arm(index, args.noise, 'cpu', tiny=meta['tiny'])
        arm.load_state_dict(saved)
        check(arm.step == updates[index] and arm.enhanced == bool(index))
        arm.model.eval()
        meta['updates'] = arm.step
    return arm, meta


def retrieve(tape, meta, horizon, pred, encode):
    """Score one aligned packet per source in the most recent complete round."""
    check(meta['epoch'] > 0 and horizon in data175.HORIZONS)
    ids = np.asarray(schedule175.sources(meta['epoch'] - 1, tape.train_count))
    check(ids.ndim == 1 and ids.dtype.kind in 'iu' and 0 < len(ids) <= tape.train_count
          and len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < tape.train_count)
    probe = _unit(pred, 1)
    frame = data175.PAST - 1 + horizon
    best = word = -np.inf
    source = caption = None
    for first in range(0, len(ids), 16):
        group = ids[first:first + 16]
        packets = []
        for idx in group:
            rgb, pcm, text = tape.read(int(idx))
            check(len(rgb) == len(pcm) and len(rgb) >= frame + data175.FPS)
            packets.append((rgb[frame].copy(), pcm[frame].copy(), text))
            del rgb, pcm
        x, s, t = map(np.stack, zip(*packets))
        target = _unit(encode((data175._rgb(x), data175._pcm(s), t)), len(t))
        similarities = (target * probe).sum(axis=-1).clip(-1., 1.)
        for idx, (image, sound, text) in zip(group, similarities):
            score = float((image + sound) / 2)
            if score > best:
                best, source = score, int(idx)
            if meta['captions_seen'] and tape.captions[idx] and text > word:
                word, caption = float(text), tape.captions[idx]
    check(source is not None)
    rgb, pcm, _ = tape.read(source)
    selection = slice(frame, frame + data175.FPS)
    return (rgb[selection].copy(), pcm[selection].copy(), caption,
            dict(gallery_records=len(ids), image_sound_cosine=best,
                 caption_cosine=word if caption is not None else None))


def _preview(out, rgb, pcm, caption):
    side = data175.SIDE
    for name, pixels in (('image.ppm', rgb[0]), ('frames.ppm', np.concatenate(rgb, axis=1))):
        with (out/name).open('xb') as f:
            f.write(f'P6\n{pixels.shape[1]} {side}\n255\n'.encode('ascii'))
            f.write(pixels.tobytes())
    with (out/'sound.wav').open('xb') as dst, wave.open(dst, 'wb') as wav:
        wav.setparams((1, 2, data175.RATE, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm.astype('<i2', copy=False).tobytes())
    if caption is not None:
        with (out/'caption.txt').open('xb') as f:
            f.write(caption)


def query(args, tape, arm, meta):
    out = _private(args.out)
    check(not out.exists() and out.parent.is_dir() and _private(args.run) not in out.parents)
    check(not args.retrieve or meta['epoch'] > 0)
    visible = data175.visible(args.clip, args.horizon)
    pred, depth = arm.forecast(visible)
    pred = np.asarray(pred, np.float32).copy()
    check(pred.shape == (1, 3, 128) and np.isfinite(pred).all())
    caption_available = meta['captions_seen'] > 0
    if not caption_available:
        pred[:, 2] = 0
    summary = dict(arm=args.arm, completed_rounds=meta['epoch'], updates=meta['updates'],
                   observed_packets=data175.PAST, horizon_packets=args.horizon,
                   predictions=['image', 'sound', 'caption' if caption_available else 'unavailable'],
                   caption_available=caption_available, memory_depth=int(np.max(depth)),
                   retrieved=False, caption_retrieved=False)
    if args.retrieve:
        def encode(packets):
            return arm.model.target.packets(*arm.tensors(packets)).detach().cpu().numpy()

        rgb, pcm, caption, retrieval = retrieve(tape, meta, args.horizon, pred, encode)
        summary.update(retrieval, retrieved=True, caption_retrieved=caption is not None,
                       preview='Nearest training example. Caption ranked separately when available.')
    signals = None
    if hasattr(arm.model, 'forecast_signal'):
        # Observable forecasts do not involve a candidate pool.
        x, s, codes = arm.tensors((visible[0][:, -1], visible[1][:, -1], pred))
        image, sound = arm.model.forecast_signal(codes, x, s)
        grid = image.detach().cpu().numpy().reshape(3, 8, 8).transpose(1, 2, 0)
        db = 45.*(sound.detach().cpu().numpy().reshape(32)-1.)
        check(np.isfinite(grid).all() and np.isfinite(db).all())
        signals = np.rint((grid+1.)*127.5).astype(np.uint8), db
        summary.update(image_grid=[8, 8, 3], band_width_hz=250, bands=32,
                       signal_units='RGB bytes and dB relative to unit mean square')
    out.mkdir(mode=0o700)
    if signals is not None:
        with (out/'forecast.ppm').open('xb') as f:
            f.write(b'P6\n8 8\n255\n' + signals[0].tobytes())
        with (out/'forecast_db.npy').open('xb') as f:
            np.save(f, signals[1], allow_pickle=False)
    with (out/'prediction.npy').open('xb') as f:
        np.save(f, pred[0], allow_pickle=False)
    if args.retrieve:
        _preview(out, rgb, pcm, caption)
    with (out/'summary.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('run', 'noise', 'manifest', 'clip', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--model', choices=('175', '183'), default='175')
    parser.add_argument('--arm', choices=ARMS, default='enhanced')
    parser.add_argument('--archive', type=Path, help='same source ZIP as training')
    parser.add_argument('--project-root', type=Path, help='common local project root for read-only inputs')
    parser.add_argument('--horizon', type=int, choices=data175.HORIZONS, default=8)
    parser.add_argument('--retrieve', action='store_true',
                        help='search only the last completed round of training recordings')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    tape = data175.Tape(args.manifest, archive=args.archive, project_root=args.project_root)
    trainer = None
    if args.model == '183':
        if __package__:
            from . import train183 as trainer
        else:
            import train183 as trainer
        check(args.run.absolute() == guard.RUNS/'183-paired')
    arm, meta = restore(args, tape, trainer=trainer)
    with torch.no_grad():
        query(args, tape, arm, meta)
    print('Private', args.model, 'forecast saved.')


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt):
        sys.exit('Query stopped. Check the private paired checkpoint, approved inputs and output folder.')
