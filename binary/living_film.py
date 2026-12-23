"""059. Render a silent 720p H.264 film from measured simulation frames only.

Optional dependencies are Pillow and an existing ffmpeg with libx264.
Check availability with --check. A missing encoder never triggers installation.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


W, H = 1280, 720
SIDE = 570
CENTER = SIDE//2
ANTIALIAS = 2
TORQUE = 5.
LIMIT = 6*1024*1024
BG = '#071719'
PANEL = '#10282B'
GRID = '#204044'
LINE = '#315457'
MINT = '#6FE4C6'
IVORY = '#F8F5DF'
MUTED = '#A0BDB9'
GOLD = '#FFC07D'
CORAL = '#FF917E'
BLUE = '#99C8FF'


def check():
    try:
        from PIL import Image, ImageDraw, ImageFont
        if not hasattr(Image, 'Resampling') or not hasattr(ImageDraw.ImageDraw, 'rounded_rectangle'):
            return dict(available=False, reason='Pillow lacks required rendering features')
        font(18, 'body')
        executable = shutil.which('ffmpeg')
        if not executable:
            return dict(available=False, reason='ffmpeg unavailable')
        encoders = subprocess.run([executable, '-hide_banner', '-encoders'], check=True,
                                  capture_output=True, text=True, timeout=15)
        if ' libx264 ' not in encoders.stdout:
            return dict(available=False, reason='ffmpeg lacks libx264')
        return dict(available=True, reason='Pillow and ffmpeg with libx264 available')
    except (ImportError, OSError, subprocess.SubprocessError, TypeError) as exc:
        return dict(available=False, reason='Unavailable rendering dependency, '+type(exc).__name__)


@lru_cache(maxsize=96)
def font(size, family='body'):
    from PIL import ImageFont
    name = dict(body='DejaVuSans.ttf', bold='DejaVuSans-Bold.ttf',
                mono='DejaVuSansMono.ttf', serif='DejaVuSerif.ttf')[family]
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=18, color=IVORY, family='body', align='l', width=None):
    value = str(value)
    face = font(size, family)
    while width and face.getlength(value) > width and size > 12:
        size -= 1
        face = font(size, family)
    if width and face.getlength(value) > width:
        while value and face.getlength(value+'…') > width:
            value = value[:-1]
        value += '…'
    draw.text((x, y), value, fill=color, font=face, anchor=align+'m')


def clock(seconds):
    ticks = round(seconds*100)
    return f'{ticks//6000:02d}:{ticks//100%60:02d}.{ticks%100:02d}'


def expand(value, shape, positive=False):
    raw = np.asarray(value, dtype=float)
    if raw.shape not in (shape, shape[1:]):
        raise ValueError('Inconsistent frame dimensions')
    out = np.broadcast_to(raw, shape)
    if not np.isfinite(out).all() or (positive and (out <= 0).any()):
        raise ValueError('Invalid measurement')
    return out


class Tape:
    def __init__(self, data):
        self.dt = float(data['dt'])
        if not .001 <= self.dt <= .1 or not data.get('segments'):
            raise ValueError('A positive time step and segments are required')
        self.title = data.get('title') or 'The living pendulum'
        self.segments, self.events, self.outcomes = [], [], []
        path, lengths, mass, torque = [], [], [], []
        start = 0
        for segment in data['segments']:
            q = np.asarray(segment['path'], dtype=float)
            if q.ndim != 2 or q.shape[1] < 2 or len(q) < 2 or not np.isfinite(q).all():
                raise ValueError('Each segment requires a finite angle path')
            n = len(q)
            rods = expand(segment['lengths'], (n, 2), True)
            load = expand(segment['mass'], (n,))
            u = np.asarray(segment['torque'], dtype=float)
            if (u.shape != (n-1,) or np.min(load) < 0 or
                    not np.isfinite(u).all() or np.max(abs(u)) > TORQUE+1.e-7):
                raise ValueError('Invalid payload or torque')
            if path:
                diff = path[-1][-1]-q[0, :2]
                if np.max(abs(np.arctan2(np.sin(diff), np.cos(diff)))) > 1.e-4:
                    raise ValueError('Adjacent phases must share a boundary pose')
            speed = float(segment.get('speed', 1.))
            if not .05 <= speed <= 100. or not segment['phase']:
                raise ValueError('Invalid phase or speed')
            end = start+n-1
            item = dict(start=start, end=end, speed=speed, phase=segment['phase'],
                        attempt=segment.get('attempt'), outcome=segment.get('outcome'),
                        note=segment.get('note') or '')
            self.segments.append(item)
            if item['outcome']:
                if item['outcome'] not in ('Settled', 'Missed'):
                    raise ValueError('Unknown trial outcome')
                self.outcomes.append(item)
            for event in segment.get('events', []):
                i = event['step']
                if type(i) is not int or not 0 <= i < n:
                    raise ValueError('Event outside the segment')
                self.events.append((start+i, event['kind'], event['label']))
            if path:
                path[-1] = path[-1][:-1]
                lengths[-1] = lengths[-1][:-1]
                mass[-1] = mass[-1][:-1]
            path.append(q[:, :2])
            lengths.append(rods)
            mass.append(load)
            torque.append(u)
            start = end
        self.events.sort(key=lambda e: e[0])
        self.path, self.lengths, self.mass, self.torque = map(np.concatenate, (path, lengths, mass, torque))
        self.total = len(self.torque)
        self.seconds = self.total*self.dt
        self.reach = self.lengths.sum(axis=1).max()
        # True lengths share one global pixel scale throughout the recording.
        angles = self.path.cumsum(axis=1)
        links = self.lengths[:, :, None]*np.stack((np.sin(angles), -np.cos(angles)), axis=-1)
        self.pose = CENTER+(CENTER-41)/self.reach*links.cumsum(axis=1)
        self.angle = np.rad2deg(np.arctan2(np.sin(angles), np.cos(angles)))
        self.radius = 7.+10.*np.sqrt(self.mass/max(.01, self.mass.max()))
        self.changes = [e for e in self.events if e[1] == 'change']
        self.detections = [e for e in self.events if e[1] == 'detect']

    def schedule(self, fps):
        """Sample original frames at declared speeds. Freeze briefly for every result."""
        first = self.segments[0]
        yield 'intro', 0, first, round(3.4*fps)
        for phase in self.segments:
            count = phase['end']-phase['start']
            frames = max(1, round(count*self.dt*fps/phase['speed']))
            for j in range(frames):
                yield 'run', phase['start']+j*count//frames, phase, 1
            if phase['outcome']:
                yield 'result', phase['end'], phase, fps
        yield 'end', self.total, self.segments[-1], round(3.6*fps)


def dot(draw, point, radius, fill, edge=None, width=1):
    x, y = point
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill, edge, width)


def static_rig():
    from PIL import Image, ImageDraw
    scale = ANTIALIAS
    m = CENTER*scale
    yy, xx = np.ogrid[-m:m, -m:m]
    field = np.maximum(0., 1.-(xx*xx+yy*yy)/(m*m))**2
    pixels = np.array([7, 23, 25])+field[..., None]*[9., 32., 32.]
    image = Image.fromarray(pixels.astype('uint8'))
    d = ImageDraw.Draw(image)
    for i in range(1, 5):
        dot(d, (m, m), i*61*scale, None, '#24464A' if i == 4 else '#17383B', scale)
    for j in range(72):
        theta = j*np.pi/36
        a = 247*scale
        b = a+(9 if j % 6 == 0 else 3)*scale
        si, co = math.sin(theta), math.cos(theta)
        d.line((m+a*si, m+a*co, m+b*si, m+b*co), '#517577' if j % 6 == 0 else GRID, scale)
    for j in range(-236, 236, 9):
        t = m+j*scale
        d.line((m, t, m, t+3*scale), '#416366', scale)
        d.line((t, m, t+3*scale, m), '#2A4C50', scale)
    return image


def rig(background, tape, i):
    from PIL import Image, ImageDraw
    image = background.copy()
    d = ImageDraw.Draw(image, 'RGBA')
    k = ANTIALIAS
    origin = (CENTER*k, CENTER*k)
    trail = tape.pose[max(0, i-round(1.12/tape.dt)):i+1, 1]*k
    arc = [tuple(v) for v in trail]
    for j in range(1, len(arc)):
        g = j/len(arc)
        d.line(arc[j-1:j+1], (94, 244, 205, round(30+165*g*g)), max(k, round(4*k*g)))
    elbow, tip = [tuple(p*k) for p in tape.pose[i]]
    radius = float(tape.radius[i])*k
    d.line([origin, elbow, tip], '#061619', 18*k)
    d.line([origin, elbow], IVORY, 10*k)
    d.line([elbow, tip], MINT, 8*k)
    dot(d, elbow, 11*k, '#0E282A', IVORY, 3*k)
    dot(d, elbow, 3*k, MINT)
    dot(d, tip, radius+4*k, (87, 239, 207, 42))
    dot(d, tip, radius, MINT, IVORY, 2*k)
    dot(d, tip, 3*k, '#1C6359')
    dot(d, origin, 19*k, BG, '#507679', 2*k)
    dot(d, origin, 13*k, '#264447', IVORY, 2*k)
    dot(d, origin, 4*k, IVORY)
    for step, kind, _ in reversed(tape.events):
        age = (i-step)*tape.dt
        if age > .55:
            break
        if age >= 0 and kind in ('change', 'detect', 'kick'):
            color = BLUE if kind == 'detect' else GOLD
            dot(d, tip, radius+(7+age*23)*k, None, color, 2*k)
            break
    return image.resize((SIDE, SIDE), Image.Resampling.BOX)


def frame_base(tape):
    from PIL import Image, ImageDraw
    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)
    for j, length in enumerate([10, 21, 30, 19, 26]):
        x = 42+j*6
        d.rounded_rectangle((x, 39-length/2, x+3, 39+length/2), 1.5, fill=MINT)
    text(d, 85, 39, 'CAUSAL SPECTRUM', 19, IVORY, 'bold')
    text(d, 328, 40, '/  059', 17, MINT, 'mono')
    text(d, 1238, 39, 'RECORDED SIMULATION', 16, MUTED, 'mono', 'r')
    d.line((40, 73, 1240, 73), GRID, 2)
    d.rounded_rectangle((756, 94, 1240, 627), radius=22, fill=PANEL, outline=GRID, width=2)
    return canvas


def overview(d, tape, i):
    """Progress along simulated time, including changes and all ended attempts."""
    x = lambda j: 43+round(1194*j/tape.total)
    y = 661
    d.rounded_rectangle((43, y, 1237, y+5), 2, fill=LINE)
    if i:
        d.rounded_rectangle((43, y, x(i), y+5), 2, fill=MINT)
    for seg in tape.segments[:-1]:
        u = x(seg['end'])
        d.line((u, y-2, u, y+7), BG, 2)
    for event, kind, _ in tape.events:
        if event <= i and kind in ('change', 'detect', 'kick'):
            u = x(event)
            d.line((u, y-9, u, y+9), GOLD if kind != 'detect' else BLUE, 3)
    finished = 0
    for trial in tape.outcomes:
        if trial['end'] <= i:
            dot(d, (x(trial['end']), y+2), 7, MINT if trial['outcome'] == 'Settled' else CORAL, BG, 2)
            finished += 1
    dot(d, (x(i), y+2), 6, IVORY)
    text(d, 43, 694, 'SIMULATED TIME', 15, MUTED, 'mono')
    text(d, 197, 694, clock(i*tape.dt)+' / '+clock(tape.seconds), 18, IVORY, 'mono')
    text(d, 1237, 694, f'{finished} of {len(tape.outcomes)} attempts complete', 17, MUTED, 'body', 'r')


def dashboard(d, tape, i, seg, mode):
    left, right = 785, 1210
    paused = mode == 'result'
    hi = MINT if not paused or seg['outcome'] == 'Settled' else CORAL
    name = seg['phase'] if not paused else seg['outcome']
    tag = 'BODY IN MOTION' if not seg['attempt'] else f"ATTEMPT {seg['attempt']}"
    text(d, left, 127, tag, 16, MUTED, 'mono')
    pace = seg['speed']
    rate = 'RESULT' if paused else f'{pace:g}× SPEED'
    text(d, right, 127, rate, 17, GOLD if pace != 1 else MINT, 'mono', 'r')
    text(d, left-1, 172, name, 37, hi, 'bold', width=424)
    d.line((left, 205, right, 205), LINE, 1)
    for x, key, value in [(left, 'ROD A', tape.lengths[i, 0]),
                          (left+145, 'ROD B', tape.lengths[i, 1]),
                          (left+282, 'TIP LOAD', tape.mass[i])]:
        text(d, x, 231, key, 15, MUTED, 'mono')
        text(d, x, 260, f'{value:.3f} '+('kg' if key == 'TIP LOAD' else 'm'),
             22, IVORY, 'mono', width=136)
    d.line((left, 290, right, 290), LINE)
    text(d, left, 319, 'SHOULDER TORQUE', 16, MUTED, 'mono')
    command = '—' if paused or i == tape.total else f'{tape.torque[i]:+.2f} N·m'
    text(d, right, 319, command, 23, MINT, 'mono', 'r')
    top, bottom = 347, 432
    y = lambda value: (top+bottom)/2-(bottom-top-11)*value/10.
    d.rounded_rectangle((left, top-2, right, bottom+2), 10, fill='#091F22')
    for val in (-5, 0, 5):
        d.line((left+9, y(val), right-10, y(val)), '#2C5455' if val == 0 else '#1A383D', 1)
    # Draw commands already applied in the past two simulated seconds.
    horizon = round(2/tape.dt)
    x = lambda j: right-10+(j-i)*(right-left-19)/horizon
    pts = []
    for j in range(max(i-horizon, 0), i):
        pts.extend([(x(j), y(tape.torque[j])), (x(j+1), y(tape.torque[j]))])
    if pts:
        d.line(pts, MINT, 2)
        dot(d, pts[-1], 3, IVORY)
    text(d, left, 454, 'Last 2 s', 15, MUTED)
    text(d, right, 454, 'Limits ±5 N·m', 15, MUTED, align='r')
    d.line((left, 478, right, 478), LINE)
    # Report the two observation channels independently, including false alarms.
    for y0, observations, title, ink in [(514, tape.changes, 'Hidden change', GOLD),
                                        (550, tape.detections, 'Model detection', BLUE)]:
        visible = [event for event in observations if event[0] <= i]
        shade = ink if visible else MUTED
        if observations is tape.changes:
            d.rectangle((left, y0-5, left+10, y0+5), fill=ink if visible else None, outline=shade)
        else:
            dot(d, (left+5, y0), 6, ink if visible else None, shade)
        text(d, left+23, y0, title, 19, shade)
        text(d, right, y0, clock(visible[-1][0]*tape.dt) if visible else '—', 19, shade, 'mono', 'r')
    recent = [event for event in tape.events if 0 <= (i-event[0])*tape.dt <= 1.25]
    if recent:
        _, kind, msg = recent[-1]
        text(d, left, 594, msg, 18, dict(change=GOLD, detect=BLUE, kick=GOLD).get(kind, MUTED),
             width=420)
    else:
        text(d, left, 594, seg['note'] or 'No recent event', 18, MUTED, width=420)


def bookend(d, tape, mode):
    left, right = 788, 1207
    if mode == 'intro':
        text(d, left, 146, 'ONE MOTOR   /   TWO RODS', 17, MINT, 'mono')
        text(d, left-2, 211, tape.title, 36, IVORY, 'serif', width=424)
        text(d, left, 270, 'One continuous simulation.', 23, IVORY, 'bold', width=420)
        text(d, left, 307, 'No resets. No demonstrations.', 22, IVORY, width=420)
        text(d, left, 362, 'Powered shoulder. Free elbow.', 21)
        d.line((left, 403, right, 403), LINE)
        text(d, left, 446, 'Watch for a hidden body change', 21, GOLD, width=420)
        text(d, left, 480, 'and the model’s response.', 21, BLUE)
        text(d, left, 549, 'Speed shows simulated seconds', 19, MUTED)
        text(d, left, 579, 'per second of playback.', 19, MUTED)
    else:
        text(d, left, 146, 'END OF RUN', 18, MINT, 'mono')
        count = sum(e['outcome'] == 'Settled' for e in tape.outcomes)
        text(d, left, 202, f'{count} of {len(tape.outcomes)} settled', 39, IVORY, 'serif', width=427)
        d.line((left, 249, right, 249), LINE)
        for j, trial in enumerate(tape.outcomes):
            y = 285+j*min(58, 258/max(1, len(tape.outcomes)))
            ink = MINT if trial['outcome'] == 'Settled' else CORAL
            text(d, left, y, 'Trial '+str(trial.get('attempt') or j+1), 19, IVORY)
            text(d, left+120, y, clock(trial['end']*tape.dt), 17, MUTED, 'mono')
            text(d, right, y, trial['outcome'], 21, ink, 'bold', 'r')
        d.line((left, 541, right, 541), LINE)
        text(d, left, 583, 'Simulated duration', 18, MUTED)
        text(d, right, 583, clock(tape.seconds), 22, IVORY, 'mono', 'r')


class Film:
    def __init__(self, tape):
        self.tape = tape
        self.background = static_rig()
        self.canvas = frame_base(tape)

    def frame(self, mode, i, seg):
        from PIL import ImageDraw
        tape = self.tape
        image = self.canvas.copy()
        image.paste(rig(self.background, tape, i), (102, 79))
        d = ImageDraw.Draw(image)
        if mode in ('intro', 'end'):
            bookend(d, tape, mode)
        else:
            dashboard(d, tape, i, seg, mode)
        text(d, 43, 115, 'ANGLE FROM UPRIGHT', 15, MUTED, 'mono')
        for j, name in enumerate(('A', 'B')):
            ink = (IVORY, MINT)[j]
            text(d, 43, 145+j*30, name, 18, ink, 'bold')
            text(d, 71, 145+j*30, f'{tape.angle[i,j]:+.1f}°', 19, ink, 'mono')
        text(d, 43, 595, 'TIP TRAIL', 15, MUTED, 'mono')
        text(d, 43, 618, '1.12 s', 18, MINT, 'mono')
        if mode == 'result':
            text(d, 701, 614, 'HELD FRAME', 16, MUTED, 'mono', 'r')
        overview(d, tape, i)
        return image


def encode(tape, out, fps=25, compact=False):
    if fps not in (25, 50) or out.suffix.lower() != '.mp4' or out.exists():
        raise ValueError('Select an unused MP4 path and 25 or 50 fps')
    status = check()
    if not status['available']:
        raise RuntimeError(status['reason'])
    out.parent.mkdir(parents=True, exist_ok=True)
    film = Film(tape)
    schedule = list(tape.schedule(fps))
    count = sum(t for _, _, _, t in schedule)
    duration = count/fps
    with tempfile.TemporaryDirectory(prefix='film-', dir=out.parent) as scratch:
        target = Path(scratch)/'output.mp4'
        args = [shutil.which('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-filter_threads', '1', '-threads', '1', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{W}x{H}',
                '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', '-threads', '4', '-preset', 'veryfast',
                '-crf', '22' if compact else '17', '-movflags', '+faststart']
        if compact:
            rate = int(LIMIT*8*.9/(duration+1))
            args += ['-maxrate', str(rate), '-bufsize', str(rate)]
        with subprocess.Popen([*args, str(target)], stdin=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as worker:
            try:
                for mode, i, seg, repeats in schedule:
                    frame = film.frame(mode, i, seg).tobytes()
                    for _ in range(repeats):
                        worker.stdin.write(frame)
                worker.stdin.close()
                if worker.wait(timeout=90):
                    raise RuntimeError('ffmpeg encoder exited unsuccessfully')
            except BaseException:
                worker.kill()
                worker.wait()
                raise
        size = target.stat().st_size
        if not 0 < size or (compact and size > LIMIT):
            raise RuntimeError('Movie failed the output size check')
        with out.open('xb') as f, target.open('rb') as data:
            shutil.copyfileobj(data, f)
    return dict(frames=count, fps=fps, seconds=duration, simulated_seconds=tape.seconds,
                attempts=len(tape.outcomes), bytes=size, compact=compact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--tape', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--fps', type=int, choices=(25, 50), default=25)
    parser.add_argument('--compact', action='store_true')
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check()))
        return 0
    if not args.tape or not args.out:
        parser.error('--tape and --out are required to render')
    try:
        data = json.loads(args.tape.read_text(encoding='utf-8'))
        result = encode(Tape(data), args.out, args.fps, args.compact)
    except Exception as exc:
        # Keep the status safe for a public report without exposing local paths.
        err = str(exc) if type(exc) in (ValueError, RuntimeError) else 'Rendering failed'
        print(json.dumps(dict(status='failed', error=type(exc).__name__, reason=err)), file=sys.stderr)
        return 1
    print(json.dumps(dict(status='complete', **result)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
