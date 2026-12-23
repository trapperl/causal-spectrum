"""Render all eight first swings and paired ablations from the 060 export, with no replay."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from glide_verify import _read
from living_film import (BG, CORAL, GOLD, GRID, IVORY, LINE, MINT, MUTED, PANEL,
                         W, H, check, dot, text)
from scaling_audit import unpack, validate_model


FPS = 50
WIDTH = 430
SIDE = WIDTH//2
COLORS = (MINT, GOLD)
CENTERS = (332, 948)
GROUP = ('Inside the training range', 'Both rods longer', 'Both rods shorter',
         'Long upper rod, short lower rod', 'Short upper rod, long lower rod')
METHODS = ('learned', 'fixed_term')


def backdrop():
    from PIL import Image, ImageDraw
    page = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(page)
    for j, h in enumerate([9, 18, 27, 16, 22]):
        draw.rounded_rectangle((44+j*6, 36-h//2, 47+j*6, 36+h//2), 2, MINT)
    text(draw, 86, 36, 'CAUSAL SPECTRUM', 19, IVORY, 'bold')
    text(draw, 310, 36, '/   060', 18, MINT, 'mono')
    text(draw, 1236, 36, 'FIRST SWINGS    /    RECORDED SIMULATION', 17, MUTED, 'mono', 'r')
    draw.line((44, 68, 1236, 68), LINE, 2)
    return page


def dial():
    from PIL import Image, ImageDraw
    m = WIDTH
    y, x = np.ogrid[-m:m, -m:m]
    light = np.maximum(0., 1.-(x*x+y*y)/m**2)**2
    canvas = Image.fromarray((np.array([7, 23, 25])+light[..., None]*[9, 33, 33]).astype('uint8'))
    d = ImageDraw.Draw(canvas)
    for radius in range(100, 401, 100):
        dot(d, (m, m), radius, None, GRID if radius == 400 else '#17383B', 2)
    for j in range(60):
        t = j*np.pi/30
        dx, dy = np.cos(t), np.sin(t)
        end = 423 if j % 5 == 0 else 413
        d.line((m+404*dx, m+404*dy, m+end*dx, m+end*dy), LINE, 3)
    for t in range(40, 825, 15):
        d.line((m, t, m, t+6), LINE, 2)
    return canvas


class Comparison:
    def __init__(self, model):
        validate_model(model)
        self.base = backdrop()
        self.grid = dial()
        self.scores = model['evidence']['settled']
        self.lengths = np.asarray(model['evidence']['targets'])
        self.poses, self.commands = {}, {}
        # The same metres-to-pixels ratio is used on both sides and in all trials.
        scale = 384/self.lengths.sum(1).max()
        for k, bank in enumerate(model['flight']['tapes']):
            for j, tape in enumerate(bank):
                q, u = unpack(tape)
                phi = np.cumsum(q, axis=1)
                unit = np.stack((np.sin(phi), -np.cos(phi)), axis=-1)
                self.poses[j, k] = WIDTH+scale*(unit*self.lengths[j, :, None]).cumsum(1)
                self.commands[j, k] = u

    def rig(self, j, k, i):
        from PIL import Image, ImageColor, ImageDraw
        face = self.grid.copy()
        d = ImageDraw.Draw(face, 'RGBA')
        color = COLORS[k]
        rgb = ImageColor.getrgb(color)
        history = self.poses[j, k]
        end = history[max(0, i-42):i+1, 1].tolist()
        for l in range(1, len(end)):
            d.line([tuple(end[l-1]), tuple(end[l])], (*rgb, 20+160*l//len(end)), 5)
        origin = (WIDTH, WIDTH)
        elbow, tip = map(tuple, history[i])
        d.line([origin, elbow, tip], BG, 34)
        d.line([origin, elbow], IVORY, 17)
        d.line([elbow, tip], color, 15)
        dot(d, elbow, 18, BG, IVORY, 5)
        dot(d, elbow, 5, color)
        dot(d, tip, 38, (*rgb, 38))
        dot(d, tip, 29, color, IVORY, 4)
        dot(d, tip, 6, BG)
        dot(d, origin, 34, BG, LINE, 4)
        dot(d, origin, 21, PANEL, IVORY, 4)
        dot(d, origin, 6, IVORY)
        return face.resize((WIDTH, WIDTH), Image.Resampling.BOX)

    def trial(self, j):
        from PIL import ImageDraw
        base = self.base.copy()
        d = ImageDraw.Draw(base)
        group = GROUP[j//2 if j < 6 else j-3]
        text(d, 44, 107, f'{j+1:02d} / 08', 21, MINT, 'mono')
        text(d, 170, 107, group, 26, IVORY, 'bold')
        a, b = self.lengths[j]
        text(d, 1236, 107, f'UPPER  {a:.3f} m     LOWER  {b:.3f} m', 19, MUTED, 'mono', 'r')
        d.line((640, 152, 640, 630), GRID, 2)
        for k, x in enumerate(CENTERS):
            title = ('Learned scaling', 'Torque coefficient fixed')[k]
            text(d, x, 164, title, 25, COLORS[k], 'bold', 'm')
        return base

    def frame(self, base, j, i):
        from PIL import ImageDraw
        page = base.copy()
        d = ImageDraw.Draw(page)
        result = i == 260
        for k, x in enumerate(CENTERS):
            color = COLORS[k]
            page.paste(self.rig(j, k, i), (x-SIDE, 181))
            if result:
                ok = self.scores[METHODS[k]][j]
                text(d, x, 625, 'Settled' if ok else 'Missed', 25, MINT if ok else CORAL, 'bold', 'm')
            else:
                u = self.commands[j, k][i]
                text(d, x-198, 624, 'MOTOR', 16, MUTED, 'mono')
                d.line((x-105, 624, x+63, 624), GRID, 8)
                d.line((x-21, 624, x-21+u*16.8, 624), color, 8)
                d.line((x-21, 614, x-21, 634), IVORY, 2)
                text(d, x+198, 624, f'{u:+.2f} N·m', 17, IVORY, 'mono', 'r')
        phase = 'RESULT' if result else 'SWING UP' if i < 160 else 'HOLD'
        text(d, 44, 680, phase, 17, IVORY, 'mono')
        text(d, 1236, 680, f'{i/FPS:.2f} / 5.20 s', 17, IVORY, 'mono', 'r')
        d.line((167, 680, 1055, 680), GRID, 5)
        d.line((167, 680, 167+888*i/260, 680), MINT, 5)
        split = 167+888*160/260
        d.line((split, 671, split, 689), IVORY, 2)
        return page

    def card(self, end=False):
        from PIL import ImageDraw
        page = self.base.copy()
        d = ImageDraw.Draw(page)
        text(d, 640, 154, 'ONE FAMILY    /    EIGHT NEW BODIES', 20, MINT, 'mono', 'm')
        title = 'First attempts that held upright' if end else 'Can it balance on the first try?'
        text(d, 640, 225, title, 46, IVORY, 'serif', 'm')
        for k, x in enumerate(CENTERS):
            d.rounded_rectangle((x-278, 305, x+278, 505), 22, PANEL, LINE, 2)
            text(d, x, 358, ('Learned scaling', 'Torque coefficient fixed')[k], 28, COLORS[k], 'bold', 'm')
            if end:
                bits = self.scores[METHODS[k]]
                text(d, x, 419, f'{sum(bits)} of 8', 35, IVORY, 'serif', 'm')
                for j, ok in enumerate(bits):
                    dot(d, (x-112+32*j, 470), 9, MINT if ok else CORAL)
            else:
                lines = [('The model predicts an equation', 'for the new rod lengths.'),
                         ('The same model keeps one term', 'at its reference value.')][k]
                for l, line in enumerate(lines):
                    text(d, x, 420+l*33, line, 22, IVORY, 'body', 'm')
        line = ('Each pair used the same initial state and sensor noise.' if end else
                'The model learned from 17 other bodies. It gets the new lengths before launch.')
        text(d, 640, 580, line, 23, IVORY, 'body', 'm')
        note = 'First family of 16    /    All eight trials shown' if end else 'One motor    /    No practice swings    /    Real-time playback'
        text(d, 640, 640, note, 18, MUTED, 'mono', 'm')
        return page

    def frames(self):
        yield self.card(), 5*FPS
        for j in range(8):
            base = self.trial(j)
            for i in range(260):
                yield self.frame(base, j, i), 1
            yield self.frame(base, j, 260), FPS
        yield self.card(True), 4*FPS


def encode(model, output):
    status = check()
    if not status['available']:
        raise RuntimeError(status['reason'])
    if output.suffix.lower() != '.mp4' or output.exists():
        raise ValueError('Use a new MP4 output path')
    movie = Comparison(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)/'film.mp4'
        command = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-filter_threads', '1',
                   '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                   '-preset', 'veryfast', '-threads', '4', '-crf', '17', '-movflags', '+faststart',
                   str(temp)]
        frames = 0
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for page, hold in movie.frames():
                buf = page.tobytes()
                for _ in range(hold):
                    encoder.stdin.write(buf)
                frames += hold
            encoder.stdin.close()
            if encoder.wait(timeout=90):
                raise RuntimeError('Encoding failed')
        with temp.open('rb') as f, output.open('xb') as out:
            shutil.copyfileobj(f, out)
    print(frames, 'frames,', frames/FPS, 'seconds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    encode(_read(args.model), args.out)
