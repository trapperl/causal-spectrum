"""Render continuous 059 tapes to Motion PNG AVI using only NumPy and stdlib."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import struct
import tempfile
import textwrap
import zlib

import numpy as np

import living_film as film


W, H, FPS = 768, 432, 25
BG, PANEL, GRID, AXIS, DIM, TEXT, BASE, TIP, RED, INK, TRAIL, MINT = range(12)
COLORS = bytes.fromhex('080f1d 0e1928 142438 20354a 91a9c2 f1f7ff '
                       '4ddcd4 ffb965 ff806e 071323 715e4b b9fff1')


def chunk(name, data):
    """One PNG chunk with a big-endian length and CRC."""
    return struct.pack('>I', len(data))+name+data+struct.pack('>I', zlib.crc32(name+data))


def png(image):
    if image.shape != (H, W) or image.dtype != np.uint8:
        raise ValueError('Expected one 8-bit indexed frame')
    rows = np.empty((H, W+1), np.uint8)
    rows[:, 0], rows[:, 1:] = 0, image
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>2I5B', W, H, 8, 3, 0, 0, 0))
            +chunk(b'PLTE', COLORS)+chunk(b'IDAT', zlib.compress(rows, 2))+chunk(b'IEND', b''))


def riff(name, data):
    return name+struct.pack('<I', len(data))+data+b'\0'*(len(data) % 2)


def header(n, size):
    main = struct.pack('<14I', 1000000//FPS, size*FPS, 0, 16, n, 0, 1, size, W, H, 0, 0, 0, 0)
    stream = struct.pack('<4s4sIHH8I4h', b'vids', b'MPNG', 0, 0, 0, 0, 1, FPS, 0,
                         n, size, 0xffffffff, 0, 0, 0, W, H)
    bitmap = struct.pack('<IiiHH4sIiiII', 40, W, H, 1, 24, b'MPNG', W*H*3, 0, 0, 0, 0)
    tracks = riff(b'LIST', b'strl'+riff(b'strh', stream)+riff(b'strf', bitmap))
    return riff(b'LIST', b'hdrl'+riff(b'avih', main)+tracks)


def encode(frames, out):
    """Stream independently decodable frames and patch sizes after writing idx1."""
    index = bytearray()
    biggest = 0
    with Path(out).open('xb') as f:
        f.write(b'RIFF    AVI '+header(0, 0)+b'LIST    movi')
        origin = f.tell()-4
        last = None
        for image in frames:
            # The schedule repeats immutable frames for titles and results.
            if image is not last:
                data = png(image)
                last = image
            biggest = max(biggest, len(data))
            index.extend(struct.pack('<4sIII', b'00dc', 16, f.tell()-origin, len(data)))
            f.write(riff(b'00dc', data))
            if f.tell()+len(index) >= 2**31:
                raise ValueError('Tape is too large for a single AVI file')
        n = len(index)//16
        if n == 0:
            raise ValueError('No frames to render')
        length = f.tell()-origin
        f.write(riff(b'idx1', index))
        total = f.tell()
        f.seek(0)
        f.write(b'RIFF'+struct.pack('<I', total-8)+b'AVI '+header(n, biggest))
        f.write(b'LIST'+struct.pack('<I', length))
    return n


# Five-bit rows, top to bottom. Fixed-size glyphs need no host font packages.
FONT = {
    'A': '0e11111f111111', 'B': '1e11111e11111e', 'C': '0f10101010100f',
    'D': '1e11111111111e', 'E': '1f10101e10101f', 'F': '1f10101e101010',
    'G': '0f10101311110e', 'H': '1111111f111111', 'I': '0e04040404040e',
    'J': '0702020212120c', 'K': '11121418141211', 'L': '1010101010101f',
    'M': '111b1515111111', 'N': '11191513111111', 'O': '0e11111111110e',
    'P': '1e11111e101010', 'Q': '0e11111115120d', 'R': '1e11111e141211',
    'S': '0f10100e01011e', 'T': '1f040404040404', 'U': '1111111111110e',
    'V': '11111111110a04', 'W': '11111115151b11', 'X': '11110a040a1111',
    'Y': '11110a04040404', 'Z': '1f01020408101f', '0': '0e11131519110e',
    '1': '040c040404040e', '2': '0e11010204081f', '3': '1e01010e01011e',
    '4': '02060a121f0202', '5': '1f10101e01011e', '6': '0e10101e11110e',
    '7': '1f010204080808', '8': '0e11110e11110e', '9': '0e11110f01010e',
    '-': '0000001f000000', '+': '0004041f040400', '/': '01010204081010',
    '.': '00000000000c0c', ':': '000c0c000c0c00', ',': '00000000040408',
    ' ': '00000000000000', '?': '0e110102040004', "'": '04040800000000',
}
GLYPH = {c: np.unpackbits(np.frombuffer(bytes.fromhex(rows), np.uint8)).reshape(7, 8)[:, 3:]
         for c, rows in FONT.items()}


@lru_cache(maxsize=768)
def lettering(s, scale):
    mask = np.zeros((7, len(s)*6), bool)
    for j, c in enumerate(s):
        mask[:, 6*j:6*j+5] = GLYPH.get(c, GLYPH['?'])
    return mask.repeat(scale, axis=0).repeat(scale, axis=1)


LEFT, RIGHT = 459, 735


def label(image, y, s, color=TEXT, scale=2, right=False):
    """Right or left align labels inside the instrument panel."""
    limit = (RIGHT-LEFT)//(6*scale)
    s = str(s).upper().replace('×', 'X').replace('–', '-').replace('·', '/')
    if len(s) > limit:
        s = s[:limit-3]+'...'
    mask = lettering(s, scale)
    h, w = mask.shape
    x = RIGHT-w if right else LEFT
    image[y:y+h, x:x+w][mask] = color


def heading(image, y, title, color=TEXT, scale=3):
    for j, line in enumerate(textwrap.wrap(title, (RIGHT-LEFT)//(6*scale),
                                           max_lines=2, placeholder='...')):
        label(image, y+9*scale*j, line, color, scale)


def dot(image, pos, r, color):
    x, y = pos
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    image[y-r:y+r+1, x-r:x+r+1][xx*xx+yy*yy <= r*r] = color


def stroke(image, a, b, radius, color):
    """Rasterize a capsule around the segment between two hinge centers."""
    x, y = a
    dx, dy = b-a
    x0, y0 = np.minimum(a, b)-radius
    x1, y1 = np.maximum(a, b)+radius+1
    yy, xx = np.ogrid[y0-y:y1-y, x0-x:x1-x]
    t = np.clip((xx*dx+yy*dy)/max(1, dx*dx+dy*dy), 0., 1.)
    image[y0:y1, x0:x1][(xx-t*dx)**2+(yy-t*dy)**2 <= radius**2] = color


CENTER = np.array([216, 211])


def background():
    canvas = np.full((H, W), BG, np.uint8)
    canvas[14:405, 439:753] = PANEL
    yy, xx = np.ogrid[:H, :W]
    distance = np.hypot(xx-CENTER[0], yy-CENTER[1])
    for r in (45, 90, 135, 180):
        canvas[abs(distance-r) <= .65] = GRID if r < 180 else AXIS
    canvas[23:401:6, CENTER[0]] = DIM
    canvas[CENTER[1], 26:405:6] = DIM
    for i in range(60):
        angle = i*np.pi/30
        vector = np.array([np.sin(angle), np.cos(angle)])
        p, q = [CENTER+np.rint(r*vector).astype(int)
                for r in (183, 190 if i % 5 == 0 else 186)]
        stroke(canvas, p, q, 1, DIM if i % 5 == 0 else AXIS)
    label(canvas, 32, 'CAUSAL SPECTRUM / 059', BASE)
    canvas[58:60, LEFT:RIGHT] = AXIS
    canvas[417:421, 16:752] = AXIS
    return canvas


def rig(image, tape, pose, i):
    trail = pose[max(0, i-round(1.12/tape.dt)):i+1, 1]
    for j, (a, b) in enumerate(zip(trail, trail[1:])):
        stroke(image, a, b, 1 if j < len(trail)//2 else 2, TRAIL)
    elbow, tip = pose[i]
    for a, b, radius, color in ((CENTER, elbow, 4, BASE), (elbow, tip, 3, TEXT)):
        stroke(image, a, b, radius+2, BG)
        stroke(image, a, b, radius, color)
    r = int(round(tape.radius[i]*.8))
    for pos, layers in ((elbow, [(9, BASE), (6, PANEL), (2, TEXT)]),
                        (tip, [(r+2, INK), (r, TIP), (3, INK)]),
                        (CENTER, [(16, AXIS), (12, TEXT), (10, PANEL), (5, BASE)])):
        for radius, color in layers:
            dot(image, pos, radius, color)


def dashboard(image, tape, i, segment, mode):
    result = mode == 'result'
    heading(image, 71, segment['phase'])
    if len(segment['phase']) <= 15 and segment.get('note'):
        heading(image, 101, segment['note'], DIM, 2)
    if segment['attempt'] is not None:
        label(image, 146, f"TRIAL {segment['attempt']}", MINT)
    label(image, 146, 'PAUSED' if result else f"{segment['speed']:g}X", DIM, right=True)
    u = tape.torque[max(i-1, 0) if result else i]
    label(image, 176, 'TORQUE', DIM)
    label(image, 176, f'{u:+.2f} NM', TEXT, right=True)
    x = (LEFT+RIGHT)//2
    y = x+round((RIGHT-LEFT)*u/10)
    image[201:210, LEFT:RIGHT] = AXIS
    image[201:210, min(x, y):max(x, y)] = TIP if u < 0 else BASE
    image[197:214, x-1:x+1] = TEXT
    label(image, 232, 'RODS', DIM)
    a, b = tape.lengths[i]
    label(image, 232, f'{a:.2f} / {b:.2f} M', TEXT, right=True)
    label(image, 258, 'LOAD', DIM)
    label(image, 258, f'{tape.mass[i]:.2f} KG', TEXT, right=True)
    image[288:289, LEFT:RIGHT] = AXIS
    events = [e for e in tape.events if e[0] <= i]
    if len(events) >= 2:
        for row, (step, kind, msg) in enumerate(events[-2:]):
            caption = {'detect': 'ALARM', 'change': 'RODS CHANGED'}.get(kind, kind)
            label(image, 300+20*row, caption, BASE if kind == 'detect' else TIP)
            label(image, 300+20*row, f'{step*tape.dt:.2f} S', DIM, right=True)
    elif events:
        _, kind, msg = events[-1]
        heading(image, 302, msg, BASE if kind == 'detect' else TIP, 2)
    else:
        label(image, 302, 'NO EVENTS YET', DIM)
    ended = [s for s in tape.outcomes if s['end'] <= i]
    if ended:
        trial = ended[-1]
        color = MINT if trial['outcome'] == 'Settled' else RED
        label(image, 346, f"TRIAL {trial['attempt'] or len(ended)}  /  {trial['outcome']}", color)
    label(image, 375, 'SIM TIME', DIM)
    label(image, 375, f'{i*tape.dt:.2f} S', TEXT, right=True)


def bookend(image, tape, mode):
    if mode == 'intro':
        heading(image, 83, tape.title)
        label(image, 165, 'ONE MOTOR', BASE)
        label(image, 190, 'TWO LINKS', BASE)
        label(image, 215, 'NO RESETS', BASE)
        heading(image, 267, 'Follow the amber tip as the body changes.', TEXT, 2)
        label(image, 347, '6X SHOWS SIX SIMULATED', DIM)
        label(image, 371, 'SECONDS PER SECOND', DIM)
        return
    settled = sum(e['outcome'] == 'Settled' for e in tape.outcomes)
    heading(image, 83, 'END OF RUN')
    label(image, 132, f'{settled} OF {len(tape.outcomes)} SETTLED', MINT)
    for j, row in enumerate(tape.outcomes[-6:]):
        y = 178+26*j
        label(image, y, f"TRIAL {row['attempt'] or j+1}", DIM)
        label(image, y, row['outcome'], MINT if row['outcome'] == 'Settled' else RED, right=True)
    label(image, 366, 'SIM TIME', DIM)
    label(image, 366, f'{tape.seconds:.2f} S', TEXT, right=True)


def frames(tape):
    """Use the exact source samples and timing of the optional H.264 film."""
    canvas = background()
    pose = CENTER+np.rint((tape.pose-film.CENTER)*176/(film.CENTER-41)).astype(int)
    for mode, i, segment, count in tape.schedule(FPS):
        image = canvas.copy()
        rig(image, tape, pose, i)
        image[417:421, 16:16+round(736*i/tape.total)] = BASE
        if mode in ('intro', 'end'):
            bookend(image, tape, mode)
        else:
            dashboard(image, tape, i, segment, mode)
        for _ in range(count):
            yield image


def render(tape, out):
    if out.suffix.lower() != '.avi':
        raise ValueError('Choose an AVI filename')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        staged = Path(folder)/'movie.avi'
        count = encode(frames(tape), staged)
        with staged.open('rb') as src, out.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    return dict(status='complete', frames=count, fps=FPS, seconds=count/FPS,
                simulated_seconds=tape.seconds, attempts=len(tape.outcomes),
                bytes=out.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tape = film.Tape(json.loads(args.tape.read_text(encoding='utf-8')))
    print(json.dumps(render(tape, args.out)))


if __name__ == '__main__':
    main()
