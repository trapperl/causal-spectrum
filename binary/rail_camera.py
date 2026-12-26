"""Simulated overhead camera. The learner receives only the final grayscale raster."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL = 24
SIDE = CELL * 8


@lru_cache(maxsize=1)
def _pieces():
    """Render at 3× resolution, with nine independent subpixel placements."""
    mask = np.empty((2, 13, 9, CELL, CELL), dtype=np.uint8)
    font = ImageFont.truetype('DejaVuSans.ttf', 68)
    symbols = ' ♟♞♝♜♛♚'
    for tone, base in enumerate((88, 182)):
        for piece in range(-6, 7):
            ink, edge = (240, 42) if piece > 0 else (23, 221)
            glyph = symbols[abs(piece)]
            l, t, r, b = font.getbbox(glyph)
            for offset in range(9):
                x = (3*CELL-l-r)//2 + (offset % 3) - 1
                y = (3*CELL-t-b)//2 + (offset // 3) - 1
                sprite = Image.new('L', (3*CELL, 3*CELL), base)
                draw = ImageDraw.Draw(sprite)
                draw.text((x+3, y+4), glyph, font=font, fill=base-32, stroke_width=3)
                draw.text((x, y), glyph, font=font, fill=ink,
                          stroke_width=2, stroke_fill=edge)
                mask[tone, piece+6, offset] = sprite.resize((CELL, CELL), Image.Resampling.BOX)
    return mask


@lru_cache(maxsize=1)
def _hand():
    """Silhouette of a partially closed hand reaching in from the lower edge."""
    alpha = Image.new('L', (SIDE, SIDE))
    d = ImageDraw.Draw(alpha)
    d.ellipse((53, 141, 139, 234), fill=255)
    for x, y, w in ((62, 119, 16), (81, 105, 18), (101, 62, 18), (121, 117, 16)):
        d.rounded_rectangle((x, y, x+w, 186), radius=w//2, fill=255)
    d.line((127, 182, 150, 147), width=18, fill=255)
    d.ellipse((142, 136, 159, 154), fill=255)
    op = np.asarray(alpha, dtype=np.int32)
    # Smooth edges. Cast a moving shadow just outside the silhouette.
    padded = np.pad(op, 2, mode='edge')
    depth = sum(padded[v:v+SIDE, u:u+SIDE] for v in range(5) for u in range(5)) // 25
    shade = np.roll(depth, (6, 5), axis=(0, 1)) // 8
    shade[:7] = 0
    y, x = np.indices((SIDE, SIDE))
    skin = 147 - abs(x-104)//3 + (y-130)//9
    return np.stack([depth, shade, skin], axis=0).astype(np.int16)


def _cover(frame, shift, direction):
    # All hand positions depend on camera randomness alone, never on the move.
    a, shadow, skin = np.roll(_hand(), shift, axis=2)
    if shift:
        wrapped = slice(0, shift) if shift > 0 else slice(shift, None)
        a[:, wrapped] = shadow[:, wrapped] = 0
    img = np.rot90(frame, direction)
    img[:] = ((img.astype(np.int32)-shadow)*(255-a) + skin.astype(np.int32)*a) // 255


def render(boards, seed, *, obstruct=False):
    """Return uint8 (N, 192, 192) images, top left a8. Input labels start at a1.

    'obstruct' is a scalar or N flags. The same seed produces the same illumination,
    jitter, blur and noise if only the occlusion flag or future positions change.
    """
    boards = np.asarray(boards)
    if boards.ndim != 2 or boards.shape[1] != 64 or boards.dtype.kind not in 'iu':
        raise ValueError('Expected N grids with 64 signed piece IDs')
    if np.any(boards < -6) or np.any(boards > 6):
        raise ValueError('Unknown piece')
    n = len(boards)
    blocked = np.broadcast_to(np.asarray(obstruct, dtype=bool), (n,))
    # Split streams to avoid changes to earlier frames when a batch is extended.
    rng, noise = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    settings = rng.integers(0, 32768, size=(n, 74), dtype=np.int16)
    output = np.empty((n, SIDE, SIDE), dtype=np.uint8)
    tone = (np.indices((8, 8)).sum(axis=0) + 1) & 1
    pieces = _pieces()
    axis = np.arange(SIDE, dtype=np.int16) - SIDE//2
    corners = (axis[:, None]**2 + axis**2) >> 10
    for first in range(0, n, 64):
        end = min(first + 64, n)
        params = settings[first:end]
        grid = boards[first:end].reshape(-1, 8, 8)[:, ::-1, :]
        offset = params[:, :64].reshape(-1, 8, 8) % 9
        arr = pieces[tone, grid+6, offset].transpose(0, 1, 3, 2, 4)
        frames = arr.reshape(-1, SIDE, SIDE).astype(np.int16)
        for i, p in enumerate(params[:, 64:]):
            if blocked[first+i]:
                _cover(frames[i], int(p[8] % 63) - 31, int(p[9] % 4))
            frames[i] = np.roll(frames[i], (int(p[0] % 3)-1, int(p[1] % 3)-1), axis=(0, 1))
            # Extend the cropped edge, rather than wrapping the opposite color.
            frames[i, 0, :] = frames[i, 1, :]
            frames[i, -1, :] = frames[i, -2, :]
            frames[i, :, 0] = frames[i, :, 1]
            frames[i, :, -1] = frames[i, :, -2]
        p = lambda k: params[:, k, None, None]
        # Cross-shaped blur kernel. Vary focus, light direction and exposure.
        padded = np.pad(frames, ((0, 0), (1, 1), (1, 1)), mode='edge')
        blur = (padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1] +
                padded[:, 1:-1, :-2] + padded[:, 1:-1, 2:])
        frames += ((blur-4*frames)*(p(66)%3 + 1)) >> 4
        frames += ((p(67)%29-14)*axis + (p(68)%29-14)*axis[:, None]) >> 7
        frames += p(69)%31 - 9 - corners
        # Grain and shot noise are independent of the pieces.
        frames += noise.integers(-7, 8, size=frames.shape, dtype=np.int16)
        output[first:end] = frames.clip(0, 255)
    return output
