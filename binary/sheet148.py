"""Visual comparison of the preselected generated drawings for experiment 148."""

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from binary.strokes146 import ANIMALS


def render(path, originals, redraws):
    """Draw a 10 by 9 sheet of generated samples with changed dots highlighted."""
    originals, redraws = map(np.asarray, (originals, redraws))
    for data, shape in ((originals, (10, 28, 28)), (redraws, (10, 8, 28, 28))):
        if (data.shape != shape or data.dtype.kind not in "biu"
                or np.any((data < 0) | (data > 1))):
            raise ValueError(f"Expected binary drawings of shape {shape}")

    ink, muted, accent = "#1D2C40", "#46596E", "#116762"
    removed, added = "#CF4B11", "#007CC4"
    left, pitch, top, height = 140, 128, 204, 146
    paper = Image.new("RGB", (1320, top + height*len(ANIMALS) + 28), "white")
    pen = ImageDraw.Draw(paper)
    small, regular, label, title = [ImageFont.load_default(s) for s in (16, 18, 21, 35)]
    pen.text((28, 17), "EXPERIMENT 148   /   DRAWING MEMORY", accent, small)
    pen.text((27, 41), "What changes when one training sketch is replaced?", ink, title)
    pen.text((28, 89), "Attempt 1 and replacement 1 are fixed for every animal. All images are generated, "
             "including the original. No examples were handpicked.", muted, regular)
    for x, color, text in [(28, ink, "Original or unchanged"), (265, removed, "Removed ink"),
                           (431, added, "Added ink")]:
        pen.rectangle((x, 129, x+14, 143), color)
        pen.text((x+23, 136), text, ink, regular, anchor="lm")
    pen.text((1292, 136), "Each column replaces one slot. Numbers count changed dots.",
             muted, regular, anchor="rm")

    pen.rectangle((28, top-42, 1291, top-1), ink)
    pen.rectangle((left, top-42, left+pitch-1, top-1), accent)
    pen.text((38, top-21), "Animal", "white", regular, anchor="lm")
    for j in range(9):
        pen.text((left+pitch*j+pitch//2, top-21), f"Slot {j}" if j else "Original",
                 "white", regular, anchor="mm")

    # A two-bit index records the original and redrawn ink at the same dot.
    for i, name in enumerate(ANIMALS):
        y = top + i*height
        bg = "#F5F7FA" if i % 2 else "#FFFFFF"
        pen.rectangle((28, y, 1291, y+height-1), bg)
        pen.text((38, y+64), name.capitalize(), ink, label, anchor="lm")
        base = originals[i].astype(np.uint8)
        for j, image in enumerate((base, *redraws[i])):
            x = left + j*pitch
            tint = bg if j else "#E8F4F1"
            if j == 0:
                pen.rectangle((x, y, x+pitch-1, y+height-1), tint)
            palette = np.array([ImageColor.getrgb(c) for c in (tint, added, removed, ink)], np.uint8)
            codes = 2*base + image
            tile = Image.fromarray(palette[codes])
            paper.paste(tile.resize((112, 112), Image.Resampling.NEAREST), (x+8, y+7))
            changed = int(np.count_nonzero(base != image))
            pen.text((x+pitch//2, y+131), str(changed), muted if j else accent,
                     regular, anchor="mm")
    paper.save(path, format="PNG", optimize=True)
