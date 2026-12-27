"""Show the first three generated drawings for each animal and method."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from binary.strokes146 import ANIMALS


METHODS = ("Local", "Full coarse", "Coarse + exact")


def render(path, drawings, hits):
    """Save an unranked comparison. Header scores include every attempt."""
    x, correct = np.asarray(drawings), np.asarray(hits)
    if (x.ndim != 5 or x.shape[:2] != (len(ANIMALS), len(METHODS)) or x.shape[2] < 3
            or x.shape[3:] != (28, 28) or x.dtype != np.uint8 or np.any(x > 1)):
        raise ValueError("Expected binary uint8 drawings shaped (10, 3, n, 28, 28) with n >= 3")
    if correct.shape != x.shape[:3] or correct.dtype != np.bool_:
        raise ValueError("Every drawing needs a boolean recognition result")

    ink, slate, teal = "#193048", "#43596C", "#00685D"
    top, height = 212, 126
    paper = Image.new("RGB", (1320, top + height*len(ANIMALS) + 28), "white")
    pen = ImageDraw.Draw(paper)
    small, body, label, heading, title = [ImageFont.load_default(s) for s in (16, 19, 21, 24, 35)]
    pen.text((28, 17), "Experiment 149 · Drawing with patterns learned elsewhere", ink, title)
    pen.text((28, 68), "Every drawing starts on a blank page. The two context models also use stroke "
             "patterns from distant positions.", slate, body)
    pen.text((28, 96), "The first three attempts appear in order, with matched random thresholds across methods. "
             "Scores count recognized drawings across all attempts.", slate, body)

    pen.text((31, 154), "Animal", ink, label, anchor="lm")
    for j, method in enumerate(METHODS):
        left = 144 + 386*j
        pen.rectangle((left, 130, left+375, 178), ink)
        pen.text((left+14, 154), method, "white", heading, anchor="lm")
        outcomes = correct[:, j]
        pen.text((left+361, 154), f"{int(outcomes.sum())} / {outcomes.size}",
                 "#A9EEE1", label, anchor="rm")
        for k in range(3):
            pen.text((left+64+124*k, 195), f"Attempt {k+1}", teal, small, anchor="mm")

    for i, name in enumerate(ANIMALS):
        y = top + height*i
        pen.rectangle((28, y, 1291, y+height-1), "#F0F4F7" if i % 2 == 0 else "#F7F9FB")
        pen.text((34, y+height//2), name.capitalize(), ink, label, anchor="lm")
        for j in range(3):
            for k in range(3):
                tile = Image.fromarray(255*(1-x[i, j, k]))
                tile = tile.resize((112, 112), Image.Resampling.NEAREST)
                paper.paste(tile, (152+386*j+124*k, y+7))
            if j:
                xx = 139 + 386*j
                pen.line((xx, y, xx, y+height-1), fill="#C9D5DC", width=2)
    paper.save(path, format="PNG", optimize=True)
