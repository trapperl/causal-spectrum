"""Display set 1's first two generated drawings beside recognition totals."""

from numbers import Integral

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from binary.strokes146 import ANIMALS


METHODS = ("full", "fast", "random", "ink", "shuffled", "map")
LABELS = ("Full 128", "Fast only", "Fixed eight", "Ink by band", "Shuffled map", "Fast + map")


def render(path, drawings, scores, attempts):
    """Write a PNG. Each header shows recognized / attempted across all sets."""
    x = np.asarray(drawings)
    if (x.shape != (len(ANIMALS), len(METHODS), 2, 28, 28)
            or x.dtype != np.uint8 or np.any(x > 1)):
        raise ValueError("Expected binary uint8 drawings shaped (10, 6, 2, 28, 28)")
    if not isinstance(attempts, Integral) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("Expected a positive attempt count per method")
    if (not isinstance(scores, dict) or set(scores) != set(METHODS)
            or any(not isinstance(n, Integral) or isinstance(n, bool) or not 0 <= n <= attempts
                   for n in scores.values())):
        raise ValueError("Expected one valid recognition count per method")

    ink, slate, teal = "#193048", "#43596C", "#00685D"
    top, height = 260, 128
    paper = Image.new("RGB", (1678, top + height*len(ANIMALS) + 28), "white")
    pen = ImageDraw.Draw(paper)
    small, body, label, heading, title = [ImageFont.load_default(s) for s in (16, 19, 21, 24, 35)]
    pen.text((28, 17), "Experiment 150 · Drawing with fast and slow memory", ink, title)
    pen.text((28, 68), "Full 128 uses all 128 training sketches with a total weight of 128. "
             "Fast only uses a total weight of 8.", teal, label)
    pen.text((28, 96), "The fast model updates after each dot. The slow map updates once every four rows.",
             slate, body)
    pen.text((28, 124), "Each pair shows the first two drawings from set 1. Scores count recognized "
             "drawings across all sets.", slate, body)

    pen.text((34, 194), "Animal", ink, label, anchor="lm")
    for j, (key, name) in enumerate(zip(METHODS, LABELS, strict=True)):
        left = 148 + j*252
        pen.rectangle((left, 160, left+241, 227), ink)
        pen.text((left+121, 181), name, "white", heading, anchor="mm")
        pen.text((left+121, 210), f"{scores[key]:,} / {attempts:,}", "#A9EEE1", label, anchor="mm")
        for k in range(2):
            pen.text((left+62+k*118, 243), f"Attempt {k+1}", teal, small, anchor="mm")

    for i, animal in enumerate(ANIMALS):
        y = top + height*i
        pen.rectangle((28, y, 1649, y+height-1), "#F0F4F7" if i % 2 == 0 else "#F7F9FB")
        pen.text((34, y+height//2), animal.capitalize(), ink, label, anchor="lm")
        for j, pair in enumerate(x[i]):
            left = 148 + j*252
            if j:
                pen.line((left-5, y, left-5, y+height-1), fill="#C9D5DC", width=2)
            for k, image in enumerate(pair):
                tile = Image.fromarray(255*(1-image)).resize((112, 112), Image.Resampling.NEAREST)
                paper.paste(tile, (left+6+k*118, y+8))
    paper.save(path, format="PNG", optimize=True)
