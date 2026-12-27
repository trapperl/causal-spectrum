"""Letter pictures drawn from the fonts on this computer, split by font family.

  letters_data.py OUT.npz [MORE_FONT_FOLDERS...]

Scores depend on which fonts are installed. No font or picture is published.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHAPES = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
SKIP = ("wingding", "webding", "symbol", "marlett", "mdl2", "emoji", "icons", "holomdl", "math", "barcode",
        "assets", "fluent", "outlook", "extra", "ornament", "dingbat", "noto sans mono cjk")


def picture(font, ch, angle=0., shear=0., stretch=1.):
    im = Image.new("L", (160, 160))
    ImageDraw.Draw(im).text((80, 80), ch, fill=255, font=font, anchor="mm")
    if angle or shear:
        im = im.transform(im.size, Image.AFFINE, (1, shear, -80*shear, 0, 1, 0), Image.BILINEAR).rotate(angle, Image.BILINEAR)
    box = im.getbbox()
    if not box:
        return None
    im = im.crop(box)
    w, h = im.width*stretch, im.height
    s = 22/max(w, h)
    im = im.resize((max(1, round(w*s)), max(1, round(h*s))), Image.LANCZOS)
    out = Image.new("L", (28, 28))
    out.paste(im, ((28-im.width)//2, (28-im.height)//2))
    return np.asarray(out) >= 110


def fonts():
    paths = subprocess.run(["fc-list", "--format=%{file}\n"], capture_output=True, text=True).stdout.split("\n")
    paths = {Path(p) for p in paths if p} | {p for d in sys.argv[2:] for p in Path(d).glob("*")}
    for p in sorted(paths, key=str):
        if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
            continue
        try:
            f = ImageFont.truetype(str(p), 90)
            name = f.getname()[0] or ""
            if any(s in name.lower() for s in SKIP):
                continue
            pics = [picture(f, c) for c in SHAPES]
        except Exception:
            continue
        # A font without these letters draws the same empty box for all of them
        if any(x is None for x in pics) or len({x.tobytes() for x in pics}) < 35:
            continue
        yield name, f, np.stack(pics)


def main():
    rng, seen = np.random.default_rng(1), set()
    data = {k: ([], []) for k in ("train", "dev", "test")}
    names = {k: set() for k in data}
    for name, f, plain in fonts():
        if plain.tobytes() in seen:
            continue
        seen.add(plain.tobytes())
        family = name.lower().split()[0]                       # whole families stay together
        h = int(hashlib.sha256(family.encode()).hexdigest(), 16) % 10
        part = "test" if h < 2 else "dev" if h == 2 else "train"
        names[part].add(family)
        data[part][0].append(plain); data[part][1].append(np.arange(52))
        if part == "train":
            for _ in range(8):
                a, s, t = rng.uniform(-8, 8), rng.uniform(-.2, .2), rng.uniform(.85, 1.18)
                data[part][0].append(np.stack([picture(f, c, a, s, t) for c in SHAPES])); data[part][1].append(np.arange(52))
    out = {}
    for k, (x, y) in data.items():
        out[k+"_x"], out[k+"_y"] = np.concatenate(x), np.concatenate(y)
        print(k, out[k+"_x"].shape, len(names[k]), "families", sorted(names[k])[:12])
    np.savez_compressed(sys.argv[1], **out)


if __name__ == "__main__":
    main()
