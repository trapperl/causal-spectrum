"""Put separately trained skills in one file and prove nothing changed.

Each skill keeps its own memory, chosen by what the senses deliver: a board
or a picture with sound. The word memory is shared by all of them.
"""

import argparse
import hashlib
import json
from pathlib import Path


def pack(chess, doom, words):
    values = {k: int(v) for k, v in (r.split() for r in chess.read_text().splitlines())}
    skills = dict(chess=dict(sense="board", values=values),
                  doom=dict(sense="picture and sound", **json.loads(doom.read_text())))
    return dict(format="spectrum-one", skills=skills, words=json.loads(words.read_text()))


def unpack(model, out):
    """Write each skill back in the form its own player loads."""
    out.mkdir(parents=True, exist_ok=True)
    s = model["skills"]
    (out/"chess.txt").write_text("".join(f"{k} {v}\n" for k, v in s["chess"]["values"].items()))
    (out/"doom.json").write_text(json.dumps({k: v for k, v in s["doom"].items() if k != "sense"}))
    (out/"words.json").write_text(json.dumps(model["words"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chess", "doom", "words", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(pack(a.chess, a.doom, a.words)))
    model = json.loads(a.out.read_text())
    unpack(model, a.out.with_suffix(""))
    print(a.out.stat().st_size, "bytes", hashlib.sha256(a.out.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
