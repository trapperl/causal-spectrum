"""Build one offline page that replays games with the player's own words."""

import argparse
import json
from pathlib import Path
from random import Random

import lessons
from words import Words
from words_study import knight_scale

ORDER = ("feeling", "doing", "reply", "next", "other")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--player", type=Path, required=True)
    p.add_argument("--games", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    words, rng, right, total = Words.from_dict(json.loads(a.words.read_text())), Random(7), 0, 0
    scale, games = knight_scale(a.player), []
    for path in a.games:
        g = json.loads(path.read_text())
        for ply in g["plies"]:
            note = ply.pop("note")
            if note:
                ply["say"] = []
                for f in sorted(lessons.chess(note, scale), key=lambda f: ORDER.index(f["kind"])):
                    text = words.say(f, rng)
                    good = text in lessons.phrases(f)
                    right, total = right+good, total+1
                    ply["say"].append([f["kind"], text, good])
        games.append(g)
    print("sentences exactly right", right, "of", total)
    html = Path(__file__).with_name("chess_page.html").read_text()
    a.out.write_text(html.replace("/*GAMES*/[]", json.dumps(games, separators=(",", ":")).replace("<", "\\u003c")))


if __name__ == "__main__":
    main()
