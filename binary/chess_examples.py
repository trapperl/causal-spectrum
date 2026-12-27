"""Turn recorded Stockfish games into PGN and a sheet of explained moves.

  SAVE=games.json node binary/chess_stockfish.js ...     records games and thoughts
  chess_examples.py WORDS.json VALUES.txt GAMES.json... --out FOLDER

Scores and the expected line were written down before each move was played.
The sentences are made afterwards, from that record alone.
"""

import argparse
import json
from pathlib import Path

import lessons
from words import Words
from words_study import knight_scale

ORDER = ("feeling", "doing", "reply", "next", "other")
EXAMPLES, PLIES = 8, (20, 40, 60)          # fixed rule: first own move at or after these


def pgn(games):
    out = []
    for i, g in enumerate(games, 1):
        ours, fish = "Causal Spectrum self-play, look-ahead 4", "Stockfish 19, " + g["setting"].replace(":", " ")
        white, black = (ours, fish) if g["side"] == 1 else (fish, ours)
        result = {1: "1-0", -1: "0-1", 0: "1/2-1/2"}[g["winner"]]
        tags = dict(Event="Causal Spectrum against Stockfish", Site="?", Date="2026.12.26", Round=str(i), White=white,
                    Black=black, Result=result, Termination=g["reason"], OpeningNumber=str(g["k"]),
                    OpeningPlies=str(g["opening"]))
        text = " ".join((f"{j//2+1}. " if j % 2 == 0 else "")+s for j, s in enumerate(g["san"]))+" "+result
        lines, line = [], ""
        for w in text.split(" "):
            if len(line)+len(w) > 78:
                lines.append(line)
                line = ""
            line += (" " if line else "")+w
        out.append("\n".join(f'[{k} "{v}"]' for k, v in tags.items())+"\n\n"+"\n".join(lines+[line])+"\n")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("words", type=Path)
    p.add_argument("values", type=Path)
    p.add_argument("games", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    words, scale = Words.from_dict(json.loads(a.words.read_text())), knight_scale(a.values)
    games = [g for path in a.games for g in json.loads(path.read_text())]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"games.pgn").write_text(pgn(games))
    tally = {r: sum(g["side"]*g["winner"] == v for g in games) for r, v in (("wins", 1), ("draws", 0), ("losses", -1))}
    right = total = seen = replies = 0
    for g in games:
        for t in g["thoughts"]:
            for f in lessons.chess(t["note"], scale):
                right, total = right+(words.say(f) in lessons.phrases(f)), total+1
            if len(t["expected"]) > 1 and t["ply"]+1 < len(g["moves"]):
                m = g["moves"][t["ply"]+1]
                u = lessons.square(m & 63)+lessons.square((m >> 6) & 63)+(" pnbrqk"[m >> 12] if m >> 12 else "")
                replies, seen = replies+1, seen+(u == t["expected"][1])
    rows = []
    for i, g in enumerate(games[:EXAMPLES], 1):
        for ply in PLIES:
            t = next((t for t in g["thoughts"] if t["ply"] >= ply), None)
            if t is None:
                continue
            facts = sorted(lessons.chess(t["note"], scale), key=lambda f: ORDER.index(f["kind"]))
            said = [dict(facts={k: v for k, v in f.items() if v}, sentence=words.say(f),
                         accepted=words.say(f) in lessons.phrases(f)) for f in facts]
            after = g["san"][t["ply"]+1:t["ply"]+3]
            rows.append(dict(game=i, ply=t["ply"]+1, played=t["chosen"], candidates=t["candidates"],
                             expected_line=t["expected"], what_followed=after, commentary=said))
    (a.out/"explained-moves.json").write_text(json.dumps(
        dict(games=len(games), **tally, own_moves=sum(len(g["thoughts"]) for g in games), sentences=total,
             sentences_accepted=right, replies=replies, replies_foreseen=seen, knight_scale=scale, examples=rows),
        separators=(",", ":"))+"\n")
    print(tally, "sentences", right, "of", total, "replies foreseen", seen, "of", replies, "examples", len(rows))
    for r in rows[:4]:
        print(r["game"], r["ply"], r["played"], r["candidates"][:4], r["expected_line"], r["what_followed"], [c["sentence"] for c in r["commentary"]])


if __name__ == "__main__":
    main()
