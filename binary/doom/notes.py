"""Record what the 144 player does, plans and considers. No pictures are saved."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from . import stream
from .arena144 import LIMIT, STRIDE
from .engine import Engine
from .landmarks144 import sample
from .reflex144 import Reflex, allowed, pad


def _open(iwad, model):
    global _ENGINE, _PLAYER
    _ENGINE = Engine(iwad, skill=1).__enter__()
    _PLAYER = Reflex.from_dict(stream.load(Path(model))["model"])


def _game(seed):
    player, plan = _PLAYER, pad(_PLAYER.champion)
    obs, trail, rows, chosen, state = _ENGINE.reset(seed), [], [], None, None
    vote, status = None, "playing"
    for at in range(LIMIT):
        if at % STRIDE == 0 and at < 544:
            trail.append(sample(obs))
            state, vote = player.chart.assess(trail), None
            if chosen is None:
                vote = player.inspect(trail, at)
                if vote is not None and allowed(vote, player.threshold, player.support):
                    chosen, plan = at, player.changes[at].plan
        if at % 4 == 0 and at < 544:
            after = next((plan[j] for j in range(at, LIMIT) if plan[j] != plan[at]), ())
            rows.append(dict(at=at, now=plan[at], next=after, place=state["place"],
                             risk=state["risk"], unsure=bool(state["uncertain"]),
                             considered=vote is not None and at % STRIDE == 0,
                             changed=chosen == at))
        obs, _, status = _ENGINE.step(plan[at])
        if status != "playing":
            break
    return dict(seed=seed, status=status, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.workers, _open, (args.iwad, args.model)) as pool:
        rows = pool.map(_game, range(args.first, args.first+args.games), chunksize=1)
    args.out.write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(len(rows), "games", sum(len(r["rows"]) for r in rows), "moments")


if __name__ == "__main__":
    main()
