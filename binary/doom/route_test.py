"""Compare route following with blind replay from new and disturbed starts."""
from argparse import ArgumentParser
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
from random import Random
from statistics import median

from .engine import Engine
from .route import Follower, Memory
from .route_first import Follower as FirstFollower, Memory as FirstMemory
from .stream import packets

SWITCHES = {"route": {}, "no-history": dict(history=False), "no-trust": dict(trust=False), "no-persist": dict(persist=False),
            "no-pursue": dict(pursue=False), "no-bump": dict(bump=False), "no-fight": dict(fight=False),
            "plain": dict(pursue=False, bump=False, fight=False), "pursue": dict(bump=False, fight=False),
            "fight": dict(pursue=False, bump=False),
            "plain3": dict(pursue=False, bump=False, fight=False, steady=3), "steady3": dict(steady=3),
            "bump": dict(pursue=False, fight=False)}


def disturb(seed, size):
    r = Random(seed)
    out = []
    while len(out) < size:
        out += [r.choice((("TURN_LEFT",), ("TURN_RIGHT",), ("MOVE_FORWARD",), ("MOVE_BACKWARD",), ("MOVE_LEFT",), ("MOVE_RIGHT",)))] * r.randint(1, 4)
    return out[:size]


def one(job):
    """Play one game. Each worker owns its game process."""
    a, memory, fixed, seed = job
    with Engine(a.iwad, timeout=a.limit * 4 + 400) as engine:
        obs, last, status, rows = engine.reset(seed), (), "playing", []
        lead = disturb(seed, a.disturb)
        player = None if a.arm == "replay" else FirstFollower(memory, seed) if a.arm == "first" else Follower(memory, seed, **SWITCHES[a.arm])
        for k in range(a.limit):
            if k < len(lead):
                move, why = lead[k], {}
            elif player is None:
                if k - len(lead) >= len(fixed):
                    status = "finished replay"
                    break
                move, why = fixed[k - len(lead)], {}
            else:
                move, why = player.choose(obs, last)
            obs, last, status = engine.step(move)
            rows.append(dict(move=move, **why))
            if status != "playing":
                break
    status = status if status != "playing" else "cut"
    if a.trace:
        a.trace.with_suffix(f".{a.arm}.{a.disturb}.{seed}.json").write_text(json.dumps(dict(status=status, rows=rows)))
    return seed, status, k + 1


def main():
    ap = ArgumentParser()
    ap.add_argument("--iwad", required=True)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--arm", default="route", choices=["replay", "first", *SWITCHES])
    ap.add_argument("--seed", type=int, default=14600001)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--disturb", type=int, default=0)
    ap.add_argument("--limit", type=int, default=2600)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--trace", type=Path)
    a = ap.parse_args()
    memory = (FirstMemory if a.arm == "first" else Memory).load(a.runs)
    fixed = [m for _, _, m, _ in packets(a.runs[0])]
    with Pool(a.workers) as pool:
        done = pool.map(one, [(a, memory, fixed, a.seed + g) for g in range(a.games)], chunksize=1)
    steps = [n for _, status, n in done if status == "exit"]
    print(a.arm, "disturbed", a.disturb, dict(Counter(s for _, s, _ in done)), "median decisions to exit",
          median(steps) if steps else None, "won", [s for s, status, _ in done if status == "exit"], flush=True)


if __name__ == "__main__":
    main()
