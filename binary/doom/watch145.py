"""Watch an unscored skill-2 game and inspect the frozen player's forecasts."""

import argparse
import os
from pathlib import Path
import time

from . import stream
from .arena145 import CHAMPION, LIMIT, OFFSETS, SKILL
from .engine import Engine, TICS
from .landmarks144 import sample
from .planner145 import Planner, plan_with


def explain(player, trail, at, choices):
    state = player.places.locate(trail)
    vote = player.explain(trail, at, choices)
    line = (f"After {at} moves · estimated region {state['node']}, "
            f"{state['distance']} graph hops to exit, match error {state['error']}.")
    if vote is not None:
        def forecasts(option):
            return " / ".join(f"{(x*100+127)//255}%" for x in vote[option])
        choice = "Apply correction" if vote["take"] else "Keep current controls"
        line += (f" Exit forecasts by {CHAMPION} / {LIMIT} moves · "
                 f"keep {forecasts('keep')}, change {forecasts('change')}. "
                 f"Support {vote['support']}, forecast advantage {vote['advantage']:+d}, "
                 f"map vote {vote['map_vote']:+d}. {choice}.")
    print(line, flush=True)


def play(engine, player, seed, visible=False, commentary=False):
    plan, choices, trail = player.plan, (), []
    obs = engine.reset(seed)
    for at in range(LIMIT):
        start = time.monotonic()
        if at in OFFSETS:
            trail.append(sample(obs))
            decision = player.choose(trail, at, choices)
            if commentary:
                explain(player, trail, at, choices)
            if decision is not None:
                action, patch = decision
                plan = plan_with(plan, at, patch)
                choices += ((at, action),)
        if visible:
            # Only display pacing uses a wall clock.
            time.sleep(max(0, TICS/35 - (time.monotonic()-start)))
        obs, actual, status = engine.step(plan[at])
        if tuple(sorted(actual)) != tuple(sorted(plan[at])) or status == "ambiguous":
            raise RuntimeError("Control mismatch or ambiguous ending")
        if status != "playing":
            break
    else:
        status = "cut"
    return dict(unscored=True, skill=SKILL, status=status, steps=at+1, choices=choices,
                by538=status == "exit" and at+1 <= CHAMPION, by634=status == "exit")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/145-hangar/model.json"))
    parser.add_argument("--iwad", type=Path, default=os.environ.get("DOOM_WAD")
                        or os.environ.get("DOOM_IWAD") or "runs/doom/doom.wad")
    parser.add_argument("--seed", type=int, default=15730001)
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--commentary", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2_000_000_000:
        parser.error("Seed outside the supported range")
    data = stream.load(args.model)
    with Engine(args.iwad, visible=args.visible, skill=SKILL) as engine:
        if data["wad_sha256"] != engine.wad_sha256:
            raise ValueError("Checkpoint and local Doom IWAD differ")
        result = play(engine, Planner.from_dict(data["model"]), args.seed,
                      args.visible, args.commentary)
    print(stream.encode(result))
    return result


if __name__ == "__main__":
    main()
