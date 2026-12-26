"""Watch one unscored Hangar run with the frozen 144 player. No recordings."""

import argparse
import os
from pathlib import Path
import time

from . import stream
from .arena144 import CHAMPION, LIMIT, STRIDE
from .engine import Engine, TICS
from .landmarks144 import sample
from .reflex144 import Reflex, assess, pad


def explain(player, trail, at, decision):
    vote = player.inspect(trail, at)
    if vote is None:
        return
    state = assess(player.chart, trail)
    place = state["place"] + 1
    certainty = "uncertain" if state["uncertain"] else "clear"
    risk = (f"estimated loss risk {vote['risk']}%" if at < CHAMPION
            else "route exhausted, risk set to 100%")
    if decision is not None:
        choice = "take the practiced correction"
    elif vote["risk"] < player.threshold:
        choice = "keep the route because risk is below threshold"
    elif vote["gains"] < player.support:
        choice = "decline the correction because too few examples improved"
    else:
        choice = "decline the correction because its advantage is unclear"
    print(f"Decision {at+1} · {'last ' if at == CHAMPION else ''}estimated landmark "
          f"{place} of {CHAMPION//STRIDE} ({certainty}), {risk}. "
          f"Of {vote['support']} similar comparisons, {vote['gains']} improved and "
          f"{vote['losses']} worsened. {choice.capitalize()}.", flush=True)


def play(engine, player, seed, visible=False, commentary=False):
    plan = pad(player.champion)
    obs = engine.reset(seed)
    trail, choice = [], -1
    for at in range(LIMIT):
        start = time.monotonic()
        if at <= CHAMPION and at % STRIDE == 0:
            trail.append(sample(obs))
            if choice == -1:
                decision = player.choose(trail, at)
                if commentary:
                    explain(player, trail, at, decision)
                if decision is not None:
                    choice, plan = decision
        if visible:
            # Wall-clock pacing affects display only.
            time.sleep(max(0, TICS/35 - (time.monotonic()-start)))
        obs, actual, status = engine.step(plan[at])
        if tuple(sorted(actual)) != tuple(sorted(plan[at])) or status == "ambiguous":
            raise RuntimeError("Control mismatch or ambiguous ending")
        if status != "playing":
            break
    if status == "playing":
        status = "cut"
    return dict(unscored=True, status=status, steps=at+1,
                by544=status == "exit" and at+1 <= CHAMPION, by640=status == "exit",
                correction_decision=choice+1 if choice >= 0 else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/144-hangar/model.json"))
    parser.add_argument("--iwad", type=Path, default=os.environ.get("DOOM_WAD")
                        or os.environ.get("DOOM_IWAD") or "runs/doom/doom.wad")
    parser.add_argument("--seed", type=int, default=15530001)
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--commentary", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2_000_000_000:
        parser.error("Seed outside the supported range")
    data = stream.load(args.model)
    with Engine(args.iwad, visible=args.visible, skill=1) as engine:
        if data["wad_sha256"] != engine.wad_sha256:
            raise ValueError("Checkpoint and local Doom IWAD differ")
        result = play(engine, Reflex.from_dict(data["model"]), args.seed,
                      args.visible, args.commentary)
    print(stream.encode(result))
    return result


if __name__ == "__main__":
    main()
