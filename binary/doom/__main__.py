"""Run from the repository root with python -m binary.doom."""

import argparse
import os
from pathlib import Path
import sys
import time

from .engine import Engine
from .experiment import audit, capture, load_checkpoint, run, smoke
from .stream import encode, header, packets, save


DEFAULT_MODEL = Path("runs/139-hangar/model.json")


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def arguments(argv):
    p = argparse.ArgumentParser(description="Causal Spectrum on original Doom E1M1")
    commands = p.add_subparsers(dest="command", required=True)
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument("--iwad", type=Path, default=os.environ.get("DOOM_WAD")
                      or os.environ.get("DOOM_IWAD") or "runs/doom/doom.wad")
    live.add_argument("--skill", type=int, choices=range(1, 6), default=1)
    live.add_argument("--seed", type=int, default=13901000)
    live.add_argument("--legacy-skip", action="store_true",
                      help="batch four tics per engine call as in 139")
    commands.add_parser("smoke", parents=[live], help="verify IWAD, controls, frames and PCM")
    convert = commands.add_parser("import-stream", help="convert an existing record.py training session")
    convert.add_argument("source", type=Path)
    convert.add_argument("--iwad", type=Path, default=os.environ.get("DOOM_WAD")
                         or os.environ.get("DOOM_IWAD") or "runs/doom/doom.wad")
    convert.add_argument("--out", type=Path, default=Path("runs/doom/imported"))
    pilot = commands.add_parser("train", parents=[live], help="run preflight, training and held-out play")
    pilot.add_argument("--out", type=Path, default=DEFAULT_MODEL.parent)
    pilot.add_argument("--steps", type=positive, default=4096, help="online training decisions")
    pilot.add_argument("--block", type=positive, default=1024, help="maximum decisions per training episode")
    pilot.add_argument("--test-steps", type=positive, default=512, help="validation / evaluation episode cap")
    pilot.add_argument("--episodes", type=positive, default=2, help="held-out starts per policy")
    pilot.add_argument("--seconds", type=positive, default=1200, help="cooperative deadline")
    pilot.add_argument("--vision", choices=("grid", "flat", "none"), default="grid")
    pilot.add_argument("--mute", action="store_true", help="remove audio features during training and play")
    pilot.add_argument("--fast", action="store_true", help="disable longer memory and graph planning")
    pilot.add_argument("--merge", action="store_true", help="merge equivalent tree leaves")
    pilot.add_argument("--resume", action="store_true")
    pilot.add_argument("--demos", type=Path, help="training-only directory of human or imported sessions")
    human = commands.add_parser("record", parents=[live], help="play by keyboard and record a demonstration")
    human.add_argument("--out", type=Path, default=Path("runs/doom/demos"))
    play = commands.add_parser("play", parents=[live], help="play with frozen weights")
    play.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    play.add_argument("--out", type=Path, default=Path("runs/doom/play"))
    play.add_argument("--mode", choices=("model", "probe", "imitate"), default="model")
    play.add_argument("--visible", action="store_true")
    play.add_argument("--commentary", action="store_true")
    play.add_argument("--mute", action="store_true")
    play.add_argument("--repeat", type=Path, help="control using a fixed recorded button sequence")
    replay = commands.add_parser("audit", help="verify a frozen evaluation trace offline")
    replay.add_argument("session", type=Path)
    replay.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    replay.add_argument("--commentary", action="store_true")
    args = p.parse_args(argv)
    if args.command in ("audit", "import-stream"):
        return args
    if not 0 <= args.seed <= 2_000_000_000:
        p.error("use a seed in [0, 2000000000]")
    if args.command == "train":
        if not 10 <= args.steps < 100_000 or not 10 <= args.block <= 5250:
            p.error("use 10..99999 decisions and 10..5250 decisions per episode")
        if not 10 <= args.test_steps <= 5250 or args.episodes > 1000:
            p.error("use 10..5250 test decisions and at most 1000 evaluation starts")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.command == "audit":
        info = header(args.session)
        model = load_checkpoint(args.model, info["wad_sha256"])
        checked = audit(args.session, model, speak=args.commentary)
        print("Verified decisions", checked)
        return
    if not args.iwad.expanduser().is_file():
        raise FileNotFoundError("Supply your local original Doom IWAD via --iwad, "
                                "DOOM_WAD or runs/doom/doom.wad")
    if args.command == "import-stream":
        from .import_stream import convert
        from .record import identify
        name, checksum = identify(args.iwad.expanduser())
        if name is None:
            raise ValueError("The original recorder requires a recognized Doom IWAD")
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / (args.source.stem + ".av.gz")
        print("Imported decisions", convert(args.source, target, checksum))
        return
    human = args.command == "record"
    visible = human or getattr(args, "visible", False)
    start = time.monotonic()
    with Engine(args.iwad, skill=args.skill, visible=visible, human=human,
                legacy_skip=args.legacy_skip) as engine:
        if args.command == "smoke":
            print(encode(smoke(engine, args.seed)))
            return
        if args.command == "train":
            summary = run(engine, args, start + args.seconds)
            print(encode(dict(training=summary["training"], forecast=summary["forecast"],
                              complete=summary["complete"],
                              trials=[[e["arm"], e["status"], e["steps"]] for e in summary["tests"]])))
            return
        args.out.mkdir(parents=True, exist_ok=True)
        mode = "human" if human else args.mode
        model = None
        options = dict(vision="grid", audio=True, slow=True)
        repeat = None
        if not human and args.repeat:
            if header(args.repeat)["wad_sha256"] != engine.wad_sha256:
                raise ValueError("Recording and game IWAD differ")
            mode = "repeat"
            repeat = [buttons for _, _, buttons, _ in packets(args.repeat)]
        elif mode not in ("human", "probe"):
            model = load_checkpoint(args.model, engine.wad_sha256)
            options = dict(model.options)
            if args.mute:
                options["audio"] = False
        target = args.out / f"{mode}-{args.seed}.av.gz"
        result = capture(engine, target, args.seed, 5250, mode, model, options,
                         show=visible, speak=not human and args.commentary, repeat=repeat)
        if mode == "model" and model.atlas is not None:
            if model.guide is not None:
                from .study143 import read_map
            else:
                from .study142 import read_map
            from .map_viewer import render
            events, result["map"] = read_map(target)
            target.with_suffix(".html").write_text(
                render(events, title="Hangar", outcome=result["status"]), encoding="utf-8")
        save(target.with_suffix(".summary.json"), result)
        print(encode(result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"E1M1 stopped: {exc}")
