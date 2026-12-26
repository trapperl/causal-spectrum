"""Collect, train and audit from the same E1M1 episode boundary."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from .model import Controller, Model, caption, decode, assess, GO, FIRE, LEFT, USE
from .stream import digest, encode, header, load, packets, recording, save


def source_id():
    root = Path(__file__).resolve().parent
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL,
            text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        revision = "unknown"
    return dict(revision=revision, files={p.name: digest(p) for p in sorted(root.glob("*.py"))
                                          if not p.name.startswith("test_")},
                python=platform.python_version(), numpy=np.__version__)


def smoke(engine, seed):
    """Check that actual motion and stereo arrive. Report repeatability separately."""
    script = [()] * 6 + [FIRE] * 10 + [LEFT] * 5 + [GO] * 6 + [USE] + [()] * 4
    trials = []
    for _ in range(2):
        obs = engine.reset(seed)
        initial = engine.tic
        frames, waves = set(), set()
        rgb_hash, pcm_hash = sha256(), sha256()
        peak = [0, 0]
        for i, buttons in enumerate(script):
            if engine.tic != initial + i * 4:
                raise RuntimeError("Sensor and action clocks disagree")
            rgb, pcm = obs
            image = sha256(rgb.tobytes()).digest()
            wave = sha256(pcm.tobytes()).digest()
            frames.add(image)
            waves.add(wave)
            rgb_hash.update(image)
            pcm_hash.update(wave)
            for j in range(2):
                peak[j] = max(peak[j], int(np.abs(pcm[:, j].astype(np.int32)).max()))
            obs, actual, status = engine.step(buttons)
            if status != "playing" or set(actual) != set(buttons):
                raise RuntimeError("Unexpected end or control mismatch in preflight")
        if len(frames) < 2 or len(waves) < 2 or min(peak) < 32:
            raise RuntimeError("Silent, stale or missing sensors. Check the IWAD and OpenAL Soft")
        trials.append(dict(rgb=rgb_hash.hexdigest(), pcm=pcm_hash.hexdigest(), peak=peak))
    return dict(probe_decisions=len(script) * 2, identical=trials[0] == trials[1],
                channels=trials[0]["peak"], changed_frames=len(frames) - 1)


def _decision(controller, obs, previous, index, prefix, repeat):
    """Apply the same starting perturbation in live trials and offline audits."""
    if index < len(prefix):
        # Warm the observation history without advancing the policy or its RNG.
        controller.observe(obs, previous)
        trace = dict(policy="prefix")
        if hasattr(controller.navigator, "spatial"):
            trace["spatial"] = controller.navigator.spatial.event("prefix")
        return prefix[index], trace
    if controller.mode == "repeat":
        offset = index - len(prefix)
        move = repeat[offset] if offset < len(repeat) else ()
        return move, dict(policy="repeat")
    if controller.mode == "human":
        return (), dict(policy="human")
    return controller.choose(obs, previous)


def capture(engine, path, seed, limit, mode, model, options, *, show=False, speak=False,
            deadline=None, repeat=None, prefix=()):
    """Record pre-action observations. Forced prefix decisions count toward limit."""
    if prefix and mode == "human":
        raise ValueError("Cannot force actions in spectator mode")
    if mode == "repeat" and repeat is None:
        raise ValueError("Repeat requires the original button sequence")
    controller = Controller(model, options, seed, mode)
    previous, prior_text = (), ""
    policies, latency = Counter(), []
    actions = sha256()
    meta = dict(map="E1M1", seed=seed, mode=mode, version=engine.version,
                wad_sha256=engine.wad_sha256, options=options)
    if prefix:
        prefix = tuple(tuple(sorted(buttons)) for buttons in prefix)
        meta["prefix"] = prefix
        # stream._header reads a single bounded JSON line.
        if len(encode(dict(meta, format="CS-E1M1-1"))) + 1 > 4096:
            raise ValueError("Prefix exceeds the recording header limit")
    obs = engine.reset(seed)
    trace_path = path.with_suffix(".jsonl")
    tmp = trace_path.with_suffix(".partial")
    with recording(path, meta) as append, tmp.open("w", encoding="utf-8") as log:
        for i in range(limit):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Time limit reached. Resume from the last completed episode")
            tic = engine.tic
            start = time.perf_counter_ns()
            move, trace = _decision(controller, obs, previous, i, prefix, repeat)
            latency.append(time.perf_counter_ns() - start)
            message = caption(move, trace) if mode != "human" else ""
            if speak and message != prior_text and (not i or i % 4 == 0):
                print(f"{tic:6d}  {message}", flush=True)
                prior_text = message
            if show and mode != "human":
                # Presentation timing is outside the integer learner.
                time.sleep(max(0, (4 / 35) - latency[-1] / 1_000_000_000))
            new_obs, taken, status = engine.step(move)
            taken = tuple(sorted(taken))
            if mode != "human" and taken != move:
                raise RuntimeError("Requested and executed buttons differ")
            if i + 1 == limit and status == "playing":
                status = "cut"
            append(tic, obs, taken, status)
            policies[trace["policy"]] += 1
            actions.update(encode(taken).encode())
            log.write(encode(dict(tic=tic, chosen=move, actual=taken, before=trace,
                                  caption=message, after=status)) + "\n")
            if status != "playing":
                break
            previous, obs = taken, new_obs
    tmp.replace(trace_path)
    ordered = sorted(latency)
    return dict(seed=seed, mode=mode, steps=len(latency), status=status, policy=dict(policies),
                p95_policy_us=ordered[(len(ordered) * 95 - 1) // 100] // 1000,
                action_digest=actions.hexdigest(), recording_sha256=digest(path))


def audit(path, model, *, speak=False, repeat=None):
    """Recreate decisions without a simulator. Future labels enter only after choice."""
    info = header(path)
    if info["mode"] == "repeat":
        if repeat is None:
            raise ValueError("Repeat audit requires the original button sequence")
    elif info["mode"] not in ("model", "imitate", "probe", "practice"):
        raise ValueError("Only controller or repeat sessions can be audited")
    prefix = tuple(tuple(buttons) for buttons in info.get("prefix", ()))
    controller = Controller(model, info["options"], info["seed"], info["mode"])
    previous, count = (), 0
    with path.with_suffix(".jsonl").open(encoding="utf-8") as f:
        for tic, obs, actual, status in packets(path):
            move, trace = _decision(controller, obs, previous, count, prefix, repeat)
            message = caption(move, trace)
            expected = encode(dict(tic=tic, chosen=move, actual=actual, before=trace,
                                   caption=message, after=status))
            if move != actual or f.readline().strip() != expected:
                raise ValueError(f"Decision replay mismatch at tic {tic}")
            if speak:
                print(tic, message)
            previous = actual
            count += 1
        if f.read(1):
            raise ValueError("Extra decisions in trace")
    return count


def fit_checkpoint(path, data, options, merge, wad, sources):
    model = Model.fit(data, options, merge)
    doc = dict(model=model.to_dict(), wad_sha256=wad, sources=sources)
    save(path, doc)
    reloaded = Model.from_dict(load(path)["model"])
    if encode(model.to_dict()) != encode(reloaded.to_dict()):
        raise RuntimeError("Model changed during checkpoint reload")
    return reloaded


def load_checkpoint(path, wad):
    d = load(path)
    if d["wad_sha256"] != wad:
        raise ValueError("Checkpoint belongs to a different IWAD")
    return Model.from_dict(d["model"])


def local_sessions(folder, wad, options):
    """Only explicit demonstration directories are eligible for extra training."""
    data, sources = [], []
    if folder is not None:
        for file in sorted(folder.glob("*.av.gz")):
            info = header(file)
            if info["wad_sha256"] != wad or info["mode"] not in ("human", "imported"):
                raise ValueError("Use only matching human or imported training sessions")
            data.append(decode(file, options))
            sources.append(digest(file))
        if not data:
            raise ValueError("No human demonstrations in the supplied directory")
    return data, sources


def run(engine, args, deadline):
    """One CPU pilot, with immutable train/validation/test roles and atomic saves."""
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    meta = source_id()
    options = dict(vision=args.vision, audio=not args.mute, slow=not args.fast)
    wad = engine.wad_sha256
    data, sources = local_sessions(args.demos, wad, options)
    config = dict(map="E1M1", version=engine.version, wad_sha256=wad, skill=args.skill,
                  seed=args.seed, steps=args.steps, block=args.block,
                  test_steps=args.test_steps, options=options, merge=args.merge,
                  episodes=args.episodes, demonstrations=sources.copy(), **meta)
    if (root / "config.json").exists():
        if not args.resume or load(root / "config.json") != config:
            raise ValueError("Existing run. Use a fresh --out or --resume with identical settings")
    else:
        if any(root.iterdir()):
            raise ValueError("Nonempty output directory without a run manifest")
        save(root / "config.json", config)
    summary_file = root / "summary.json"
    summary = load(summary_file) if summary_file.exists() else dict(train=[], tests=[], complete=False)
    if summary["complete"]:
        if digest(root / "model.json") != summary["model_sha256"]:
            raise ValueError("Completed checkpoint changed")
        return summary
    if "smoke" not in summary:
        summary["smoke"] = smoke(engine, args.seed)
        save(summary_file, summary)
        print("E1M1 sensor check", encode(summary["smoke"]), flush=True)

    def session(folder, seed, cap, mode, agent, opts, existing=None):
        path = root / folder / f"{mode}-{seed}.av.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if existing is None:
            # Discard only a recording orphaned before an atomic summary save.
            if path.exists():
                if not args.resume:
                    raise FileExistsError(path)
                path.unlink()
            entry = capture(engine, path, seed, cap, mode, agent, opts, deadline=deadline)
        else:
            entry = existing
            if entry["seed"] != seed or digest(path) != entry["recording_sha256"]:
                raise ValueError("Recording or seed changed after checkpoint")
        return path, entry

    # One labeled probe recording reserved for forecasting, never for fitting.
    check, summary["validation"] = session("validation", args.seed + 100_000,
                                           args.test_steps, "probe", None, options,
                                           summary.get("validation"))
    save(summary_file, summary)
    serial = 0
    model = None
    model_path = root / "model.json"
    if data and not summary["train"]:
        model = fit_checkpoint(model_path, data, options, args.merge, wad, sources)
    total = 0
    while total < args.steps:
        old = summary["train"][serial] if serial < len(summary["train"]) else None
        mode = old["mode"] if old else ("practice" if model else "probe")
        path, entry = session("train", args.seed + serial + 1,
                              min(args.block, args.steps - total), mode, model, options, old)
        if old is None:
            summary["train"].append(entry)
            save(summary_file, summary)
        data.append(decode(path, options))
        sources.append(entry["recording_sha256"])
        total += entry["steps"]
        serial += 1
        # Refit at each episode boundary. A frozen model chooses within a block.
        if serial == len(summary["train"]) and any(len(ep) >= 10 for ep in data):
            model = fit_checkpoint(model_path, data, options, args.merge, wad, sources)
        if old is None:
            print("Training decisions", total, "/", args.steps, flush=True)
    if model is None:
        raise RuntimeError("Not enough supported data to fit a checkpoint")
    summary["training"] = model.stats
    summary["model_sha256"] = digest(model_path)
    summary["forecast"] = assess(model, [decode(check, options)])
    save(summary_file, summary)
    # Same starts. Different actions can lead to different future observations.
    modes = [("model", options), ("probe", options), ("imitate", options)]
    if options["audio"]:
        modes.append(("model", dict(options, audio=False)))
    for ix in range(args.episodes):
        for j, (mode, opts) in enumerate(modes):
            tag = "muted" if opts != options else mode
            pos = ix * len(modes) + j
            old = summary["tests"][pos] if pos < len(summary["tests"]) else None
            path, entry = session("test/" + tag, args.seed + 200_000 + ix, args.test_steps,
                                  mode, model, opts, old)
            entry["arm"] = tag
            entry["replayed"] = audit(path, model)
            if old is None:
                summary["tests"].append(entry)
                save(summary_file, summary)
    summary["complete"] = True
    save(summary_file, summary)
    return summary
