"""Matched interventions on training seeds and learning after autonomous play."""

from dataclasses import dataclass
from hashlib import sha256
import time

import numpy as np

from .experience import context
from .features import Encoder
from .model import Controller
from .navigation import descriptor


class PrefixMismatch(ValueError):
    """Cannot estimate a paired effect without a common starting state."""


def advance(engine, move, deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Practice exceeded its deadline")
    obs, actual, status = engine.step(move)
    if tuple(sorted(actual)) != move:
        raise RuntimeError("Practice control mismatch")
    return obs, status


@dataclass
class Attempt:
    errors: list
    prefix: list
    samples: list
    status: str


def follow(engine, seed, route, deadline, at=0, plan=(), *, log=None):
    """Change only a short block. Compare to the SAME human images and times."""
    enc = Encoder()
    obs = engine.reset(seed)
    previous = ()
    errors, prefix, samples = [], [], []
    history = sha256()
    for i, button in enumerate(route.moves):
        rgb, pcm = obs
        if not plan or i <= at:
            history.update(int(engine.tic).to_bytes(8, "little"))
            history.update(rgb.tobytes())
            history.update(pcm.tobytes())
            prefix.append(history.digest())
        image = descriptor(rgb)
        if not plan or log is not None:
            row = enc.push(rgb, pcm, previous)
            if not plan:
                samples.append(context(image, row))
        delta = np.minimum(np.abs(route.views[i] - image), 48)
        errors.append(int(2*delta[0].sum() + delta[1].sum()) // (3*128))
        move = plan[i-at] if at <= i < at+len(plan) else button
        if log is not None:
            log.append(rgb, image, row[40:45], move)
        obs, status = advance(engine, move, deadline)
        if status != "playing":
            break
        previous = move
    return Attempt(errors, prefix, samples, "cut" if status == "playing" else status)


def fork_point(errors, moves):
    """Find the first sustained drift, using the control run in practice only."""
    for end in range(2, len(errors)):
        if min(errors[end-2:end+1]) < 9:
            continue
        # Back up before drift. Locomotion and firing affect doorway timing.
        start = max(0, end-6)
        for i in range(start, max(-1, start-9), -1):
            if "MOVE_FORWARD" in moves[i] or "ATTACK" in moves[i]:
                return i
        return start
    return None


def alternatives(moves, at):
    """Short controlled changes that keep the original aim and USE timing."""
    original = moves[at:at+8]
    seen = set()
    for length, remove, add in (
            (1, {"MOVE_FORWARD"}, set()), (2, {"MOVE_FORWARD"}, set()),
            (4, {"MOVE_FORWARD"}, set()), (8, {"MOVE_FORWARD"}, set()),
            (4, {"MOVE_FORWARD", "MOVE_BACKWARD"}, {"ATTACK"}),
            (8, set(), {"ATTACK"}), (3, {"MOVE_BACKWARD"}, {"MOVE_FORWARD", "SPEED"}),
            (4, {"ATTACK"}, set())):
        changed = tuple(tuple(sorted((set(move)-remove) | add)) for move in original[:length])
        while changed and changed[-1] == original[len(changed)-1]:
            changed = changed[:-1]
        if changed and changed not in seen:
            seen.add(changed)
            yield changed


def gain(control, variant, at):
    """Paired utility in integer points. Never reward proximity as a win."""
    if len(variant.prefix) <= at or variant.prefix[at] != control.prefix[at]:
        raise PrefixMismatch("Different clock or sensor history before intervention")
    terminal = {"exit": 256, "death": -96, "cut": 0}
    if variant.status not in terminal or control.status not in terminal:
        return None
    # Same continuation and target indices for both arms. A game that ends
    # early contributes a terminal contrast and only jointly observed frames.
    end = min(len(control.errors), len(variant.errors), at + 97)
    diff = [control.errors[i] - variant.errors[i] for i in range(at+1, end)]
    # Visual similarity cannot compensate for a death or reverse a real exit.
    value = max(-80, min(80, 4 * sum(diff) // max(1, len(diff))))
    return terminal[variant.status] - terminal[control.status] + value


def compare(engine, model, seed, deadline, *, archive=None):
    route = model.route
    log = archive.start() if archive is not None else None
    base = follow(engine, seed, route, deadline, log=log)
    if archive is not None:
        archive.keep("control", seed, log, base.status)
    at = fork_point(base.errors, route.moves)
    info = dict(seed=seed, control=base.status, at=at, pairs=0, positive=0, negative=0,
                variant_exits=0, mismatched_prefixes=0, decisions=len(base.errors))
    if at is None or base.status in ("exit", "timeout", "ambiguous"):
        return info
    for plan in alternatives(route.moves, at):
        log = archive.start() if archive is not None else None
        variant = follow(engine, seed, route, deadline, at, plan, log=log)
        info["decisions"] += len(variant.errors)
        try:
            effect = gain(base, variant, at)
        except PrefixMismatch:
            # Never treat an unmatched pair as intervention evidence.
            info["mismatched_prefixes"] += 1
            continue
        if effect is None:
            continue
        info["pairs"] += 1
        info["positive"] += int(effect > 0)
        info["negative"] += int(effect < 0)
        info["variant_exits"] += int(variant.status == "exit")
        model.lessons.contrast(at, base.samples[at], plan, effect)
        if archive is not None:
            win = archive.keep("variant", seed, log, variant.status)
            archive.compare(seed, at, plan, effect, win)
    return info


def play_and_learn(engine, model, seed, deadline, cap=1800, *, archive=None):
    """Freeze a policy within the episode. Credit completed histories afterward."""
    agent = Controller(model, model.options, seed)
    nav = agent.navigator
    obs, previous = engine.reset(seed), ()
    steps = []
    counts = {}
    log = archive.start() if archive is not None else None
    for _ in range(cap):
        move, trace = agent.choose(obs, previous)
        policy = trace["policy"]
        counts[policy] = counts.get(policy, 0) + 1
        # Successful exits can teach off-route moves without overwriting
        # the human reference or copying a failed trajectory.
        steps.append((nav.key, move, nav.sample if nav.position is None else None))
        if log is not None:
            log.append(obs[0], nav.last_image, agent.last_row[40:45], move)
        obs, status = advance(engine, move, deadline)
        if status != "playing":
            break
        previous = move
    if status == "playing":
        status = "cut"
    model.lessons.finish(steps, status)
    if archive is not None:
        archive.keep("autonomous", seed, log, status)
    return dict(seed=seed, steps=len(steps), status=status, policy=counts)
