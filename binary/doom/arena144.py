"""Parallel Hangar games with a causal decision at each sampled checkpoint.

The single-tic stepping and terminal checks match Engine.step. The sparse
adapter avoids fetching an RGB + PCM copy for every unsampled decision.
"""

from dataclasses import dataclass, field
from hashlib import sha256
import multiprocessing as mp
from multiprocessing.util import Finalize
import pickle
import time

from .engine import Engine, TICS, _observe, _status
from .landmarks144 import sample


STRIDE = 16
CHAMPION = 544
LIMIT = 640


@dataclass
class Result:
    seed: int
    status: str
    steps: int
    trail: list
    choice: int
    by544: bool
    digest: str
    prefixes: list = field(default_factory=list)


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Hangar study deadline")


def _press(names, move):
    if len(set(move)) != len(move) or set(move).difference(names):
        raise ValueError("Duplicate or unavailable button")
    keys = [name in move for name in names]
    return keys, bytes(keys)


def _step(game, keys):
    # Match one-tic playback exactly, including a terminal mid-decision.
    reward = 0
    for _ in range(TICS):
        game.make_action(keys, 1)
        reward += game.get_last_reward()
        status = _status(game, reward)
        if status != "playing":
            break
    if status == "ambiguous":
        raise RuntimeError("Ambiguous Hangar ending")
    if [bool(k) for k in game.get_last_action()] != keys:
        raise RuntimeError("Executed buttons differ from request")
    return status


def trial(engine, seed, plan, sense, policy, deadline=None):
    """Only the pre-action sensor trail and offset reach the frozen policy."""
    _check(deadline)
    if not 1 <= len(plan) <= LIMIT or (policy is not None and not sense):
        raise ValueError("Invalid trial length or missing policy sensors")
    initial = engine.reset(seed)
    game, names = engine._game, engine._names
    history = sha256()
    trail, prefixes, press = [], [], {}
    at, choice = 0, -1
    while at < len(plan):
        if at % STRIDE == 0:
            _check(deadline)
            if sense and at <= CHAMPION:
                obs = initial if at == 0 else _observe(game)
                point = sample(obs)
                trail.append(point)
                # Pair two games up to the instant BEFORE their actions can differ.
                history.update(b"S" + int(engine.tic).to_bytes(8, "little"))
                for array in obs:
                    history.update(array.tobytes())
                history.update(bytes(point))
                prefixes.append(history.hexdigest())
                if policy is not None and choice == -1:
                    decision = policy.choose(trail, at)
                    if decision is not None:
                        choice, candidate = decision
                        if (type(choice) is not int or choice < 0 or
                                not at < len(candidate) <= LIMIT or
                                candidate[:at] != plan[:at]):
                            raise ValueError("Correction changed the past or is invalid")
                        plan = candidate
        move = plan[at]
        if move not in press:
            press[move] = _press(names, move)
        keys, code = press[move]
        status = _step(game, keys)
        history.update(b"A" + code)
        at += 1
        if status != "playing":
            break
    if status == "playing":
        status = "cut"
    history.update(status.encode("ascii"))
    return Result(seed, status, at, trail, choice, status == "exit" and at <= CHAMPION,
                  history.hexdigest(), prefixes)


def _init(iwad, deadline, policies):
    global _IWAD, _DEADLINE, _POLICIES, _ENGINE
    _IWAD, _DEADLINE, _POLICIES, _ENGINE = iwad, deadline, policies, None


def _run(job):
    global _ENGINE
    # Initialize on first job so failures propagate instead of respawning forever.
    _check(_DEADLINE)
    if _ENGINE is None:
        _ENGINE = Engine(_IWAD, skill=1).__enter__()
        Finalize(None, _ENGINE.close, exitpriority=10)
    seed, plan, sense, index = job
    policy = None if index is None else _POLICIES[index]
    return trial(_ENGINE, seed, plan, sense, policy, _DEADLINE)


class Arena:
    """Send each distinct frozen policy once per worker, never per game."""

    def __init__(self, iwad, workers, deadline):
        self.iwad, self.workers, self.deadline = str(iwad), workers, deadline
        self.games = 0
        self._pool = None
        self._signature = None

    def __enter__(self):
        return self

    def _close(self, abort):
        if self._pool is not None:
            if abort:
                self._pool.terminate()
            else:
                self._pool.close()
            self._pool.join()
            self._pool = None

    def __exit__(self, exc_type, *_):
        self._close(exc_type is not None)

    def play(self, jobs):
        """Return one Result per (seed, plan, sense, policy) in input order."""
        _check(self.deadline)
        indices, policies, tasks = {}, [], []
        for seed, plan, sense, policy in jobs:
            if policy is not None and id(policy) not in indices:
                indices[id(policy)] = len(policies)
                policies.append(policy)
            tasks.append((seed, plan, sense, indices.get(id(policy))))
        if not tasks:
            return []
        # Detect model updates between batches. No external pickle is loaded.
        signature = sha256(pickle.dumps(policies, protocol=5)).digest()
        if self._pool is None or (policies and signature != self._signature):
            self._close(False)
            self._pool = mp.get_context("spawn").Pool(
                self.workers, _init, (self.iwad, self.deadline, policies))
            self._signature = signature
        _check(self.deadline)
        pending = self._pool.map_async(_run, tasks, chunksize=1)
        wait = None if self.deadline is None else max(0, self.deadline - time.monotonic())
        try:
            results = pending.get(timeout=wait)
        except mp.TimeoutError as exc:
            raise TimeoutError("Hangar worker deadline") from exc
        self.games += len(results)
        return results
