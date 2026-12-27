"""Single-tic E1M1 trials with multiple non-overlapping sensory corrections."""

from dataclasses import dataclass, field
from hashlib import sha256
import multiprocessing as mp
from multiprocessing.util import Finalize
import pickle
import time

from .arena144 import Arena as _Arena, _check, _press
from .engine import Engine, TICS, _observe, _status
from .landmarks144 import sample


SKILL = 2
_SKILL = SKILL
CHAMPION = 538
LIMIT = 634
STRIDE = 16
OFFSETS = tuple(range(0, CHAMPION, STRIDE)) + tuple(range(CHAMPION, LIMIT, STRIDE))
_CHECKPOINTS = frozenset(OFFSETS)


@dataclass
class Result:
    seed: int
    status: str
    steps: int
    trail: list
    choices: tuple
    by538: bool
    digest: str
    prefixes: list = field(default_factory=list)


def _step(game, keys):
    # With no shaping the only nonzero tic reward is a clean terminal exit.
    for _ in range(TICS):
        game.make_action(keys, 1)
        status = _status(game)
        if status == "ambiguous":
            raise RuntimeError("Ambiguous Hangar ending")
        if [bool(x) for x in game.get_last_action()] != keys:
            raise RuntimeError("Executed buttons differ from request")
        if status != "playing":
            break
    return status


def trial(engine, seed, plan, sense, policy, deadline=None):
    """A patch overwrites future controls in this episode only. No timeline shift."""
    _check(deadline)
    if len(plan) != LIMIT or (policy is not None and not sense):
        raise ValueError("Expected a padded plan and sensors for policy play")
    moves = list(plan)
    initial = engine.reset(seed)
    game, names = engine._game, engine._names
    history = sha256()
    trail, prefixes, press = [], [], {}
    choices, busy_until = (), 0
    for at in range(LIMIT):
        if at in _CHECKPOINTS:
            _check(deadline)
            if sense:
                obs = initial if at == 0 else _observe(game)
                point = sample(obs)
                trail.append(point)
                # Include the current pre-action observation but no future controls.
                history.update(b"S" + int(engine.tic).to_bytes(8, "little"))
                for array in obs:
                    history.update(array.tobytes())
                history.update(bytes(point))
                prefixes.append(history.hexdigest())
                if policy is not None:
                    decision = policy.choose(trail.copy(), at, choices)
                    if decision is not None:
                        action, patch = decision
                        if (type(action) is not int or action < 1 or not patch
                                or at < busy_until or at+len(patch) > LIMIT):
                            raise ValueError("Invalid or overlapping correction")
                        busy_until = at+len(patch)
                        moves[at:busy_until] = patch
                        choices += ((at, action),)
        move = tuple(moves[at])
        if move not in press:
            press[move] = _press(names, move)
        keys, code = press[move]
        status = _step(game, keys)
        history.update(b"A" + code)
        if status != "playing":
            break
    else:
        status = "cut"
    history.update(status.encode("ascii"))
    steps = at+1
    return Result(seed, status, steps, trail, choices,
                  status == "exit" and steps <= CHAMPION, history.hexdigest(), prefixes)


def _init(iwad, deadline, policies, skill):
    global _IWAD, _DEADLINE, _POLICIES, _ENGINE, _SKILL
    _SKILL = skill
    _IWAD, _DEADLINE, _POLICIES, _ENGINE = iwad, deadline, policies, None


def _run(job):
    global _ENGINE
    _check(_DEADLINE)
    if _ENGINE is None:
        _ENGINE = Engine(_IWAD, skill=_SKILL).__enter__()
        Finalize(None, _ENGINE.close, exitpriority=10)
    seed, plan, sense, index = job
    policy = None if index is None else _POLICIES[index]
    return trial(_ENGINE, seed, plan, sense, policy, _DEADLINE)


class Arena(_Arena):
    """Reuse 144's worker lifecycle, loading frozen policy snapshots per pool."""

    def __init__(self, iwad, workers, deadline, *, skill=SKILL):
        super().__init__(iwad, workers, deadline)
        if skill not in (1, 2):
            raise ValueError("Use the original or harder comparison skill")
        self.skill = skill

    def play(self, jobs):
        _check(self.deadline)
        indices, policies, tasks = {}, [], []
        for seed, plan, sense, policy in jobs:
            if policy is not None and id(policy) not in indices:
                indices[id(policy)] = len(policies)
                policies.append(policy)
            tasks.append((seed, plan, sense, indices.get(id(policy))))
        if not tasks:
            return []
        # Fingerprint in-memory policy objects only. Never load external pickles.
        signature = sha256(pickle.dumps(policies, protocol=5)).digest()
        if self._pool is None or (policies and signature != self._signature):
            self._close(False)
            self._pool = mp.get_context("spawn").Pool(
                self.workers, _init, (self.iwad, self.deadline, policies, self.skill))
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
