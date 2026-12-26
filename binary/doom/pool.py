"""Many simultaneous Hangar practice games. Only clean exits are wins.

A fixed button plan needs no pictures while it plays, so each decision holds
its buttons for four tics in a single simulator call. Pictures and sound are
unused here. Scored tests run through engine.Engine one tic at a time.
"""

import multiprocessing as mp

from .engine import Engine, TICS, _status


def _open(iwad):
    global _ENGINE
    _ENGINE = Engine(iwad, skill=1).__enter__()


def _play(job):
    index, seed, plan = job
    engine = _ENGINE
    game, names = engine._game, engine._names
    game.set_seed(seed)
    game.new_episode()
    press = {}
    for step, move in enumerate(plan, 1):
        keys = press.get(move)
        if keys is None:
            keys = press[move] = [name in move for name in names]
        status = _status(game, game.make_action(keys, TICS))
        if status != "playing":
            return index, seed, status, step
    return index, seed, "cut", len(plan)


class Pool:
    def __init__(self, iwad, workers):
        self.games = 0
        self._pool = mp.get_context("spawn").Pool(workers, _open, (str(iwad),))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._pool.terminate()
        self._pool.join()

    def play(self, jobs):
        """Jobs are (plan index, seed, plan). Return in completion order."""
        self.games += len(jobs)
        return list(self._pool.imap_unordered(_play, jobs, chunksize=1))
