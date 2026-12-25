"""Learn, exchange and test column relationships on stationary 24-by-24 boards."""
from dataclasses import dataclass

import numpy as np

import spectrum
import spectrum_columns
import spectrum_coverage
import spectrum_guided
from spectrum_conflict import suspects
from spectrum_sensitivity import dependencies


TAG = b'CS-SHARE\x01'


def _read(world, read, cmd, board):
    n = world.observe(cmd, board, read(board.copy(), cmd))
    if n != 144:
        raise ValueError('A reset repeated earlier evidence')


@dataclass(frozen=True)
class Reading:
    snapshot: spectrum.Snapshot
    counts: np.ndarray
    probe: np.ndarray
    reason: str
    used: int

    @property
    def accepted(self):
        return bool(self.snapshot.measured.all() or
                    (self.reason == 'unique' and (self.counts == 1).all()))


class Station:
    """A private book, plus at most one received packet. Save only evidence."""
    def __init__(self):
        self.book = spectrum.Memory()
        self.received = b''

    def train(self, read, name='source'):
        if name not in ('source', 'second') or name in self.book._worlds:
            raise ValueError('Expected a new source')
        world = self.book.world(name)
        while (query := world.next_probe()) is not None:
            _read(world, read, *query)
        return world.export_rule()

    def offer(self, packet):
        spectrum.World().offer(packet)
        self.received = packet

    def withdraw(self):
        self.received = b''

    def dumps(self):
        return spectrum._seal(TAG, len(self.received).to_bytes(2, 'big')+
                              self.received+self.book.dumps())

    @classmethod
    def loads(cls, raw):
        data = spectrum._open(TAG, raw)
        n = int.from_bytes(data[:2], 'big')
        station = cls()
        if n:
            station.offer(data[2:2+n])
        station.book = spectrum.Memory.loads(data[2+n:])
        if station.dumps() != raw:
            raise ValueError('Invalid station record')
        return station

    def _library(self, index):
        lib = spectrum_columns.Library()
        if self.received:
            lib.add(self.received)
        # Earlier fully measured targets are available as new training data
        # to every arm. Never use a future case or re-export an inference.
        for name in ('source', 'second', *(f'target-{j}' for j in range(index))):
            if name in self.book._worlds:
                world = self.book.world(name)
                known, values = world.observations()
                complete = known.all(axis=(0, 2))
                if complete.any():
                    lib.add_columns(values[..., 0] ^ values[..., 1], complete)
        return lib

    @staticmethod
    def _infer(world, library):
        known, values = world.observations()
        links, counts = library.infer(known, values)
        if known.all():
            return world.resolve(), counts
        for arr in (known, links):
            arr.setflags(write=False)
        return spectrum.Snapshot(links, known, None), counts

    def recall(self, index):
        name = f'target-{index}'
        if name not in self.book._worlds:
            raise spectrum.NeedObservation('No recorded observations for this target')
        return self._infer(self.book.world(name), self._library(index))

    def calibrate(self, index, read, start, goal, *, allowance=5, reachable=False):
        """Measure four horizontal boards, test the proposals, repair if needed."""
        if (type(index) is not int or index < 0 or type(allowance) is not int
                or not 5 <= allowance <= 8 or type(reachable) is not bool):
            raise ValueError('Check target index, reachability and reset limit')
        start, goal = spectrum._board(start), spectrum._board(goal)
        name = f'target-{index}'
        if name in self.book._worlds:
            raise ValueError('Target already recorded')
        lib = self._library(index)
        world = self.book.world(name)
        for _ in range(4):
            _read(world, read, *world.next_probe())
        probe = lib.propose(*world.observations())
        _read(world, read, 1, probe)
        model, counts = self._infer(world, lib)
        if (counts == 0).any():
            reason = 'conflict'
        elif (counts > 1).any():
            reason = 'ambiguous'
        elif reachable and suspects(model.links, start, goal, 32) is not None:
            reason = 'impossible'
        else:
            reason = 'unique'
        used = 5
        if reason != 'unique' and allowance > 5:
            for cmd, x in spectrum_coverage.questions(model.measured)[:allowance-5]:
                _read(world, read, cmd, x)
                used += 1
            model, counts = self._infer(world, lib)
        return Reading(model, counts, probe, reason, used)


def plan(snapshot, start, goal):
    """One quick plan and at most one width-24 retry, even on uncertain maps."""
    start, goal = spectrum._board(start), spectrum._board(goal)
    first = snapshot.plan(start, goal, 32)
    best, work = spectrum_guided.retry(snapshot.links, start, goal, first, width=24)
    work['initial'] = first.expanded
    if work['packed']+work['projected'] > 17920:
        raise RuntimeError('Ranking budget exceeded')
    forecast = snapshot.forecast(start, best.commands)
    if not np.array_equal(forecast[-1], best.end):
        raise RuntimeError('Forecast disagrees with selected route')
    support = dependencies(start, best.commands, forecast)
    return best, forecast, int((support & ~snapshot.measured).sum()), work
