"""Persistent CPU model for the 24×24 binary worlds.

Only observe() accepts experimental replies. A transferred rule never writes a
measured sign. Re-evaluate it against the current evidence on every resolve().
"""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

import read130
import spectrum_guided
import spectrum_plan
import spectrum_refine
import world126

N = 24
SHAPE = (N, N, 2)
RULE = b'CS-XOR24\x01'
STATE = b'CS-BOOK\x01'


class NeedObservation(ValueError):
    """More evidence is needed for the requested confidence level."""


def _bit(command):
    if not isinstance(command, (int, np.integer, np.bool_)) or command not in (0, 1):
        raise ValueError('Expected command 0 or 1')
    return int(command)


def _board(board):
    x = np.asarray(board)
    if x.shape != (N, N) or x.dtype.kind not in 'bui' or ((x != 0) & (x != 1)).any():
        raise ValueError('Expected a binary 24×24 board')
    return x.astype(bool, copy=False)


def _pack(array):
    return np.packbits(array, bitorder='little').tobytes()


def _unpack(data, shape):
    x = np.unpackbits(np.frombuffer(data, 'u1'), bitorder='little')
    return x.reshape(shape).astype(bool)


def _seal(tag, body):
    data = tag+body
    return data+sha256(data).digest()


def _open(tag, data):
    # Corruption check only. Correctly encoded claims can still be false.
    if (not isinstance(data, bytes) or not data.startswith(tag)
            or sha256(data[:-32]).digest() != data[-32:]):
        raise ValueError('Corrupt or incompatible record')
    return data[len(tag):-32]


@dataclass(frozen=True)
class Snapshot:
    """A detached map. Conditional conclusions expire when observations change."""
    links: np.ndarray
    measured: np.ndarray
    rule_id: str | None

    def forecast(self, start, commands):
        """Return one predicted board after each command, excluding the start."""
        board = _board(start).astype('u1')
        path = []
        for cmd in commands:
            board = world126.predict(board[None], self.links[None], _bit(cmd))[0]
            path.append(board)
        return np.array(path, dtype=bool).reshape(-1, N, N)

    def plan(self, start, goal, steps, width=16):
        return spectrum_plan.plan(self.links, _board(start), _board(goal), steps, width)

    def guided(self, start, goal, steps):
        """Yield a quick plan and, on a miss, an optional target-guided retry."""
        if (isinstance(steps, bool) or not isinstance(steps, (int, np.integer))
                or not 1 <= steps <= 32):
            raise ValueError('Expected 1–32 steps')
        start, goal = _board(start).copy(), _board(goal).copy()
        first = self.plan(start, goal, steps)
        yield first
        if not first.exact:
            best, _ = spectrum_guided.retry(self.links, start, goal, first)
            yield best

    def widen(self, start, goal, steps):
        """Yield the width-16 answer, then keep the better of it and width 48.

        Stop consuming after the first answer to skip the extra work. Expanded
        counts both attempts even if the wider beam discards a better plan.
        """
        start, goal = _board(start).copy(), _board(goal).copy()
        first = self.plan(start, goal, steps, width=16)
        yield first
        if first.exact:
            return
        second = self.plan(start, goal, steps, width=48)
        best = second if second.distance < first.distance else first
        yield spectrum_plan.Plan(best.commands, best.end, best.exact,
                                 first.expanded+second.expanded, best.distance)

    def search(self, start, goal, steps, width=16, retries=1):
        """Yield the first plan, then successive incumbents. Stop consuming at any point."""
        return spectrum_refine.search(self.links, _board(start), _board(goal), steps,
                                      width=width, retries=retries)


class World:
    """One stationary layout with two commands. Use a new World after a change."""

    def __init__(self):
        self._known = np.zeros(SHAPE, bool)
        self._positive = np.zeros(SHAPE, bool)
        self._rules = {}

    def observations(self):
        """Return independent copies of (known, positive). Unknown is not negative."""
        return self._known.copy(), self._positive.copy()

    def decide(self, start, goal, steps, **options):
        """Inspect whether to act, search or request one observation."""
        from spectrum_choice import decide
        return decide(self, start, goal, steps, **options)

    def pursue(self, start, goal, steps, reset_and_step=None, **options):
        """Make one budgeted decision and return an assessed plan or abstention."""
        from spectrum_choice import pursue
        return pursue(self, start, goal, steps, reset_and_step, **options)

    def repair(self, start, goal, steps, reset_and_step=None, *, max_resets=3, reachable=False):
        """Verify an offered rule and replace bad inferences with direct readings."""
        from spectrum_repair import repair
        return repair(self, start, goal, steps, reset_and_step,
                      max_resets=max_resets, reachable=reachable)

    def observe(self, command, board, reply):
        """Record a legal reset probe atomically. Return the number of new signs."""
        cmd, x = _bit(command), _board(board)
        positive = read130.read(x, _board(reply), cmd)[..., cmd]
        known, previous = self._known[..., cmd], self._positive[..., cmd]
        if (known & x & (previous ^ positive)).any():
            raise ValueError('Reply contradicts a direct observation in this layout')
        gained = int((x & ~known).sum())
        previous[x] = positive[x]
        known |= x
        return gained

    def _relation(self):
        return self._positive[..., 0] ^ self._positive[..., 1]

    def export_rule(self):
        """Learn where the commands agree. Never re-export unmeasured inferences."""
        if not self._known.all():
            raise NeedObservation('Both commands must be measured at every site')
        return _seal(RULE, _pack(self._relation()))

    def offer(self, packet):
        """Store a candidate relation in this layout only. Return its stable ID."""
        mask = _unpack(_open(RULE, packet), (N, N))
        key = packet[-32:].hex()
        self._rules[key] = mask
        return key

    def withdraw(self, key):
        del self._rules[key]

    def status(self):
        """Separate counted observations, rejected candidates and conditional signs."""
        paired = self._known.all(axis=-1)
        observed = self._relation()
        conflicts = {key: int(((mask ^ observed) & paired).sum())
                     for key, mask in self._rules.items()}
        viable = [key for key, count in conflicts.items() if count == 0]
        # A full axis anchors the inference. Require at least one board's
        # worth of paired observations before using a unique survivor.
        selected = None
        if (len(viable) == 1 and paired.sum() >= 144 and not paired.all()
                and self._known.all(axis=(0, 1)).any()):
            selected = viable[0]
        missing = int((~self._known).sum())
        return dict(measured=int(self._known.sum()), paired=int(paired.sum()),
                    conditional=missing if selected else 0, unknown=0 if selected else missing,
                    rule_id=selected, conflicts=conflicts)

    def resolve(self, *, allow_transfer=False):
        """By default insist on direct measurements for all 1,152 signs."""
        if type(allow_transfer) is not bool:
            raise ValueError('allow_transfer must be a Boolean')
        links, known = self._positive.copy(), self._known.copy()
        key = None
        if not known.all():
            key = self.status()['rule_id']
            if not allow_transfer or key is None:
                raise NeedObservation('Use next_probe() or explicitly allow a checked transfer')
            inferred = links[..., ::-1] ^ self._rules[key][..., None]
            links[~known] = inferred[~known]
        links.setflags(write=False)
        known.setflags(write=False)
        return Snapshot(links, known, key)

    def next_probe(self, *, allow_transfer=False):
        """Choose a readable reset (command, board) or return None when ready.

        Cover one axis completely. Then, among four disjoint stripes, prefer
        the one separating the most pairs of surviving predictions. For a
        stripe with response groups of sizes n_i, the number of ordered pairs
        separated is n² - sum(n_i²). Reading the anchor axis makes the XOR
        mask on the stripe equivalent to its predicted direction vector.
        """
        if type(allow_transfer) is not bool:
            raise ValueError('allow_transfer must be a Boolean')
        state = self.status()
        if self._known.all() or (allow_transfer and state['rule_id']):
            return None
        cmd = 1 if self._known[..., 0].all() else 0
        masks = [self._rules[key] for key, c in state['conflicts'].items() if not c]
        coordinate = np.indices((N, N))[1-cmd]
        best, chosen = (-1, -1), None
        for phase in range(4):
            board = coordinate % 4 == phase
            fresh = board & ~self._known[..., cmd]
            if not fresh.any():
                continue
            paired = fresh & self._known[..., 1-cmd]
            groups = {}
            for mask in masks:
                pattern = _pack(mask[paired])
                groups[pattern] = groups.get(pattern, 0)+1
            score = len(masks)**2-sum(n*n for n in groups.values()), int(fresh.sum())
            if score > best:
                best, chosen = score, board
        return cmd, chosen


class Memory:
    """Named independent layouts with explicit, reversible rule sharing."""

    def __init__(self):
        self._worlds = {}

    def world(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Expected a nonempty layout name')
        if name not in self._worlds:
            self._worlds[name] = World()
        return self._worlds[name]

    def dumps(self):
        records = {}
        for name, w in self._worlds.items():
            records[name] = dict(known=_pack(w._known).hex(), positive=_pack(w._positive).hex(),
                                 rules=sorted(_pack(mask).hex() for mask in w._rules.values()))
        data = json.dumps(records, sort_keys=True, separators=(',', ':')).encode()
        return _seal(STATE, data)

    @classmethod
    def loads(cls, data):
        raw = _open(STATE, data)
        memory = cls()
        try:
            for name, row in json.loads(raw).items():
                w = memory.world(name)
                w._known = _unpack(bytes.fromhex(row['known']), SHAPE)
                w._positive = _unpack(bytes.fromhex(row['positive']), SHAPE)
                if (w._positive & ~w._known).any():
                    raise ValueError('Positive sign without observation')
                for pattern in row['rules']:
                    w.offer(_seal(RULE, bytes.fromhex(pattern)))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError('Malformed memory') from exc
        if memory.dumps() != data:
            raise ValueError('Noncanonical memory')
        return memory
