"""Successful trajectories and local decisions learned on practice seeds only."""

from base64 import b64decode, b64encode
from collections import defaultdict
import zlib

import numpy as np

from .navigation import Route
from .odometry import Odometry
from .spatial import gap, turn_gap


class Recording:
    """Append before every executed control. Discard on non-exit."""

    def __init__(self):
        self.views, self.moves, self.sound, self.poses = [], [], [], []
        self.pose = Odometry()

    def append(self, rgb, image, audio, move):
        self.pose.update(rgb, self.moves[-1] if self.moves else ())
        self.views.append(image)
        self.moves.append(move)
        self.sound.append(audio)
        self.poses.append((self.pose.x, self.pose.y, self.pose.heading))


class Path:
    def __init__(self, kind, seed, views, moves, sound, poses):
        if isinstance(views, str):
            raw = zlib.decompress(b64decode(views))
            views = np.frombuffer(raw, dtype=np.uint8).reshape(len(moves), 2, 128)
        self.route = Route(views, moves)
        self.kind, self.seed = kind, seed
        self.sound = np.asarray(sound, dtype=np.int16)
        self.poses = np.asarray(poses, dtype=np.int32)
        if self.sound.shape != (len(moves), 5) or self.poses.shape != (len(moves), 3):
            raise ValueError("Missing trajectory context")

    def to_dict(self):
        # Only the same small descriptors used by the 140 player, never raw RGB.
        packed = zlib.compress(self.route.views.astype(np.uint8).tobytes(), 1)
        return dict(kind=self.kind, seed=self.seed, views=b64encode(packed).decode("ascii"),
                    moves=self.route.moves, sound=self.sound.tolist(), poses=self.poses.tolist())


class Atlas:
    """Keep complete wins, including those earned by alternate button blocks."""

    def __init__(self, paths=(), trials=()):
        self.paths = [Path(**p) for p in paths]
        self.trials = [(seed, at, tuple(tuple(a) for a in plan), gain, winner)
                       for seed, at, plan, gain, winner in trials]
        self._lookup = None
        self._offers = None

    def to_dict(self):
        return dict(paths=[p.to_dict() for p in self.paths], trials=self.trials)

    def start(self):
        return Recording()

    def keep(self, kind, seed, log, status):
        if status != "exit":
            return None
        self.paths.append(Path(kind, seed, log.views, log.moves, log.sound, log.poses))
        self._lookup = None
        return len(self.paths)-1

    def compare(self, seed, at, plan, gain, winner):
        self.trials.append((seed, at, tuple(plan), gain, winner))
        self._offers = None

    def offers(self):
        """Compete across nearby times before committing to an action block.

        Average within a seed before pooling, then give exact timing two
        additional votes. Keep losses and require at least two winning seeds.
        """
        if self._offers is not None:
            return self._offers
        candidates = {}
        for _, at, plan, _, path in self.trials:
            if path is None:
                continue
            pooled, local = defaultdict(list), defaultdict(list)
            winners, exemplars = set(), []
            for seed, i, action, gain, win in self.trials:
                if abs(i-at) > 2 or action != plan:
                    continue
                pooled[seed].append(gain)
                if win is not None:
                    winners.add(seed)
                if i == at:
                    local[seed].append(gain)
                    if win is not None:
                        exemplars.append(win)
            if len(winners) < 2:
                continue
            def total(by_seed):
                return sum(sum(v)//len(v) for v in by_seed.values())
            score = (total(pooled) + 2*total(local)) // (len(pooled) + 2*len(local) + 4)
            if score > 0:
                offer = (score, len(winners), len(pooled), tuple(exemplars))
                if at not in candidates or offer[:3] > candidates[at][:3]:
                    candidates[at] = offer
        # Do not let the first eligible moment lock out a stronger one.
        self._offers = {}
        for at in sorted(candidates, key=lambda i: candidates[i][:3], reverse=True):
            if all(abs(at-other) > 2 for other in self._offers):
                self._offers[at] = candidates[at]
        return self._offers

    def rank(self, path, i, history, pose):
        """Lower cost for consistent motion, arrival controls, vision and sound."""
        p = self.paths[path]
        if i >= len(p.route.moves) or i+1 < len(history):
            return None
        x, y, angle = map(int, p.poses[i])
        dx = abs(x-pose.x) + abs(y-pose.y)
        yaw = turn_gap(angle, pose.heading)
        cost = min(18, dx//32) + min(16, yaw//3)
        for j, (image, audio, previous) in enumerate(reversed(history)):
            k = i - j
            visual = gap(image, p.route.views[k])
            if visual > (7 if j == 0 else 11):
                return None
            cost += (4-j)*visual
            cost += int(np.abs(p.sound[k]-audio).sum())
            if k and previous != p.route.moves[k-1]:
                cost += 6
        return cost

    def match(self, history, pose, candidates=None):
        if not self.paths or not history:
            return None
        if candidates is None:
            if len(history) < 3:
                return None
            if self._lookup is None:
                rows = np.concatenate([p.route.views[:, 0, ::8] for p in self.paths])
                sounds = np.concatenate([p.sound for p in self.paths])
                ids = [(pid, i) for pid, p in enumerate(self.paths) for i in range(len(p.route.moves))]
                self._lookup = rows, sounds, ids, np.asarray([i for _, i in ids])
            rows, sounds, ids, indices = self._lookup
            # Ranking only the current picture can discard the sole plausible
            # arrival among many identical rooms. Filter across episode borders.
            errors = np.zeros(len(rows), dtype=np.int32)
            for j, (image, audio, _) in enumerate(reversed(history)):
                end = len(rows)-j
                if end <= 0:
                    return None
                delta = np.abs(rows[:end]-image[0, ::8]).sum(axis=1, dtype=np.int32)
                cue = np.abs(sounds[:end]-np.asarray(audio, dtype=np.int16))
                errors[j:] += (4-j)*delta + 12*cue.sum(axis=1, dtype=np.int32)
            errors[indices < len(history)-1] = 1 << 30
            top = np.argsort(errors, kind="stable")[:20]
            candidates = [ids[int(k)] for k in top]
        best = None
        for path, i in candidates:
            cost = self.rank(path, i, history, pose)
            if cost is not None and cost <= 72:
                best = min(best, (cost, path, i)) if best else (cost, path, i)
        return best
