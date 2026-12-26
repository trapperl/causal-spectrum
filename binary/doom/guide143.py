"""Build a route prior and independently validate the proposed change."""

from . import stream
from .features import Encoder
from .gate143 import Gate
from .navigation import descriptor
from .odometry import Odometry
from .regions import Regions


WINDOW = 24


def rolling(errors):
    total = 0
    for i, value in enumerate(errors):
        total += value
        if i >= WINDOW:
            total -= errors[i-WINDOW]
        yield total // min(WINDOW, i+1)


class Guide:
    """Frozen reference poses, control-pair evidence and observed visual drift."""

    def __init__(self, poses, zones, kinds, sounds, fork=None, plan=(), gate=None, limits=None):
        self.poses = [tuple(p) for p in poses]
        self.zones, self.kinds = list(zones), list(kinds)
        self.sounds = [tuple(row) for row in sounds]
        self.fork = fork
        self.plan = tuple(tuple(move) for move in plan)
        self.gate = Gate() if gate is None else Gate.from_dict(gate)
        self.limits = [12]*len(zones) if limits is None else list(limits)
        if not len(poses) == len(zones) == len(sounds) == len(self.limits) or not poses:
            raise ValueError("Inconsistent guide dimensions")
        if fork is not None and (not self.plan or fork < 0 or fork+len(plan) > len(poses)):
            raise ValueError("Invalid intervention interval")

    def to_dict(self):
        return dict(poses=self.poses, zones=self.zones, kinds=self.kinds, sounds=self.sounds,
                    fork=self.fork, plan=self.plan, gate=self.gate.to_dict(), limits=self.limits)

    @classmethod
    def fit(cls, demo, player):
        regions, pose, encoder = Regions(), Odometry(), Encoder()
        poses, zones, sounds = [], [], []
        previous = ()
        for _, (rgb, pcm), move, status in stream.packets(demo):
            pose.update(rgb, previous)
            cue = encoder.push(rgb, pcm, previous)[40:45]
            image = descriptor(rgb)
            i = len(zones)
            if (i >= len(player.route.moves) or player.route.moves[i] != move
                    or not (player.route.views[i] == image).all()):
                raise ValueError("Training path differs from the supplied human run")
            zones.append(regions.update(pose, image, cue, previous))
            poses.append((pose.x, pose.y, pose.heading))
            sounds.append(cue)
            previous = move
        if len(zones) != len(player.route.moves) or status != "exit":
            raise ValueError("Need the whole demonstrated exit")
        # Fix one candidate using 142's training evidence before collecting
        # the disjoint paired outcomes. Do not select on these new outcomes.
        offer = max(player.atlas.offers().values(), default=None)
        fork, plan = None, ()
        if offer:
            path = offer[3][0]
            _, i, actions, _, _ = next(t for t in player.atlas.trials if t[4] == path)
            first = next((j for j, a in enumerate(actions) if player.route.moves[i+j] != a), None)
            if first is not None:
                fork, plan = i + first, actions[first:]
        return cls(poses, zones, [regions.kind(i) for i in range(len(regions))],
                   sounds, fork, plan)

    def calibrate(self, engine, player, seed, deadline):
        """Compare equal-length continuations and count both gains AND losses.

        The shared prefix includes the clock and both sensors before the
        different command. Future sensors and labels are training targets only.
        """
        from . import practice141
        route, archive = player.route, player.atlas
        log = archive.start()
        base = practice141.follow(engine, seed, route, deadline, log=log)
        archive.keep("reference", seed, log, base.status)
        if base.status == "exit":
            for i, mean in enumerate(rolling(base.errors)):
                self.limits[i] = max(self.limits[i], mean+3)
        result = dict(seed=seed, baseline=base.status, variant=None, matched=False,
                      decisions=len(base.errors))
        if self.fork is None or len(base.prefix) <= self.fork:
            return result
        log = archive.start()
        alt = practice141.follow(engine, seed, route, deadline, self.fork, self.plan, log=log)
        result.update(variant=alt.status, decisions=len(base.errors)+len(alt.errors))
        if (len(alt.prefix) <= self.fork or alt.prefix[self.fork] != base.prefix[self.fork]
                or {alt.status, base.status}.intersection({"timeout", "ambiguous"})):
            return result
        self.gate.add(seed, base.samples[self.fork], base.status == "exit", alt.status == "exit")
        archive.keep("challenger", seed, log, alt.status)
        if alt.status == "exit":
            for i, mean in enumerate(rolling(alt.errors)):
                self.limits[i] = max(self.limits[i], mean+3)
        result["matched"] = True
        return result
