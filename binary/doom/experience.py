"""Episode-level learning for Hangar. All costs, samples and counts are integers."""

from collections import defaultdict

import numpy as np

from .navigation import Navigator


HORIZON = 24


def danger(row, flash):
    """A red change is only a cue. Death labels come from completed games."""
    loud = int(max(row[41:43]) == 2)
    moving = int(sum(row[20:30]) >= 4)
    return (int(flash), loud, moving)


def context(image, row):
    # Mean intensities, motion and recently completed sound, before any action.
    return image[0].tolist() + [12 * x for x in row[20:30] + row[40:45]]


def family(move):
    # Require support for the actual controls, including the movement direction.
    return tuple(move)


class Experience:
    """Paired outcomes, short-horizon hazards and successful off-route moves."""

    def __init__(self, pairs=(), risks=(), wins=(), episodes=0):
        self.pairs = defaultdict(list)
        for index, obs, actions, gain in pairs:
            self.pairs[index].append((obs, tuple(tuple(a) for a in actions), gain))
        self.risks = {(tuple(key), tuple(act)): list(stats) for key, act, stats in risks}
        self.wins = [(obs, tuple(act)) for obs, act in wins]
        self.episodes = episodes
        self._index = None

    def to_dict(self):
        return dict(pairs=[[k, obs, actions, gain] for k in sorted(self.pairs)
                           for obs, actions, gain in self.pairs[k]],
                    risks=[[k, a, stats] for (k, a), stats in sorted(self.risks.items())],
                    wins=self.wins, episodes=self.episodes)

    def contrast(self, index, before, actions, gain):
        self.pairs[index].append((before, tuple(actions), gain))

    def intervention(self, index, before):
        """Shrink small contrasts toward zero. Retain losing controls too."""
        scores = defaultdict(int)
        weights = defaultdict(int)
        counts = defaultdict(int)
        for sample, actions, gain in self.pairs.get(index, ()):
            distance = sum(abs(a-b) for a, b in zip(sample, before, strict=True)) // len(sample)
            if distance > 12:
                continue
            w = 16 // (1 + distance)
            weights[actions] += w
            scores[actions] += w * gain
            counts[actions] += 1
        if not scores:
            return None
        estimates = {a: n // (weights[a] + 8) for a, n in scores.items()}
        plan = max(estimates, key=estimates.get)
        if estimates[plan] < 4:
            return None
        return plan, estimates[plan], counts[plan]

    def finish(self, steps, status):
        """steps are (danger cues, executed buttons, optional off-route context).

        Label a decision only with an observed tail. Near-death associations
        are warnings, never interpreted as intervention effects.
        """
        if status not in ("death", "timeout", "exit", "cut", "ambiguous"):
            raise ValueError("Finish an episode before updating experience")
        self.episodes += 1
        for i, (key, move, sample) in enumerate(steps):
            remaining = len(steps) - i
            if remaining <= HORIZON and status not in ("death", "exit"):
                continue
            bucket = self.risks.setdefault((key, family(move)), [0, 0])
            bucket[0] += int(status == "death" and remaining <= HORIZON)
            bucket[1] += 1
            if status == "exit" and sample is not None:
                self.wins.append((sample, move))
        # Keep recent observed recoveries. Never displace the human route.
        self.wins = self.wins[-2048:]
        self._index = None

    def recall(self, sample):
        if not self.wins:
            return None
        if self._index is None:
            self._index = np.array([x for x, _ in self.wins], dtype=np.int16)
        errors = np.abs(self._index - np.array(sample, dtype=np.int16)).sum(axis=1)
        i = int(errors.argmin())
        return self.wins[i][1] if int(errors[i]) <= 6 * len(sample) else None

    def safer(self, key, action):
        """Prefer a supported, lower observed risk while searching or under fire."""
        def risk(a):
            dead, total = self.risks.get((key, family(a)), (0, 0))
            return (256 * dead // (total + 8), total, dead)
        old, n, dead = risk(action)
        if n < 5 or dead < 2 or old < 20:
            return None
        choices = [("ATTACK",), ("ATTACK", "MOVE_FORWARD"), ("MOVE_FORWARD",),
                   ("ATTACK", "MOVE_LEFT"), ("ATTACK", "MOVE_RIGHT"),
                   ("MOVE_LEFT",), ("MOVE_RIGHT",), ("MOVE_BACKWARD",)]
        safer = [(risk(a)[0], a) for a in choices if risk(a)[1] >= 5 and risk(a)[0] + 12 < old]
        if not safer:
            return None
        new, move = min(safer)
        return move, old, new


class AdaptiveNavigator(Navigator):
    """Consult a frozen training snapshot. Never train from a test trial."""

    def __init__(self, route, lessons):
        super().__init__(route)
        self.lessons = lessons
        self.until = 0
        self.plan = ()
        self.red = None
        self.flash = 0
        self.difference = 0

    def sense(self, rgb, row):
        r, g, b = rgb[::8, ::8][:20].astype(np.int32).transpose(2, 0, 1)
        red = int((2*r-g-b).sum()) // (2*r.size)
        self.flash = 5 if self.red is not None and red >= self.red + 12 else max(0, self.flash-1)
        self.red = red
        self.key = danger(row, self.flash > 0)
        self.sample = context(self.last_image, row)
        # Don't preempt the human action if our recent observation sequence
        # still agrees exactly with the successful example.
        differs = (self.position is None or
                   not np.array_equal(self.route.views[self.position], self.last_image))
        self.difference = 8 if differs else max(0, self.difference - 1)

    def successor(self, src, error):
        # A change in movement speed can put the observed view a few steps
        # ahead of the predicted view. Require a clear local improvement.
        if self.clock > self.until:
            return super().successor(src, error)
        expected = src + 1
        hi = min(len(error), expected + 9)
        best = expected + int(error[expected:hi].argmin())
        if error[best] <= 9 and error[best] + 4 <= error[expected]:
            return best
        return super().successor(src, error)

    def choose(self, fallback, repeated, rng):
        move, trace = super().choose(fallback, repeated, rng)
        if trace["policy"] == "recovery":
            self.plan = ()
            return move, trace
        index = self.position
        if index is not None:
            if self.plan and (self.next_step != index or trace["prediction"] != "hit"):
                self.plan = ()
            if not self.plan and self.difference and self.clock >= self.until:
                contrast = self.lessons.intervention(index, self.sample)
                if contrast is not None:
                    self.plan, self.gain, self.support = contrast
                    self.until = self.clock + max(12, len(self.plan))
            if self.plan:
                move, self.plan = self.plan[0], self.plan[1:]
                self.next_step = index + 1
                self.pending_move = move
                trace.update(policy="intervention", gain=self.gain, support=self.support)
                return move, trace
        else:
            self.plan = ()
            remembered = self.lessons.recall(self.sample)
            if remembered is not None:
                move = remembered
                trace.update(policy="experience")
        if (index is None or (self.flash and self.difference)) and "USE" not in move:
            safer = self.lessons.safer(self.key, move)
            if safer is not None:
                move, prior, risk = safer
                self.pending_move = move
                trace.update(policy="survival", prior_risk=prior, risk=risk)
        return move, trace
