"""Integer localization over a demonstration, with one latent state per view.

Each update is a minimum-cost path step. Keep a score for every location, even
when only one is reported. A bounded restart lets sustained new evidence beat a
previously excellent match. Scores are relative costs, not probabilities.
"""

import numpy as np


class Belief:
    """Episode-local filter. Inputs end at the current pre-action observation."""

    def __init__(self, route, sounds):
        self.route = route
        self.sounds = np.asarray(sounds, dtype=np.int16)
        if self.sounds.shape != (len(route.moves), 5):
            raise ValueError("Expected five sound trits for every demonstration view")
        self._scores = None
        self._last = None
        self._delta = np.empty_like(route.views)
        self.best, self.error = 0, 48
        self.margin = self.streak = 0
        self.alternatives = []
        self.confident = False

    def _predict(self, previous):
        # Use the ACTUAL move out of each predecessor. Unsupported moves pay
        # the full mismatch cost. No transition wraps the exit to the start.
        scores = self._scores
        wrong = self.route.mismatch.get(previous, 12)
        step = scores + wrong
        # A hold, a small skip and backtracking compete with a single advance.
        # Trust a new hypothesis sooner after an entire unfamiliar picture.
        predicted = np.minimum(scores + (5 if not previous else 9),
                               14 if self.error > 14 else 32)
        np.minimum(predicted[1:], step[:-1], out=predicted[1:])
        np.minimum(predicted[2:], step[:-2] + 6, out=predicted[2:])
        np.minimum(predicted[:-1], scores[1:] + 12, out=predicted[:-1])
        return predicted

    def update(self, image, audio, previous):
        """Update all hypotheses, then report up to four distinct route regions."""
        # Route.errors with one reusable scratch buffer. The largest patch
        # difference is 255 and the largest weighted sum is 3*128*48.
        d = self._delta
        np.subtract(self.route.views, image, out=d)
        np.abs(d, out=d)
        np.minimum(d, 48, out=d)
        total = d.sum(axis=2, dtype=np.int32)
        visual = (2*total[:, 0] + total[:, 1]) // (3*128)
        # Maximum emission is 2*48 + 6. Missing sound conveys no evidence.
        scores = 2 * visual
        if audio[0]:
            diff = np.abs(self.sounds - np.asarray(audio, dtype=np.int16))
            cue = np.minimum(6, diff.sum(axis=1, dtype=np.int32))
            scores += cue * self.sounds[:, 0]
        informative = (int(np.ptp(image[0])) >= 16 and
                       (self._last is None or int(np.abs(self._last - image).sum()) >= 128))
        self._last = image.copy()
        if self._scores is not None:
            prior = self._predict(previous)
            # A blank or unchanging wall cannot justify tracking progress by
            # controls alone. Retain equally observable possibilities.
            scores += prior if informative else np.minimum(prior, 8)
        # A fresh path costs at most 32, so every normalized score is <= 134.
        last, self.best = self.best, int(scores.argmin())
        scores -= scores[self.best]
        self._scores = scores
        self.error = int(visual[self.best])

        # Consecutive frames can denote the same spot. Suppression is only
        # for the summary, never for the next filtering update.
        pool = scores.copy()
        self.alternatives = [self.best]
        for n in range(3):
            i = self.alternatives[-1]
            pool[max(i-2, 0):i+3] = 256
            other = int(pool.argmin())
            gap = int(pool[other])
            if n == 0:
                self.margin = min(gap, 134)
            if gap > 8:
                break
            self.alternatives.append(other)

        # Neither a blank wall, one good picture nor a sustained standstill
        # can authorize rejoining. Adjacent ties with different controls are
        # unsafe even if they inhabit the same coarse region.
        i = self.best
        clear = informative and self.error <= 10
        if clear:
            self.streak = self.streak + 1 if i == last + 1 else 1
        else:
            self.streak = 0
        self.confident = (self.streak >= 3 and self.margin > 8 and
                          all(scores[j] >= 5 or self.route.moves[j] == self.route.moves[i]
                              for j in range(max(0, i-2), min(i+3, len(scores)))))
        return self
