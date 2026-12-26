"""Integer visual sequence matching for one demonstrated exit. No simulator API."""

from collections import Counter, deque

import numpy as np

from .stream import packets


def descriptor(rgb):
    """16 x 8 local means and texture strengths, above the weapon and HUD."""
    r, g, b = rgb[2:160:4, 2::4].astype(np.int32).transpose(2, 0, 1)
    cells = ((r + 2*g + b) >> 2).reshape(8, 5, 16, 5).transpose(0, 2, 1, 3)
    means = cells.sum(axis=(2, 3)) // 25
    texture = np.abs(cells - means[:, :, None, None]).sum(axis=(2, 3)) // 25
    return np.stack((means, texture)).reshape(2, 128).astype(np.int16)


class Route:
    """Frozen nonparametric memory. Position i predicts i+1 or a terminal exit."""

    def __init__(self, views, moves):
        self.moves = tuple(tuple(a) for a in moves)
        self.views = np.asarray(views, dtype=np.int16)
        if not self.moves or self.views.shape != (len(moves), 2, 128):
            raise ValueError("Malformed visual route")
        self.views.flags.writeable = False
        self.mismatch = {a: np.array([0 if b == a else 12 for b in self.moves],
                                     dtype=np.int32) for a in set(self.moves)}

    @classmethod
    def fit(cls, demo):
        views, moves = [], []
        for _, (rgb, _), action, status in packets(demo):
            views.append(descriptor(rgb))
            moves.append(action)
        if not moves or status != "exit":
            raise ValueError("Route training requires a confirmed exit")
        return cls(views, moves)

    def to_dict(self):
        return dict(views=self.views.tolist(), moves=self.moves)

    def errors(self, image):
        # Clip local changes (monster, flash) before pooling. Max sum 3*48*128.
        d = np.minimum(np.abs(self.views - image), 48).sum(axis=2, dtype=np.int32)
        return (2*d[:, 0] + d[:, 1]) // (3*128)


class Navigator:
    """An episode's beliefs about links. Never transfer evidence across trials."""

    def __init__(self, route):
        self.route = route
        self.history = deque(maxlen=3)
        self.pending = None
        self.pending_move = None
        self.failures = Counter()
        self.blocked = {}
        self.recent = deque(maxlen=8)
        self.queue = deque()
        self.clock = self.stalled = 0
        self.last_image = None
        self.position = self.counterturn = None
        self.search_after = 0

    def _context(self, error, previous):
        # Compare the same suffix at every reference position. Past actions are
        # aligned with the source frames where they were actually executed.
        total, weight = 8 * error, 8
        for k, (past, earlier) in enumerate(reversed(self.history), 1):
            w = 8 >> k
            wrong = self.route.mismatch.get(previous)
            penalty = 12 if wrong is None else wrong[:-k]
            total[k:] += w * (past[:-k] + penalty)
            total[:k] += w * 12  # no reference before the start
            weight += w
            previous = earlier
        return total // weight

    def successor(self, src, error):
        nxt = src + 1
        if error[nxt] <= 14 and error[nxt] <= int(error.min()) + 6:
            return nxt
        return None

    def observe(self, rgb, previous):
        self.clock += 1
        image = descriptor(rgb)
        error = self.route.errors(image)
        cost = self._context(error, previous)
        # A turn can carry us off a good match. Consider undoing it when
        # the picture got worse. There is no trial label or prefix input.
        self.counterturn = None
        anchor = self.position
        if (anchor is not None and self.history and previous in
                (("TURN_LEFT",), ("TURN_RIGHT",)) and not self.queue
                and self.history[-1][0][anchor] <= 4
                and error[anchor] >= self.history[-1][0][anchor] + 2):
            self.counterturn = ("TURN_LEFT",) if previous == ("TURN_RIGHT",) else ("TURN_RIGHT",)
        self.history.append((error, previous))
        moving = any(b.startswith("MOVE_") or b == "USE" for b in previous)
        still = (self.last_image is not None and
                 int(np.abs(image[0] - self.last_image[0]).sum()) <= 2 * 128)
        self.stalled = self.stalled + 1 if moving and still else 0
        self.last_image = image

        # Only test the edge we actually took. Another observation when an
        # exit was predicted is a miss, even if that image is an exact match.
        src, self.pending = self.pending, None
        event, matched = "none", None
        expected_move, self.pending_move = self.pending_move, None
        if src is not None and previous == expected_move:
            if src + 1 == len(error):
                event = "miss_exit"
            else:
                matched = self.successor(src, error)
                event = "hit" if matched is not None else "miss_view"
            if matched is None:
                self.failures[src] += 1
                self.blocked[src] = self.clock + (12 << min(4, self.failures[src] - 1))
            elif self.failures[src]:
                self.failures[src] -= 1
        if event in ("hit", "miss_exit") or (event == "none" and anchor is not None
                                             and previous == self.route.moves[anchor]):
            self.counterturn = None

        for i, until in list(self.blocked.items()):
            if self.clock >= until:
                del self.blocked[i]
            else:
                cost[i] += 100
        for i, n in self.failures.items():
            cost[i] += min(20, 3*n)

        # Prefer a verified successor to visually similar places. Acquisition
        # without a prediction requires a closer match, including the history.
        if matched is None or matched in self.blocked:
            best = int(cost.argmin())
            matched = best if error[best] <= 9 and cost[best] <= 10 else None
        if matched is not None and error[matched] <= 2 and cost[matched] <= 2:
            self.counterturn = None
        self.position = matched
        self.recent.append((matched, event))
        self.trace = dict(prediction=event, checked_link=src,
                          misses=self.failures[src] if src is not None else 0,
                          match=matched, visual_error=int(error.min()) if matched is None
                          else int(error[matched]), context_cost=None if matched is None
                          else int(cost[matched]))

    def _escape_reason(self, repeated):
        if self.counterturn:
            return "turn away from matched view"
        if self.trace["prediction"] == "miss_exit":
            return "exit did not open"
        # A recorded wait at a door may itself contain held inputs. Allow
        # only a bounded grace period while the reference is also stationary.
        src = self.trace["checked_link"]
        expected_pause = (self.trace["prediction"] == "hit" and
                          int(np.abs(self.route.views[src+1, 0] -
                                     self.route.views[src, 0]).sum()) <= 2 * 128)
        if self.stalled >= (20 if expected_pause else 5):
            return "no visible progress"
        if sum(e.startswith("miss") for _, e in self.recent) >= 3:
            return "unexpected views"
        if len(self.recent) == self.recent.maxlen:
            places = {p for p, _ in self.recent if p is not None}
            if 0 < len(places) <= 2 and sum(p is not None for p, _ in self.recent) >= 6:
                return "repeated route segment"
        if repeated and self.position is None and self.clock >= self.search_after:
            return "repeated search"
        return None

    def choose(self, fallback, repeated, rng):
        """Return the executed action and its evidence, never a discarded proposal."""
        if not self.queue:
            reason = self._escape_reason(repeated)
            if reason:
                self.reason = reason
                # A release before USE matters for doors. Alternate direction
                # stochastically between complete maneuvers, never within one.
                side = rng.choice(("LEFT", "RIGHT"))
                if self.counterturn:
                    self.queue.extend([(), self.counterturn])
                elif reason == "exit did not open":
                    self.queue.extend([(), ("MOVE_FORWARD",), (), ("USE",)])
                else:
                    self.queue.extend([(), ("USE",), ("MOVE_BACKWARD",),
                                       ("MOVE_" + side,), ("TURN_" + side,),
                                       ("MOVE_FORWARD",), ("MOVE_FORWARD",)])
        if self.queue:
            move = self.queue.popleft()
            self.recent.clear()
            self.stalled = 0
            if not self.queue:
                self.search_after = self.clock + 5
                self.history.clear()
                self.position = None
            return move, dict(self.trace, policy="recovery", reason=self.reason,
                              remaining=len(self.queue))
        if self.position is None:
            return fallback, dict(self.trace, policy="forecast")
        i = self.pending = self.position
        self.pending_move = self.route.moves[i]
        return self.route.moves[i], dict(self.trace, policy="route", route_step=i,
                                         expected="exit" if i+1 == len(self.route.moves) else i+1)
