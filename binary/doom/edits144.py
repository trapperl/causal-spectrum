"""Small local route corrections and terminal recovery trials for Hangar."""

from random import Random


GO, BACK = "MOVE_FORWARD", "MOVE_BACKWARD"
LEFT, RIGHT = "MOVE_LEFT", "MOVE_RIGHT"
TL, TR = "TURN_LEFT", "TURN_RIGHT"
USE = "USE"
OPPOSITE = {a: b for x, y in ((GO, BACK), (LEFT, RIGHT), (TL, TR))
            for a, b in ((x, y), (y, x))}
EDITS = (LEFT, RIGHT, "skip", "wait", USE, "SPEED", GO, "ATTACK",
         TL, TR, LEFT, RIGHT, "skip", "SPEED", "wait", GO)
TAIL = 96


def _press(move, button):
    return tuple(sorted((set(move) - {OPPOSITE.get(button)}) | {button}))


def _edit(plan, i, kind, width):
    """Keep the last action and never skip over a demonstrated USE."""
    j = min(i + width, len(plan) - 1)
    if kind == "wait":
        return plan[:i] + ((),)*width + plan[i:]
    if kind == "skip":
        return plan if any(USE in m for m in plan[i:j]) else plan[:i] + plan[j:]
    patch = []
    for move in plan[i:j]:
        if kind == "SPEED" and "SPEED" in move:
            patch.append(tuple(b for b in move if b != "SPEED"))
        elif kind == "SPEED" and not any(b.startswith("MOVE_") for b in move):
            patch.append(_press(_press(move, GO), "SPEED"))
        else:
            patch.append(_press(move, kind))
    return plan[:i] + tuple(patch) + plan[j:]


def _recovery(rng, index):
    """Try to reacquire a nearby switch, then widen the search if still live."""
    side, other, turn, reverse = (LEFT, RIGHT, TL, TR) if index % 2 == 0 else (RIGHT, LEFT, TR, TL)
    openings = ((GO,), (side,), (GO, side), (BACK,), (turn,), (), (GO, turn), (BACK, side))
    first = openings[(index//2) % len(openings)]
    moves = [first]*rng.randint(2, 5)
    # Sweep both sides of the likely approach, then turn and try new angles.
    for _ in range(2):
        width = rng.randint(3, 8)
        moves.extend([(GO,)]*rng.randint(2, 6))
        moves.extend([(GO, side)]*width)
        moves.extend([(GO, other)]*(2*width))
        moves.extend([(BACK,)]*rng.randint(1, 4))
        moves.extend([(turn,)]*rng.randint(2, 6))
        side, other, turn, reverse = other, side, reverse, turn
    while len(moves) < TAIL:
        moves.extend([rng.choice(((GO,), (side,), (other,), (turn,), (GO, reverse), (BACK,)))]
                     * rng.randint(2, 8))
    return moves[:TAIL]


def _tail(parent, at, rng, index):
    moves = _recovery(rng, index)
    if len(parent) == at + TAIL:
        # Keep a successful recovery's path except for one short movement.
        i = rng.randrange(TAIL - 8)
        width = rng.randint(1, 8)
        moves = list(parent[at:at+i]) + moves[:width] + list(parent[at+i+width:])
    # Release USE after the original switch attempt, then send distinct presses.
    return parent[:at] + tuple(tuple(sorted((set(m) - {USE}) | ({USE} if j % 2 else set())))
                               for j, m in enumerate(moves))


def proposals(plan, at, count, seed, parents=()):
    """Return distinct whole plans. No edit may alter the pre-fork history."""
    plan = tuple(map(tuple, plan))
    parents = [tuple(map(tuple, p)) for p in parents]
    if (any(type(v) is not int for v in (at, count, seed))
            or not 0 <= at <= len(plan) <= 640 - TAIL or count < 0):
        raise ValueError("Invalid route, fork or proposal count")
    if any(p[:at] != plan[:at] or len(p) <= at for p in parents):
        raise ValueError("Parent changed the history or ended before the fork")
    rng = Random(seed)
    seen, children = {plan, *parents}, []
    for k in range(128 * count):
        if len(children) == count:
            break
        # Alternate new trials with refinements of successful corrections.
        parent = rng.choice(parents) if parents and k % 4 < 2 else plan
        if at == len(plan):
            child = _tail(parent, at, rng, k)
        else:
            i = at if parent == plan else at + rng.randrange(min(7, len(parent)-at))
            width = 1 if k < 10 else rng.randint(1, 4)
            kind = EDITS[k % len(EDITS)]
            child = _edit(parent, i, kind, width)
            if kind == "skip" and len(child) < len(parent) and child[at:at+4] == plan[at:at+4]:
                # One faster step can offset a skipped step of sustained walking.
                child = _edit(child, at, "SPEED", 1)
            if k >= len(EDITS):
                j = at + rng.randrange(min(4, len(child)-at))
                child = _edit(child, j, rng.choice(EDITS), rng.randint(1, 3))
            if child[at:at+4] == plan[at:at+4]:
                continue
        if len(child) <= 640 and child not in seen:
            children.append(child)
            seen.add(child)
    if len(children) != count:
        raise ValueError("Insufficient distinct local edits")
    return children
